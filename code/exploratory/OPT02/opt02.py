"""Evaluate frozen BASE/BASE_SES probabilities without refitting; write aggregates only."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet
import scipy
from scipy.stats import rankdata

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import expected_sha256, workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
ROOT = HERE.parents[1]
PROD = ROOT / "analysis/LABELBIAS_PROD01"
CORR = ROOT / "adjudication/HRS_R_CORR01"
AUTH = ROOT / "adjudication/HRS_R_CORR01_PI_LOCK/CORR01_CURRENT_AUTHORITY_MANIFEST_v1_1.json"
ACTIVITIES = {
    "CHARLS": {"common_pair": (5303, 602, 267)},
    "ELSA": {"common_pair": (2075, 383, 142), "education_mappable": (1931, 345, 131)},
    "HRS": {"common_pair": (1623, 196, 186), "education_mappable": (1613, 195, 186)},
}
MODELS = {"common_pair": ("BASE",), "education_mappable": ("BASE", "BASE_SES")}
HORIZON = {"CHARLS": 2, "ELSA": 4, "HRS": 4}
STRATEGIES = {"A": "M-only", "B": "R-only", "C": "Equal-weight rank fusion"}
TARGETS = ["M1", "R1"]
JOINT_KEYS = ["M_neg_R_neg", "M_neg_R_pos", "M_pos_R_neg", "M_pos_R_pos"]
RESAMPLING = {"CHARLS": "community", "ELSA": "baseline_household", "HRS": "PSU_within_stratum"}
SEED, B = 2026112702, 2000
CONTRASTS = ("C_vs_A", "C_vs_B")
COHORT_COLUMNS = ["id", "cluster", "education", "aim3_common", "M0", "R0", *TARGETS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected, sources):
    digest = sha(path)
    require(digest == expected, f"Frozen SHA-256 mismatch for {path.name}")
    sources[path.relative_to(ROOT).as_posix()] = digest
    return path


def load_provenance():
    assets = pd.read_csv(PROD / "10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv")
    original = assets.set_index(assets.columns[0]).sha256.to_dict()
    original.update({
        "00_lock/PROD01_ANALYSIS_LOCK.json": expected_sha256(PROD / "00_lock/PROD01_ANALYSIS_LOCK.json"),
        "09_code/03_aim3_prediction.py": expected_sha256(PROD / "09_code/03_aim3_prediction.py"),
        "09_code/04_integration_and_QC.py": expected_sha256(PROD / "09_code/04_integration_and_QC.py"),
    })
    return original


def corrected_authority(sources):
    registry = json.loads((ROOT / "00_governance/CURRENT_ANALYTICAL_AUTHORITY.json").read_text())
    require(registry["current_scientific_decision"] == "LABELBIAS_HRS_R_CORR01_PI_SCIENTIFIC_LOCK"
            and Path(registry["authority_manifest"]).name == AUTH.name, "CORR01 authority mismatch")
    verify(AUTH, registry["authority_manifest_sha256"], sources)
    locked = json.loads(AUTH.read_text())["current_corrected_assets"]
    return {Path(x["path"]).name: (ROOT / x["path"].split("/LABELBIAS/", 1)[1], x["sha256"])
            for x in locked if x["status"] == "CURRENT"}


def clean_ids(df):
    require(df.id.notna().all(), "Missing participant ID")
    ids = df.id.astype(str)
    require(ids.is_unique and not ids.str.strip().eq("").any(), "Duplicate or blank participant ID")
    return ids.to_numpy()


def check_folds(cohort, path):
    f = pd.read_csv(path, dtype={"id": str, "cluster": str})
    ids = cohort.id.astype(str)
    require(len(f) == 2*len(ids) and f.notna().all().all()
            and not f.duplicated(["id", "repeat"]).any(), "Invalid original CHARLS fold keys")
    for r in (0, 1):
        repeated = f.loc[f.repeat.eq(r)]
        require(set(repeated.id) == set(ids) and set(repeated.fold) == set(range(5)),
                "Incomplete original CHARLS holdout splits")
    require(f.cluster.equals(f.id.map(pd.Series(cohort.cluster.astype(str).to_numpy(), index=ids)))
            and f.groupby(["repeat", "cluster"]).fold.nunique().eq(1).all(),
            "Original holdout community mismatch")


def get_cohort(ds, original, sources):
    def prod(rel):
        return verify(PROD / rel, original[rel], sources)

    prod("03_aim3/PROD01_CHARLS_FROZEN_MODELS.joblib")  # Verify bytes, never load or execute.
    prod("09_code/03_aim3_prediction.py")
    if ds == "HRS":
        corrected = corrected_authority(sources)
        analytic = verify(*corrected["CORR01_HRS_BASELINE_LABEL_PREDICTORS.parquet"], sources)
        performance = verify(*corrected["CORR01_HRS_PERFORMANCE.csv"], sources)
    else:
        corrected = None
        analytic = prod(f"08_analytic_inputs/BASELINE_LABEL_PREDICTORS_{ds}.parquet")
        performance = prod("03_aim3/PROD01_AIM3_INTERNAL_PERFORMANCE.csv" if ds == "CHARLS"
                           else "03_aim3/PROD01_AIM3_EXTERNAL_TRANSPORT.csv")
        if ds == "ELSA":
            prod("09_code/04_integration_and_QC.py")
    design = {"CHARLS": [], "ELSA": ["household"], "HRS": ["stratum", "psu"]}[ds]
    # A missing design column must not prevent a point estimate.
    available = pyarrow.parquet.ParquetFile(analytic).schema_arrow.names
    columns = [c for c in COHORT_COLUMNS + design if c in available or c not in ("cluster", *design)]
    cohort = pd.read_parquet(analytic, columns=columns).loc[lambda x: x.aim3_common].reset_index(drop=True)
    ids = clean_ids(cohort)
    require(cohort[["M0", "R0"]].eq(0).all().all(), "Baseline M−/R− eligibility mismatch")
    if ds != "HRS":
        lock = json.loads(prod("00_lock/PROD01_ANALYSIS_LOCK.json").read_text())
        sample = next(x for x in lock["samples"] if (x["dataset"], x["aim"]) == (ds, "AIM3_COMMON"))
        require(hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
                == sample["ordered_native_key_sha256"], "Locked native-person hash mismatch")
    return cohort, pd.read_csv(performance), corrected


def prediction_source(ds, subset, original, corrected, sources):
    mapped = subset == "education_mappable"
    if ds == "HRS":
        name = "CORR01_MAPPED_PREDICTIONS.parquet" if mapped else "CORR01_FULL_PREDICTIONS.parquet"
        return verify(*corrected[name], sources)
    if ds == "CHARLS":
        name = "PROD01_CHARLS_OOF_PREDICTIONS.parquet"
    else:
        name = ("PROD01_EXTERNAL_PREDICTIONS_ELSA.parquet" if mapped
                else "PROD01_EXTERNAL_BASE_FULL_PREDICTIONS_ELSA.parquet")
    rel = f"03_aim3/{name}"
    return verify(PROD / rel, original[rel], sources)


def design_groups(ds, cohort):
    columns = {"CHARLS": ["cluster"], "ELSA": ["cluster", "household"],
               "HRS": ["cluster", "stratum", "psu"]}[ds]
    require(set(columns).issubset(cohort.columns), "Source design columns unavailable")
    design = cohort[columns]
    require(design.notna().all().all() and not design.astype(str).apply(
        lambda x: x.str.strip().eq("")).any().any(), "Missing source cluster/stratum identifier")
    if ds == "ELSA":
        require(design.cluster.astype(str).equals(design.household.astype(str)),
                "ELSA cluster differs from original baseline household")
    if ds == "HRS":
        require(design.cluster.astype(str).equals(design.stratum.astype(str) + "_" + design.psu.astype(str)),
                "HRS cluster differs from original STRATUM/SECU key")
        strata = [within for _, within in design.groupby("stratum", sort=True)]
    else:
        strata = [design]
    # Original draw samples the observed clusters in each stratum with replacement,
    # drawing as many clusters as were originally observed there.
    groups = [[g.index.to_numpy() for _, g in within.groupby("cluster", sort=False)]
              for within in strata]
    require(all(len(g) > 1 for g in groups), "Resampling design contains fewer than two units in a stratum")
    require(np.array_equal(np.sort(np.concatenate([ix for g in groups for ix in g])),
                           np.arange(len(cohort))), "Cluster partition does not cover all participants")
    return groups


def score_identity(ds, subset, model, p, y, perf):
    require(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "Invalid saved probabilities")
    domain = ("INTERNAL_COMMON_PAIR" if ds == "CHARLS" else
              "EXTERNAL_FULL_COMMON_PAIR" if subset == "common_pair" else
              "EXTERNAL_MAPPABLE_EDUCATION_COMMON_PAIR")
    ref = perf.loc[perf.dataset.eq(ds) & perf.domain.eq(domain)
                   & perf.block.eq(model) & perf.metric.eq("Brier")]
    require(len(ref) == 2 and set(ref.target) == {"M", "R"}, "Frozen performance identity rows absent")
    ref = ref.set_index("target").loc[["M", "R"]]
    require(ref.N.eq(len(y)).all() and np.array_equal(ref.events.to_numpy(), y.sum(axis=0)),
            "Frozen performance sample or event mismatch")
    # Numerical fingerprint only. The historical metric is not an OPT02 outcome.
    error = abs(np.mean((np.clip(p, 1e-9, 1-1e-9) - y)**2, axis=0) - ref.value.to_numpy())
    require(error.max() < 1e-12, "Saved probability fingerprint differs from frozen performance")
    return float(error.max())


def preflight(original, sources):
    ready, notes, failures = {}, [], []
    for ds, subsets in ACTIVITIES.items():
        try:
            cohort, perf, corrected = get_cohort(ds, original, sources)
        except (ValueError, OSError, KeyError) as error:
            failures.append(f"{ds} 所有分析暂停。{error}")
            continue
        full_base = None
        for subset, expected in subsets.items():
            try:
                c = cohort if subset == "common_pair" else cohort.loc[cohort.education.isin(["LOW", "HIGH"])]
                c = c.reset_index(drop=True)
                ids = clean_ids(c)
                predfile = prediction_source(ds, subset, original, corrected, sources)
                available = pyarrow.parquet.ParquetFile(predfile).schema_arrow.names
                columns = ["id", *TARGETS] + [f"{m}_{t}" for m in MODELS[subset] for t in "MR"
                                              if f"{m}_{t}" in available]
                if ds == "CHARLS":
                    columns += ["cluster"]
                saved = pd.read_parquet(predfile, columns=columns)
                require(np.array_equal(ids, clean_ids(saved)), "Saved participant ID/order mismatch")
                y = c[TARGETS].to_numpy()
                require(np.isin(y, [0, 1]).all() and np.array_equal(y, saved[TARGETS].to_numpy()),
                        "Invalid or mismatched saved M/R follow-up")
                y = y.astype(int)
                require((len(c), *y.sum(axis=0)) == expected, "Frozen denominator or events mismatch")
                if ds == "CHARLS":
                    if "cluster" in c:
                        require(saved.cluster.astype(str).equals(c.cluster.astype(str)), "OOF community mismatch")
                    try:
                        rel = "03_aim3/PROD01_PAIRED_FOLD_ASSIGNMENTS.csv"
                        check_folds(c, verify(PROD / rel, original[rel], sources))
                    except (ValueError, OSError, KeyError) as error:
                        # The frozen OOF and its identity remain required; broken fold provenance
                        # suspends CHARLS unless the only defect is unavailable resampling design.
                        if "cluster" in c and c.cluster.notna().all():
                            raise
                        failures.append(f"CHARLS 原折分无法核验。{error}")
            except (ValueError, OSError, KeyError) as error:
                failures.append(f"{ds} · {subset} 暂停。{error}")
                continue

            try:
                groups = design_groups(ds, c)
                design_problem = ""
            except (ValueError, KeyError) as error:
                groups, design_problem = None, str(error)
                failures.append(f"{ds} · {subset} 保留点估计，区间不可评价。{error}")
            scores = {}
            joint = np.bincount(y @ [2, 1], minlength=4)
            for model in MODELS[subset]:
                try:
                    p = saved[[f"{model}_M", f"{model}_R"]].to_numpy(dtype=float)
                    error = score_identity(ds, subset, model, p, y, perf)
                    if subset == "education_mappable" and model == "BASE" and full_base is not None:
                        require(np.allclose(p, full_base.loc[saved.id].to_numpy(), rtol=0, atol=1e-14),
                                "Mapped BASE scores differ from overlapping full-cohort scores")
                except (ValueError, KeyError) as exc:
                    failures.append(f"{ds} · {subset} · {model} 暂停。{exc}")
                    continue
                scores[model] = p
                if subset == "common_pair":
                    full_base = saved.set_index("id")[["BASE_M", "BASE_R"]]
                dsgn = "不可评价" if groups is None else f"{sum(map(len, groups))} 簇 / {len(groups)} 抽样层"
                notes.append((ds, subset, model, *expected, capacity(len(c)), *joint[::-1], dsgn,
                              error, str(predfile.relative_to(ROOT))))
            if scores:
                id_order = np.argsort(np.argsort(ids, kind="stable"), kind="stable")
                ready[(ds, subset)] = (scores, y, id_order, groups, design_problem)
    return ready, notes, failures


def capacity(n):
    return (n + 9) // 10


def select_lists(p, id_order, original_pos, copy_pos):
    """No outcome input. Match OPT01 average ranks and native-ID sorting."""
    ranks = rankdata(p, axis=0, method="average") / len(p)
    score = np.column_stack([p, .5*ranks[:, 0] + .5*ranks[:, 1]])
    return np.stack([np.lexsort((copy_pos, original_pos, id_order, -s))[:capacity(len(p))]
                     for s in score.T])


def capture(picked, y):
    return y[picked].sum(axis=1)


def losses(counts, totals):
    return 100*(np.array([counts[0, 0], counts[1, 1]]) - counts)/totals


def info(ds, subset, model, y):
    joint = np.bincount(y @ [2, 1], minlength=4)
    return dict(cohort=ds, predictor_set=model, evaluation_subset=subset,
                analysis_role=("bridge" if ds == "CHARLS" else "primary_external"
                               if subset == "common_pair" else "secondary_external"),
                horizon_approx_years=HORIZON[ds], evaluation_n=len(y), selection_capacity=capacity(len(y)),
                M_events=int(y[:, 0].sum()), R_events=int(y[:, 1].sum()),
                any_positive_events=int(len(y)-joint[0]), both_positive_events=int(joint[3]),
                **{f"{k}_cohort_n": int(v) for k, v in zip(JOINT_KEYS, joint)})


def point_estimates(p, y, id_order, meta):
    ordinal = np.arange(len(p))
    picked = select_lists(p, id_order, ordinal, ordinal)
    k = meta["selection_capacity"]
    require(all(np.unique(rows).size == k for rows in picked), "Invalid point-estimate membership")
    counts = capture(picked, y)
    totals = y.sum(axis=0)
    observed_losses = losses(counts, totals)
    maximum = observed_losses.max(axis=1)
    joint_rows = []
    comparison = []
    for j, (strategy, label) in enumerate(STRATEGIES.items()):
        joint = np.bincount(y[picked[j]] @ [2, 1], minlength=4)
        any_pos = k - joint[0]
        row = dict(meta, strategy=strategy, strategy_label=label, selected_n=k,
                   **{f"{key}_selected_n": int(value) for key, value in zip(JOINT_KEYS, joint)},
                   any_positive_captured_n=int(any_pos), both_positive_captured_n=int(joint[3]),
                   any_positive_capture_pct=100*any_pos/meta["any_positive_events"]
                   if meta["any_positive_events"] else np.nan,
                   both_positive_capture_pct=100*joint[3]/meta["both_positive_events"]
                   if meta["both_positive_events"] else np.nan)
        joint_rows.append(row)
        overlap = [len(np.intersect1d(picked[j], a, assume_unique=True)) for a in picked[:2]]
        comparison.append(dict(row, M_captured_n=int(counts[j, 0]), R_captured_n=int(counts[j, 1]),
                               M_capture_pct=100*counts[j, 0]/totals[0], R_capture_pct=100*counts[j, 1]/totals[1],
                               M_positive_in_list_pct=100*counts[j, 0]/k, R_positive_in_list_pct=100*counts[j, 1]/k,
                               M_observed_loss_pp=observed_losses[j, 0], R_observed_loss_pp=observed_losses[j, 1],
                               worst_observed_loss_pp=maximum[j],
                               **{f"overlap_{s}_n": a for s, a in zip("AB", overlap)},
                               **{f"overlap_{s}_pct": 100*a/k for s, a in zip("AB", overlap)},
                               **{f"jaccard_{s}": a/(2*k-a) for s, a in zip("AB", overlap)}))
    return comparison, joint_rows, counts, maximum


def draw(groups, rng):
    return np.concatenate([stratum[i] for stratum in groups
                           for i in rng.integers(0, len(stratum), size=len(stratum))])


def bootstrap(ds, subset, scores, y, order, groups):
    stream = [SEED, list(ACTIVITIES).index(ds), list(MODELS).index(subset)]
    rng = np.random.default_rng(np.random.SeedSequence(stream))
    if groups is None:
        return np.empty((0, 4), int), {m: np.empty((0, 2, 2)) for m in scores}, stream
    sizes = np.empty((B, 4), dtype=int)
    values = {m: np.full((B, 2, 2), np.nan) for m in scores}
    for b in range(B):
        ix = draw(groups, rng)
        yy = y[ix]
        totals = yy.sum(axis=0)
        sizes[b] = (len(ix), capacity(len(ix)), *totals)
        if not totals.all():
            continue
        # Same copies for A/B/C and both mapped model blocks; original position
        # precedes the resample position, which breaks ties among identical copies.
        copy_pos = np.arange(len(ix))
        for model, p in scores.items():
            picked = select_lists(p[ix], order[ix], ix, copy_pos)
            counts = capture(picked, yy)
            values[model][b] = 100*(counts[2] - counts[:2])/totals
    return sizes, values, stream


def analyze(ready):
    comparison_rows, joint_rows, diff_rows, boot_rows = [], [], [], []
    replicate_frames = []
    for (ds, subset), (scores, y, order, groups, problem) in ready.items():
        point = {model: point_estimates(p, y, order, info(ds, subset, model, y))
                 for model, p in scores.items()}
        sizes, values, stream = bootstrap(ds, subset, scores, y, order, groups)
        for model in scores:
            meta = info(ds, subset, model, y)
            comp, joint, counts, worst = point[model]
            comparison_rows.extend(comp)
            joint_rows.extend(joint)
            sims = values[model]
            valid = np.isfinite(sims).all(axis=(1, 2))
            status = "not_estimable_design" if groups is None else (
                "percentile_95" if valid.any() else "not_estimable_no_valid_draws")
            counts_boot = dict(bootstrap_requested=B, bootstrap_attempted=len(sims),
                               bootstrap_valid=int(valid.sum()), bootstrap_invalid=int((~valid).sum()),
                               ci_status=status, design_issue=problem)
            lo, hi = (np.percentile(sims[valid], [2.5, 97.5], axis=0, method="linear")
                      if valid.any() else np.full((2, 2, 2), np.nan))
            deltas = counts[2] - counts[:2]
            for j, contrast in enumerate(CONTRASTS):
                for t, target in enumerate("MR"):
                    total = meta[f"{target}_events"]
                    diff_rows.append(dict(meta, fusion_strategy="C", reference_strategy="AB"[j],
                                          contrast=contrast, target=target, target_event_denominator=total,
                                          fusion_captured_n=int(counts[2, t]),
                                          reference_captured_n=int(counts[j, t]),
                                          capture_count_difference=int(deltas[j, t]),
                                          capture_rate_difference_pp=100*deltas[j, t]/total,
                                          conditional_ci95_low_pp=lo[j, t], conditional_ci95_high_pp=hi[j, t],
                                          worst_loss_reference_pp=worst[j], worst_loss_fusion_pp=worst[2],
                                          worst_loss_improvement_pp=worst[j]-worst[2], **counts_boot))
            diagnostics = {}
            if len(sizes):
                for name, sizes_col in zip(["n", "k", "M_events", "R_events"], sizes.T):
                    diagnostics.update({f"resample_{name}_min": int(sizes_col.min()),
                                        f"resample_{name}_max": int(sizes_col.max())})
                replicate_frames.append(pd.DataFrame(dict(meta, fusion_strategy="C", reference_strategies="A;B",
                                                          replicate=np.arange(1, len(sizes)+1), valid=valid,
                                                          resample_n=sizes[:, 0], resample_k=sizes[:, 1],
                                                          resample_M_events=sizes[:, 2],
                                                          resample_R_events=sizes[:, 3],
                                                          C_vs_A_M_pp=sims[:, 0, 0], C_vs_A_R_pp=sims[:, 0, 1],
                                                          C_vs_B_M_pp=sims[:, 1, 0], C_vs_B_R_pp=sims[:, 1, 1])))
            boot_rows.append(dict(meta, strategies="A;B;C", resampling_unit=RESAMPLING[ds],
                                  clusters=sum(map(len, groups)) if groups else None,
                                  sampling_strata=len(groups) if groups else None,
                                  rng_seed_entropy="/".join(map(str, stream)),
                                  invalid_zero_M=int((sizes[:, 2] == 0).sum()),
                                  invalid_zero_R=int((sizes[:, 3] == 0).sum()), **counts_boot, **diagnostics))
        print(f"{ds} {subset} completed for {', '.join(scores)}", flush=True)
    return (pd.DataFrame(comparison_rows), pd.DataFrame(diff_rows), pd.DataFrame(joint_rows),
            pd.DataFrame(boot_rows), pd.concat(replicate_frames, ignore_index=True)
            if replicate_frames else pd.DataFrame())


def feasibility_report(notes, failures, sources):
    completed = sum(row[1] == "common_pair" for row in notes)
    text = f"""# OPT02 数据可行性

三个主分析中有 **{completed}/3** 个取得可核验资产。原配对队列为基线 M−/R−、随访两个结局均符合原有效性规则的参与者。CHARLS 的 BASE 使用原两次社区分组交叉验证平均 OOF 预测。ELSA 的 BASE 全队列和教育可映射子集使用 Phase I 的保存预测。HRS 两份预测和分析母表使用 PI 锁定的 CORR01 v1.1 当前条目，沿用原 CHARLS 模型对修正后的评价人群生成的概率。BASE 包含年龄、性别、SBP、DBP，BASE_SES 在此基础上加入原教育变量。

| 队列 | 评价子集 | 变量集 | N | M+ | R+ | K | M+R+ | M+R− | M−R+ | M−R− | Bootstrap 设计 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
"""
    for row in notes:
        text += "| " + " | ".join(map(str, row[:-2])) + " |\n"
    text += """
逐人核对唯一非缺失 ID、预测与冻结队列原始行序、M/R 二元结局、无缺失且在 [0,1] 内的预测概率。CHARLS 与 ELSA 的主队列 ID 集合符合原分析锁。CHARLS 两次五折覆盖及社区分组经过核对。教育可映射子集按原 LOW/HIGH 标记匹配，两种变量集使用完全相同的参与者、结局和容量。子集 BASE 概率和主队列重叠参与者的 BASE 概率逐人核对。各预测文件的样本数、事件数和汇总性能指纹与冻结结果相符。性能指纹只用于身份核验。

ELSA 聚类键与原基线家庭键 `idahhw4` 一致。HRS 聚类键可由原 `STRATUM/SECU` 还原，层内 PSU 重采样顺序沿用原方法。CHARLS 和 ELSA 分别以社区和基线家庭进行无分层重采样，表中的 1 个抽样层表示全队列内抽样。所有设计均用于冻结预测条件下的队列评价。

名单沿用 OPT01 的平均秩除以 N、分数降序、原始字符串 ID 升序、原始队列行位置升序。Bootstrap 同一人的重复副本再按该次抽样的行位置升序。所有名单仅以两列概率和确定性排序键生成。点估计每人至多入选一次。
"""
    if failures:
        text += "\n## 受限分析\n\n" + "\n".join(f"- {x}" for x in failures) + "\n"
    else:
        text += "\n所需人群、预测、结局和聚类设计均核对通过。\n"
    text += "\n## 概率文件和性能来源\n\n"
    text += f"冻结汇总性能指纹的最大绝对差为 {max((row[-2] for row in notes), default=float('nan')):.3g}。原模型仅核对保存文件的哈希。下列路径相对于项目根目录。\n\n"
    text += "| 文件 | 已核对的 SHA-256 |\n|---|---|\n"
    for rel, digest in sources.items():
        text += f"| `{rel}` | `{digest}` |\n"
    return text


def figures(out, comparison, differences, plt):
    from matplotlib.lines import Line2D

    main = comparison.loc[comparison.evaluation_subset.eq("common_pair")]
    paired = differences.loc[differences.evaluation_subset.eq("common_pair")]
    color = dict(A="#00639A", B="#A13E00", C="#00735D")
    markers = dict(A="s", B="^", C="D")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(9.4, 3.9), layout="constrained")
        grid = fig.add_gridspec(2, 3, height_ratios=[7.5, 1])
        axs = [fig.add_subplot(grid[0, 0])]
        axs.extend(fig.add_subplot(grid[0, i], sharex=axs[0], sharey=axs[0]) for i in [1, 2])
        legax = fig.add_subplot(grid[1, :])
        legax.set_axis_off()
        fig.suptitle("OPT02-1   Observed event capture with BASE predictions", fontweight="bold")
        for i_panel, (ax, ds) in enumerate(zip(axs, ACTIVITIES)):
            data = main.loc[main.cohort.eq(ds)]
            ax.set_title(ds)
            ax.set_xlabel("M capture (%)")
            ax.tick_params(axis="y", labelleft=(i_panel == 0))
            ax.grid(alpha=.25)
            ax.set_axisbelow(True)
            if data.empty:
                ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center")
                continue
            row = data.iloc[0]
            ax.set_title(f"{ds}  ·  {row.horizon_approx_years} y\n{row.selection_capacity:,} of {row.evaluation_n:,} selected")
            for i, r in enumerate(data.itertuples()):
                ax.scatter(r.M_capture_pct, r.R_capture_pct, marker=markers[r.strategy],
                           color=color[r.strategy], edgecolors="white", linewidth=.8, s=67, zorder=3)
                offsets = [(6, -12), (5, 5), (-7, -9)]
                ax.annotate(r.strategy, (r.M_capture_pct, r.R_capture_pct), xytext=offsets[i],
                            textcoords="offset points", ha="right" if i == 2 else "left",
                            color=color[r.strategy], fontweight="bold")
        axs[0].set_ylabel("R capture (%)")
        for axis, col in [("x", "M_capture_pct"), ("y", "R_capture_pct")]:
            setattr_limits = axs[0].set_xlim if axis == "x" else axs[0].set_ylim
            lo, hi = main[col].min(), main[col].max()
            setattr_limits(lo-max(.6, .13*(hi-lo)), hi+max(.6, .13*(hi-lo)))
        handles = [Line2D([], [], color=color[s], marker=markers[s], linestyle="", markersize=7,
                          label=f"{s}  {label}") for s, label in STRATEGIES.items()]
        legax.legend(handles=handles, loc="center", ncol=3, frameon=False)
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"Figure_OPT02-1.{ext}", dpi=300)
        plt.close(fig)

        fig = plt.figure(figsize=(9.4, 7.0), layout="constrained")
        grid = fig.add_gridspec(2, 3, height_ratios=[1.04, 1])
        bar = fig.add_subplot(grid[0, :])
        fig.suptitle("OPT02-2   Fixed-capacity gains and trade-offs with BASE", fontweight="bold")
        bar.set_title("A   Worst observed capture loss", loc="left", fontweight="bold")
        for i, s in enumerate(STRATEGIES):
            vals = main.loc[main.strategy.eq(s)].set_index("cohort").worst_observed_loss_pp.reindex(ACTIVITIES)
            x = np.arange(len(ACTIVITIES)) + (i-1)*.22
            bar.bar(x, vals, width=.21, color=color[s], label=s,
                    edgecolor="#242424", linewidth=.4, hatch={"A": "", "B": "//", "C": ".."}[s])
            for xx, v in zip(x, vals):
                if np.isfinite(v):
                    bar.annotate(f"{v:.2f}", (xx, v), xytext=(0, 3 if v >= 0 else -4),
                                 textcoords="offset points", ha="center",
                                 va="bottom" if v >= 0 else "top", fontsize=9)
        bar.axhline(0, color="#373737", lw=.8)
        bar.set_xticks(np.arange(len(ACTIVITIES)), list(ACTIVITIES))
        bar.set_ylabel("Worst loss (percentage points)")
        bar.margins(y=.17)
        bar.grid(axis="y", alpha=.25)
        bar.set_axisbelow(True)
        bar.legend(handles=[h for h in bar.containers], labels=[f"{s}  {STRATEGIES[s]}" for s in STRATEGIES],
                   ncol=3, frameon=False, loc="upper right")
        forest = grid[1, :].subgridspec(2, 3, height_ratios=[.13, 1])
        ftitle = fig.add_subplot(forest[0, :])
        ftitle.set_axis_off()
        ftitle.text(0, .5, "B   Paired capture differences with conditional 95% intervals",
                    transform=ftitle.transAxes, va="center", fontweight="bold")
        lower = []
        for i, ds in enumerate(ACTIVITIES):
            ax = fig.add_subplot(forest[1, i], sharex=lower[0] if lower else None)
            lower.append(ax)
            ax.set_title(ds)
            ax.axvline(0, color="#484848", lw=.8)
            ax.axhline(1.5, color="#BBC0C5", lw=.8)
            ax.set_yticks([3, 2, 1, 0], ["C vs A · M", "C vs A · R", "C vs B · M", "C vs B · R"])
            ax.tick_params(axis="y", length=0, labelleft=(i == 0))
            ax.set_ylim(-.6, 3.6)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.24)
            data = paired.loc[paired.cohort.eq(ds)]
            if data.empty:
                ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center")
                continue
            for yy, row in zip([3, 2, 1, 0], data.itertuples(), strict=True):
                col = "#00639A" if row.target == "M" else "#A13E00"
                if np.isfinite(row.conditional_ci95_low_pp):
                    ax.hlines(yy, row.conditional_ci95_low_pp, row.conditional_ci95_high_pp, color=col, lw=1.55)
                    ax.vlines([row.conditional_ci95_low_pp, row.conditional_ci95_high_pp],
                              yy-.08, yy+.08, color=col, lw=1.1)
                ax.plot(row.capture_rate_difference_pp, yy, "o" if row.target == "M" else "s", color=col, ms=5)
        lower[1].set_xlabel("Capture difference (percentage points, positive favors C)")
        values = paired[["capture_rate_difference_pp", "conditional_ci95_low_pp", "conditional_ci95_high_pp"]]
        lim = max(2., np.ceil(np.nanmax(np.abs(values.to_numpy()))+.5))
        lower[0].set_xlim(-lim, lim)
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"Figure_OPT02-2.{ext}", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feasibility-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sources = {}
    ready, notes, failures = preflight(load_provenance(), sources)
    (out / "OPT02_DATA_FEASIBILITY.md").write_text(feasibility_report(notes, failures, sources), encoding="utf-8")
    print(f"Feasible prediction sets: {len(notes)}. Recorded branch limitations: {len(failures)}.", flush=True)
    if args.feasibility_only or not ready:
        return

    comp, diff, joint, boot, draws = analyze(ready)
    for key, frame in {"STRATEGY_COMPARISON": comp, "PAIRED_CAPTURE_DIFFERENCES": diff,
                       "JOINT_OUTCOME_CAPTURE": joint, "BOOTSTRAP_SUMMARY": boot}.items():
        frame.to_csv(out / f"OPT02_{key}.csv", index=False, float_format="%.15g")
    if not draws.empty:
        draws.to_csv(out / "OPT02_BOOTSTRAP_PAIRED_DRAWS.csv.gz", index=False, float_format="%.15g",
                     compression={"method": "gzip", "mtime": 0})
    with tempfile.TemporaryDirectory(prefix="opt02-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if comp.evaluation_subset.eq("common_pair").any():
            figures(out, comp, diff, plt)
    record = dict(script_sha256=sha(Path(__file__)), role="EXECUTOR", evidence="CANDIDATE",
                  bootstrap_requested=B, seed=SEED, stream="PCG64; SeedSequence([seed, cohort index, subset index])",
                  interval="paired 2.5th and 97.5th percentiles, linear interpolation; target contrasts only",
                  nominal_capacity="ceil(0.10*N), recomputed within each draw",
                  assumptions="Unweighted source-conditional evaluation; frozen predictions; all sampled "
                              "cluster copies retained; HRS draws observed PSUs with replacement within each stratum.",
                  packages=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                scipy=scipy.__version__, pyarrow=pyarrow.__version__, matplotlib=matplotlib.__version__),
                  checked_inputs=sources, limitations=failures,
                  opt01_reference_sha256={name: sha(HERE.parent / "OPT01" / name)
                                          for name in ["opt01.py", "OPT01_SCIENTIFIC_REPORT.md",
                                                       "OPT01_STRATEGY_COMPARISON.csv"]})
    (out / "OPT02_RUN_RECORD.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
