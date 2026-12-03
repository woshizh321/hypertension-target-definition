"""Reproduce OPT01 from local frozen CHARLS assets and export aggregates only."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import rankdata, spearmanr

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import expected_sha256, workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
PROD = HERE.parents[1] / "analysis/LABELBIAS_PROD01"
N, K = 5303, 531
TARGETS = ["M1", "R1"]
SCORES = ["FULL_M", "FULL_R"]
JOINT = np.array([4512, 189, 524, 78])  # index = 2*M + R
ASSETS = {
    "oof": ("03_aim3/PROD01_CHARLS_OOF_PREDICTIONS.parquet",
            expected_sha256(PROD / "03_aim3/PROD01_CHARLS_OOF_PREDICTIONS.parquet")),
    "folds": ("03_aim3/PROD01_PAIRED_FOLD_ASSIGNMENTS.csv",
              expected_sha256(PROD / "03_aim3/PROD01_PAIRED_FOLD_ASSIGNMENTS.csv")),
    "cohort": ("08_analytic_inputs/BASELINE_LABEL_PREDICTORS_CHARLS.parquet",
               expected_sha256(PROD / "08_analytic_inputs/BASELINE_LABEL_PREDICTORS_CHARLS.parquet")),
    "ranks": ("03_aim3/PROD01_AIM3_RISK_RANK_COMPARISON.csv",
              expected_sha256(PROD / "03_aim3/PROD01_AIM3_RISK_RANK_COMPARISON.csv")),
    "lock": ("00_lock/PROD01_ANALYSIS_LOCK.json",
             expected_sha256(PROD / "00_lock/PROD01_ANALYSIS_LOCK.json")),
    "sort_source": ("09_code/03_aim3_prediction.py",
                    expected_sha256(PROD / "09_code/03_aim3_prediction.py")),
}
PATHS = {key: PROD / rel for key, (rel, _) in ASSETS.items()}
STRATEGIES = {
    "A": "M-only", "B": "R-only", "C": "Equal-weight rank fusion",
    "D": "Equal-weight normalized probability fusion", "E": "Minimax regret",
}
MIP_OPTIONS = {
    "mip_rel_gap": 0., "mip_abs_gap": 1e-8, "mip_feasibility_tolerance": 1e-9,
    "threads": 1, "random_seed": 0, "time_limit": 120.,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top(score, ids):
    # Phase I highmask rule, including the original row ordinal as tertiary key.
    order = np.lexsort((np.arange(len(ids)), ids, -score))
    return np.sort(order[:K])


def checked_ids(frame):
    require(frame.id.notna().all(), "Missing ID")
    ids = frame.id.astype(str)
    require(ids.is_unique and not ids.str.strip().eq("").any(), "Duplicate or blank ID")
    return ids.to_numpy()


def feasibility():
    for key, (_, digest) in ASSETS.items():
        require(sha(PATHS[key]) == digest, f"Frozen {key} SHA-256 mismatch")
    cohort = pd.read_parquet(PATHS["cohort"], columns=["id", "cluster", "aim3_common", *TARGETS])
    cohort = cohort.loc[cohort.aim3_common].reset_index(drop=True)
    oof = pd.read_parquet(PATHS["oof"], columns=["id", "cluster", *SCORES, *TARGETS])
    ids = checked_ids(oof)
    require(len(cohort) == len(ids) == N and np.array_equal(ids, checked_ids(cohort)),
            "Cohort and OOF ID/order mismatch")
    require(cohort.cluster.notna().all() and oof.cluster.notna().all(), "Missing community")
    community = cohort.cluster.astype(str)
    require(not community.str.strip().eq("").any()
            and community.equals(oof.cluster.astype(str)), "Cohort and OOF community mismatch")
    sample = next(s for s in json.loads(PATHS["lock"].read_text())["samples"]
                  if (s["dataset"], s["aim"]) == ("CHARLS", "AIM3_COMMON"))
    key_hash = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    require(sample["ordered_native_key_sha256"] == key_hash, "Locked cohort ID hash mismatch")

    folds = pd.read_csv(PATHS["folds"], dtype={"id": str, "cluster": str})
    require(folds.notna().all().all() and len(folds) == 2 * N
            and not folds.duplicated(["id", "repeat"]).any(), "Invalid fold keys or row count")
    require(set(map(tuple, folds[["repeat", "fold"]].drop_duplicates().to_numpy()))
            == {(r, f) for r in range(2) for f in range(5)}, "Incorrect repeat/fold cells")
    for _, repeat in folds.groupby("repeat"):
        require(set(repeat.id) == set(ids), "Incomplete held-out assignment for a repeat")
    require(folds.cluster.equals(folds.id.map(pd.Series(community.to_numpy(), index=ids))),
            "Fold/community mismatch")
    require(folds.groupby(["repeat", "cluster"]).fold.nunique().eq(1).all(),
            "Community split across held-out folds within a repeat")

    y = cohort[TARGETS].to_numpy()
    require(np.isin(y, [0, 1]).all() and np.array_equal(y, oof[TARGETS].to_numpy()),
            "Invalid or mismatched frozen outcomes")
    y = y.astype(int)
    require(np.array_equal(np.bincount(y @ [2, 1], minlength=4), JOINT)
            and tuple(y.sum(axis=0)) == (602, 267), "Frozen event counts mismatch")

    preds = oof[["id", *SCORES]].copy()
    p = preds[SCORES].to_numpy()
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            and (p.sum(axis=0) > 0).all(), "Invalid OOF probabilities")
    rho = spearmanr(p[:, 0], p[:, 1]).statistic
    a, b = (top(p[:, j], ids) for j in range(2))
    for j, fitted in enumerate((a, b)):
        original_order = sorted(range(N), key=lambda i: (-p[i, j], ids[i], i))
        require(np.array_equal(fitted, sorted(original_order[:int(np.ceil(.1*N))])),
                "Phase I participant-level list mismatch")
    shared = len(np.intersect1d(a, b))
    ranks = pd.read_csv(PATHS["ranks"]).query(
        "dataset == 'CHARLS' and domain == 'INTERNAL_COMMON_PAIR' and block == 'FULL'")
    spearman_ref = ranks.loc[ranks.metric.eq("Spearman"), "value"].item()
    top_ref = ranks.loc[ranks.fraction.eq("0.1")].set_index("metric").value
    require(abs(rho - spearman_ref) < 1e-12 and round(rho, 3) == .917,
            "Unrounded Phase I rank correlation mismatch")
    require(len(a) == len(b) == K == top_ref["top_N"]
            and shared == top_ref["concordant_high_N"] == top_ref["overlap_N"] == 354
            and K - shared == top_ref["M_high_only_N"] == top_ref["R_high_only_N"] == 177
            and N - (2*K - shared) == top_ref["concordant_low_N"]
            and abs(shared/K - top_ref["overlap_fraction"]) < 1e-12,
            "Phase I top-list aggregate mismatch")
    return preds, f"""# OPT01 数据可行性

**核查通过。** Phase I 冻结 CHARLS 2013–2015 配对队列支持探索性 OPT01。原队列为基线 M−/R−、随访两个结局均符合原有效性规则的参与者。M 是原测量定义，R 是原医生或卫生专业人员识别定义。

| 检查 | 核查值 |
|---|---|
| 队列与 OOF | {N:,} 人，一人一行，ID 与原始行序逐一相符，锁定 ID 集合哈希一致 |
| 社区与原始折分 | {community.nunique()} 个社区，{len(folds):,} 条折分记录。每人每重复恰有一个留出折，共两次重复、每次五折。社区键逐一匹配，社区在同一重复内无跨折 |
| M 与 R 结局 | 602、267 例。冻结队列与 OOF 所附结局逐人完全一致。两处结局同源 |
| M+R+ / M+R− / M−R+ / M−R− | 78 / 524 / 189 / 4,512。至少一个结局阳性 791 人 |
| FULL 平均 OOF 概率 | 两列均无缺失、无非有限值，范围均在 [0,1]。M {p[:, 0].min():.9f}–{p[:, 0].max():.9f}，R {p[:, 1].min():.9f}–{p[:, 1].max():.9f} |
| Spearman ρ | 重算 {rho:.16f}，Phase I 存档 {spearman_ref:.16f}，绝对差 {abs(rho-spearman_ref):.2g} |
| 原始名单 | M-only 和 R-only 各 531 人。交集 354 人（66.6666666667%），各自独占 177 人，均未入选 4,595 人 |

原名单按分数降序、原始 ID 字符串升序、原始行号升序排序。以独立排序实现逐人复核两份名单，并与冻结排名 CSV 的未四舍五入值核对。每人每目标的两个留出预测已由 Phase I 平均后保存。STAB01 此前在原折分上复现两列 OOF 和两个原始名单，概率最大绝对差为 0。本次依据冻结文件及其哈希复用已保存结果。

## 权威来源

下列路径相对于 LABELBIAS 项目根目录。实际文件 SHA-256 均核对通过。

| 文件 | SHA-256 |
|---|---|
""" + "".join(f"| `analysis/LABELBIAS_PROD01/{rel}` | `{digest}` |\n"
              for rel, digest in ASSETS.values()) + """
其他上下文来自 `PHASEII/STAB01/STAB01_SCIENTIFIC_PROTOCOL.md`、`PHASEII/STAB01/RESULTS/STAB01_REPRODUCIBILITY_QC.md` 和 `PHASEII/FINALFIX01/FINALFIX01_SUBMISSION_GATE_REPORT.md`。FINALFIX01 的 S19 报告相同的 CHARLS 联合结局计数，并保留 STAB01 的审计边界。OPT01 仅向交付目录写入汇总结果。
"""


def select_lists(preds):
    """No outcome input. Return fixed memberships before evaluation."""
    ids = preds.id.astype(str).to_numpy()
    p = preds[SCORES].to_numpy()
    mass = p / p.sum(axis=0)
    ranks = rankdata(p, axis=0, method="average") / len(ids)
    a, b = (top(p[:, j], ids) for j in range(2))
    c = top(.5 * ranks[:, 0] + .5 * ranks[:, 1], ids)
    grid = {}
    for step in range(21):
        w = step / 20
        grid[w] = top(w * mass[:, 0] + (1 - w) * mass[:, 1], ids)
    require(np.array_equal(grid[1.], a) and np.array_equal(grid[0.], b),
            "Grid endpoints differ from reference strategies")
    best = np.array([mass[a, 0].sum(), mass[b, 1].sum()])
    e, solver = minimax(mass, best, ids)
    lists = dict(zip(STRATEGIES, (a, b, c, grid[.5], e), strict=True))
    require(all(len(np.unique(i)) == K and i.min() >= 0 and i.max() < N
                for i in [*lists.values(), *grid.values()]), "Invalid list capacity or membership")
    return lists, grid, mass, best, solver


def minimax(mass, best, ids):
    # Put the binary variables in native string-ID order with a fixed solver
    # configuration. Retain its returned incumbent on any equal objective.
    order = np.argsort(ids, kind="stable")
    # Express the two regret rows and z in percentage points for scaling.
    matrix = np.vstack((np.column_stack((-100 * mass[order].T, -np.ones(2))),
                        np.r_[np.ones(len(order)), 0.]))
    constraint = LinearConstraint(matrix, [-np.inf, -np.inf, K], [*-100 * best, K])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected:.*passed to HiGHS")
        result = milp(np.r_[np.zeros(len(order)), 1.],
                      integrality=np.r_[np.ones(len(order)), 0],
                      bounds=Bounds(0, np.r_[np.ones(len(order)), np.inf]),
                      constraints=constraint, options=MIP_OPTIONS.copy())
    require(result.x is not None and result.status in (0, 1),
            f"Minimax returned no usable feasible result (status {result.status})")
    binary = np.rint(result.x[:-1])
    binary_error = float(np.max(np.abs(result.x[:-1] - binary)))
    require(binary_error <= 1e-7 and np.isin(binary, [0, 1]).all() and binary.sum() == K,
            "Minimax integrality or capacity mismatch")
    selected = np.sort(order[binary.astype(bool)])
    loss = 100 * (best - mass[selected].sum(axis=0))
    feasible_resid = max(0., -result.x[-1], *(loss - result.x[-1]))
    require(feasible_resid <= 1e-7 and abs(max(loss) - result.fun) <= 1e-7,
            "Minimax constraints or recomputed objective mismatch")
    bound = float(result.mip_dual_bound)
    upper = float(max(loss))
    info = dict(status=int(result.status), message=str(result.message), objective_pp=float(result.fun),
                recomputed_objective_pp=upper, lower_bound_pp=bound,
                recomputed_gap_pp=max(0., upper - bound), relative_gap=float(result.mip_gap),
                nodes=int(result.mip_node_count), selected_n=len(selected),
                max_integrality_residual=binary_error, max_constraint_violation_pp=float(feasible_resid),
                optimal_to_tolerance=bool(result.status == 0 and abs(upper - bound) <= 1e-7))
    return selected, info


def evaluate(preds, lists, grid, mass, best, solver):
    outcomes = pd.read_parquet(PATHS["oof"], columns=["id", *TARGETS])
    outcomes["id"] = outcomes.id.astype(str)
    y = preds[["id"]].assign(id=preds.id.astype(str)).merge(
        outcomes, on="id", how="left", validate="one_to_one")[TARGETS].to_numpy(dtype=int)
    joint = y @ [2, 1]
    totals = y.sum(axis=0)
    baseline = np.array([y[lists["A"], 0].sum(), y[lists["B"], 1].sum()])

    def metrics(i):
        m, r = y[i].sum(axis=0)
        expected = mass[i].sum(axis=0)
        expected_loss = 100 * (best - expected)
        observed = 100 * np.array([m, r]) / totals
        observed_loss = 100 * (baseline - [m, r]) / totals
        overlap_a = len(np.intersect1d(i, lists["A"]))
        overlap_b = len(np.intersect1d(i, lists["B"]))
        both, m_only, r_only, neither = np.bincount(joint[i], minlength=4)[::-1]
        union = both + m_only + r_only
        return dict(
            selected_n=len(i), M_captured_n=int(m), R_captured_n=int(r),
            M_observed_capture_pct=observed[0], R_observed_capture_pct=observed[1],
            M_observed_loss_pp=observed_loss[0], R_observed_loss_pp=observed_loss[1],
            worst_observed_loss_pp=max(observed_loss),
            M_expected_capture_pct=100*expected[0], R_expected_capture_pct=100*expected[1],
            M_expected_loss_pp=expected_loss[0], R_expected_loss_pp=expected_loss[1],
            worst_expected_loss_pp=max(expected_loss),
            M_positive_in_list_pct=100*m/K, R_positive_in_list_pct=100*r/K,
            M_pos_R_pos_n=both, M_pos_R_neg_n=m_only, M_neg_R_pos_n=r_only, M_neg_R_neg_n=neither,
            any_positive_n=union, any_positive_capture_pct=100*union/(N-JOINT[0]),
            both_positive_capture_pct=100*both/JOINT[3],
            overlap_A_n=overlap_a, overlap_A_pct=100*overlap_a/K, jaccard_A=overlap_a/(2*K-overlap_a),
            overlap_B_n=overlap_b, overlap_B_pct=100*overlap_b/K, jaccard_B=overlap_b/(2*K-overlap_b),
        )

    comparison = pd.DataFrame({"strategy": s, "strategy_label": STRATEGIES[s], **metrics(i)}
                              for s, i in lists.items())
    joint_table = comparison[["strategy", "strategy_label", "selected_n", "M_pos_R_pos_n",
                              "M_pos_R_neg_n", "M_neg_R_pos_n", "M_neg_R_neg_n",
                              "any_positive_n", "any_positive_capture_pct",
                              "both_positive_capture_pct"]]
    grid_table = pd.DataFrame({"w_M": w, "w_R": 1-w, **metrics(i),
                               "same_list_as_E": np.array_equal(i, lists["E"])}
                              for w, i in grid.items())
    e = comparison.set_index("strategy").loc["E"]
    for kind in ["expected", "observed"]:
        metric = f"worst_{kind}_loss_pp"
        grid_table[f"grid_minus_E_{metric}"] = grid_table[metric] - e[metric]
    require(abs(e.worst_expected_loss_pp - solver["recomputed_objective_pp"]) <= 1e-10,
            "Minimax solve and evaluation disagree")
    return comparison, joint_table, grid_table


def figures(out, comparison, grid, plt):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, (ax, legend_ax) = plt.subplots(2, 1, figsize=(7.5, 5.6),
                                           height_ratios=[5.1, 1], layout="constrained")
        legend_ax.set_axis_off()
        x, y = "M_observed_capture_pct", "R_observed_capture_pct"
        ax.plot(grid[x], grid[y], "o--", color="#68727B", lw=1.15, ms=4,
                label="Fixed probability-fusion grid (21 weights)")
        markers = ["s", "^", "D", "P", "*"]
        colors = ["#0063A3", "#A13D00", "#7D3C89", "#00765E", "#161A20"]
        for row, marker, color in zip(comparison.itertuples(), markers, colors, strict=True):
            ax.scatter(getattr(row, x), getattr(row, y), marker=marker, color=color,
                       s=175 if row.strategy == "E" else 83, edgecolor="white",
                       linewidth=.75, zorder=4, label=f"{row.strategy}  {row.strategy_label}")
        ax.set(xlabel="M observed event capture (%)", ylabel="R observed event capture (%)",
               title="OPT01-1   Observed capture across 531-person lists")
        ax.grid(alpha=.25)
        handles, labels = ax.get_legend_handles_labels()
        legend_ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="center",
                         ncol=2, frameon=False)
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"Figure_OPT01-1.{ext}", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.7, 4.6), layout="constrained")
        ix = np.arange(len(comparison))
        for shift, kind, color, hatch in [(-.18, "Expected", "#126B91", ""),
                                          (.18, "Observed", "#AD4800", "//")]:
            values = comparison[f"worst_{kind.lower()}_loss_pp"]
            bars = ax.bar(ix + shift, values, width=.34, color=color, hatch=hatch,
                          edgecolor="#222222", linewidth=.35, label=kind)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.axhline(0, color="#252525", lw=.7)
        ax.set_xticks(ix, ["A\nM-only", "B\nR-only", "C\nRank fusion",
                           "D\nProbability fusion", "E\nMinimax regret"])
        ax.margins(y=.17)
        ax.set(ylabel="Worst target loss (percentage points)",
               title="OPT01-2   Expected and observed loss")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"Figure_OPT01-2.{ext}", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feasibility-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    preds, audit = feasibility()
    (out / "OPT01_DATA_FEASIBILITY.md").write_text(audit, encoding="utf-8")
    print(f"Feasibility verified for {len(preds)} cohort rows", flush=True)
    if args.feasibility_only:
        return

    lists, grid, mass, best, solver = select_lists(preds)
    print(json.dumps(solver, allow_nan=False), flush=True)
    comparison, joint_table, grid_table = evaluate(preds, lists, grid, mass, best, solver)
    comparison.to_csv(out / "OPT01_STRATEGY_COMPARISON.csv", index=False, float_format="%.15g")
    joint_table.to_csv(out / "OPT01_JOINT_OUTCOME_CAPTURE.csv", index=False, float_format="%.15g")
    grid_table.to_csv(out / "OPT01_WEIGHT_TRADEOFF.csv", index=False, float_format="%.15g")

    with tempfile.TemporaryDirectory(prefix="opt01-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figures(out, comparison, grid_table, plt)
    record = {
        "milp": solver, "milp_options": MIP_OPTIONS,
        "milp_ties": "Ascending native string-ID variable order, one thread, seed 0. "
                    "Keep the incumbent returned by HiGHS. No secondary objective.",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "pyarrow": pyarrow.__version__, "matplotlib": matplotlib.__version__},
        "script_sha256": sha(Path(__file__)),
        "expected_reference_capture_pct": dict(zip(["M", "R"], 100 * best, strict=True)),
        "oof_mean_prediction_pct": dict(zip(["M", "R"], 100 * preds[SCORES].mean(), strict=True)),
    }
    (out / "OPT01_RUN_RECORD.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
