"""Rebuild the FIGTAB01 evidence and editable-table inputs from frozen assets."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.stats import rankdata
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


PROD = Path("analysis/LABELBIAS_PROD01")
AIM = PROD / "03_aim3"
HRS = Path("adjudication/HRS_R_CORR01")
CORR = HRS / "04_dependent_results"
LOCK = Path("adjudication/HRS_R_CORR01_PI_LOCK/CORR01_CURRENT_AUTHORITY_MANIFEST_v1_1.json")
SAP = Path("protocol/LABELBIAS_SAP01_R1/03_events")
STAB = Path("PHASEII/STAB01/RESULTS")
RANKS = AIM / "PROD01_AIM3_RISK_RANK_COMPARISON.csv"
DESIGN_LOCK = PROD / "00_lock/PROD01_ANALYSIS_LOCK.md"
MODELS = ("B0", "B1", "M1", "M2", "M3")
MAIN_MODELS = ("B0", "B1", "M1", "M3")
TARGETS = ("M", "R")
COHORTS = ("CHARLS", "ELSA", "HRS CORR01")
CONTEXT = {
    "CHARLS": (2013, 2015, 2, "2013–2015", "Grouped CHARLS out-of-fold cross-fitting"),
    "ELSA": (4, 6, 4, "Waves 4–6", "Frozen full-development CHARLS model"),
    "HRS CORR01": (2014, 2018, 4, "2014–2018", "Frozen full-development CHARLS model"),
}
INTERNAL = "INTERNAL_COMMON_PAIR"
EXTERNAL = "EXTERNAL_FULL_COMMON_PAIR"
PHASE_CI = "95% paired full-pipeline percentile cluster bootstrap"
FIXED_CI = "95% paired percentile cluster bootstrap conditional on frozen scores"
EMPIRICAL = "Empirical P5–P95"
FIXED_REFIT = "CHARLS FULL, fixed cohort and original folds, OPT04 draws 1–50"
PROB_FILES = {
    "CHARLS": AIM / "PROD01_CHARLS_OOF_PREDICTIONS.parquet",
    "ELSA": AIM / "PROD01_EXTERNAL_BASE_FULL_PREDICTIONS_ELSA.parquet",
    "HRS CORR01": CORR / "restricted/CORR01_FULL_PREDICTIONS.parquet",
}
BASE_FILES = {
    name: PROD / f"08_analytic_inputs/BASELINE_LABEL_PREDICTORS_{name}.parquet"
    for name in COHORTS[:2]
}
BASE_FILES["HRS CORR01"] = HRS / "03_corrected_derivations/restricted/CORR01_HRS_BASELINE_LABEL_PREDICTORS.parquet"
FLOW_FILES = dict.fromkeys(COHORTS[:2], AIM / "PROD01_AIM3_COHORT_FLOW.csv")
FLOW_FILES["HRS CORR01"] = CORR / "CORR01_HRS_EXTERNAL_COHORT_FLOW.csv"
OPT04_SEL = Path("PHASEIII/OPT04/restricted/selection_and_average_probabilities.npz")
OPT04_KEY = Path("PHASEIII/OPT04/restricted/cohort_key.parquet")
PAIRS = Path("PHASEIII/OPT08/OPT08_REFIT_PAIR_COMPARISONS.csv")
STAB_RESULTS = STAB / "STAB01_STABILITY_RESULTS.csv"
STATE_CODES = {"00": 0, "10": 2, "01": 1, "11": 3}
SOURCE_COLUMNS = [
    "asset", "panel", "metric", "cohort", "predictor_set", "target", "model",
    "evaluation_context", "n", "capacity", "numerator", "denominator", "estimate",
    "unit", "uncertainty_type", "lower", "upper", "mcse", "source_file",
    "source_locator", "uncertainty_source", "calculation",
]


def opt(stage, suffix):
    return Path(f"PHASEIII/{stage}/{stage}_{suffix}.csv")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def match(actual, expected, label):
    require(np.allclose(actual, expected, rtol=0, atol=1e-10), f"{label} disagrees with authority")


def one(frame, **key):
    for col, val in key.items():
        frame = frame.loc[frame[col].isna() if val is None else frame[col].eq(val)]
    require(len(frame) == 1, f"Expected one row for {key}, obtained {len(frame)}")
    return frame.iloc[0]


def ids(frame):
    require(frame.id.is_unique and frame.id.notna().all(), "Invalid participant key")
    return frame.id.astype(str).to_numpy()


def top(scores, participant_ids, k):
    return np.lexsort((np.arange(len(scores)), participant_ids, -scores))[:k]


def states(outcomes):
    return np.bincount(outcomes @ [2, 1], minlength=4)


def ci_args(row, source):
    require(int(row.valid_bootstrap_N) == 200, f"Unexpected replicate count in {source}")
    return dict(uncertainty_type=PHASE_CI, lower=row.CI95_low, upper=row.CI95_high,
                uncertainty_source=str(source), uncertainty_n=200)


def summary(values):
    values = np.asarray(values)
    sd = float(values.std(ddof=1))
    lo, hi = np.quantile(values, [.05, .95])
    return dict(estimate=float(values.mean()), lower=float(lo), upper=float(hi),
                mcse=sd / math.sqrt(len(values)), uncertainty_n=len(values),
                uncertainty_type=EMPIRICAL)


class Build:
    def __init__(self, project, out):
        self.project, self.out = project, out
        out.mkdir()
        for name in ["Main_Figures", "Main_Tables", "Supplementary", "Source_Data"]:
            (out / name).mkdir()
        (out / "Source_Data/Restricted").mkdir(mode=0o700)
        self.input_hashes = {}
        self.expected = {}
        self.rows = []
        self.supplement = []
        self.checks = []

    def input(self, rel):
        rel = str(rel)
        path = self.project / rel
        if rel not in self.input_hashes:
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            self.input_hashes[rel] = dict(project_relative_path=rel, sha256=sha,
                                          bytes=path.stat().st_size)
        expected = self.expected.get(rel)
        if expected:
            require(self.input_hashes[rel]["sha256"] == expected, f"Frozen hash mismatch for {rel}")
            self.input_hashes[rel]["authority_sha256_match"] = True
        return path

    @lru_cache(maxsize=None)
    def read(self, rel):
        return pd.read_csv(self.input(rel), float_precision="round_trip")

    def json(self, rel):
        return json.loads(self.input(rel).read_text())

    def parquet(self, rel, columns=None):
        return pd.read_parquet(self.input(rel), columns=columns)

    def check(self, item, count, source):
        self.checks.append(dict(check=item, records_checked=count, status="PASS", source=str(source)))

    def record(self, asset, panel, metric, estimate, unit, source, **meta):
        self.rows.append(dict(asset=asset, panel=panel, metric=metric, estimate=estimate, unit=unit,
                              source_file=str(source), **meta))

    def supp(self, name, frame):
        path = f"{name}.csv"
        frame.to_csv(self.out / "Supplementary" / path, index=False)
        self.supplement.append(dict(file=path, rows=len(frame)))

    def copy_supp(self, name, source, frame=None):
        data = self.read(source) if frame is None else frame
        self.supp(name, data.assign(source_file=str(source)))

    def load_authority(self):
        prod_manifest = PROD / "10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv"
        self.expected.update({str(PROD / r.path): r.sha256 for r in self.read(prod_manifest).itertuples()})
        active = self.json("00_governance/CURRENT_ANALYTICAL_AUTHORITY.json")
        self.expected[str(LOCK)] = active["authority_manifest_sha256"]
        hs = self.json(LOCK)
        registered_root = Path(active["project_root"])
        self.expected.update({
            str(Path(r["path"]).relative_to(registered_root)): r["sha256"]
            for r in hs["current_corrected_assets"]
            if r["status"] == "CURRENT" and Path(r["path"]).is_relative_to(registered_root)
        })
        for stage in ("OPT01", "OPT02", "OPT03", "OPT04", "OPT05", "OPT06A", "OPT08"):
            stem = Path("PHASEIII") / stage
            data = self.json(stem / f"{stage}_RUN_RECORD.json")
            for field in ("aggregate_sha256", "output_sha256", "aggregate_output_sha256", "csv_sha256"):
                mapping = data.get(field, {})
                if isinstance(mapping, dict):
                    self.expected.update({str(stem / name): sha for name, sha in mapping.items()
                                          if isinstance(sha, str) and len(sha) == 64})
            for field in ("restricted_assets", "assets", "restricted_asset_sha256"):
                self.expected.update({str(stem / "restricted" / name): sha for name, sha in data.get(field, {}).items()
                                      if isinstance(sha, str) and len(sha) == 64})
            if stage == "OPT02":
                self.expected.update({str(Path("PHASEIII/OPT01") / name): sha
                                      for name, sha in data["opt01_reference_sha256"].items()})
            if stage == "OPT04":
                self.expected[str(OPT04_SEL)] = data["analysis_archive_sha256"]
                self.expected[str(STAB / "restricted/draw_log.json")] = data["verified_STAB01_draw_log_sha256"]
            if stage == "OPT06A":
                self.expected["PHASEIII/OPT06A/restricted/consensus_lists_and_construction_inputs.npz"] = data["restricted_archive_sha256"]
        self.check("Accepted prior independent reconciliation", len(self.read("AUDIT01/AUDIT01_CORE_NUMBER_RECONCILIATION.csv")),
                   "AUDIT01/AUDIT01_CORE_NUMBER_RECONCILIATION.csv")
        require(self.read("AUDIT01/AUDIT01_CORE_NUMBER_RECONCILIATION.csv").status.eq("MATCH").all(),
                "Existing audit includes an unresolved discrepancy")
        self.input("AUDIT01/AUDIT01_SCIENTIFIC_REPORT.md")
        self.input("SYN01/SYN01_EVIDENCE_MATRIX.md")
        self.input("SYN01/SYN01_SCOPE_AND_GAP_REVIEW.md")
        self.input("MANU01/MANU01_MAIN_MANUSCRIPT.md")
        self.input(DESIGN_LOCK)

    def save(self):
        all_rows = pd.DataFrame(self.rows)
        extra = [c for c in all_rows.columns if c not in SOURCE_COLUMNS]
        for asset, data in all_rows.groupby("asset", sort=False):
            data = data.reindex(columns=[*SOURCE_COLUMNS, *extra]).dropna(axis=1, how="all")
            data.to_csv(self.out / "Source_Data" / f"{asset}_SOURCE_DATA.csv", index=False)
        pd.DataFrame(self.supplement).to_csv(self.out / "Supplementary/SUPPLEMENT_DATA_INDEX.csv", index=False)
        pd.DataFrame(self.checks).to_csv(self.out / "FIGTAB01_NUMERICAL_QC.csv", index=False)
        pd.DataFrame(self.input_hashes.values()).sort_values("project_relative_path").to_csv(
            self.out / "FIGTAB01_INPUT_SHA256.csv", index=False)
        (self.out / "FIGTAB01_ENVIRONMENT.json").write_text(json.dumps({
            "python": platform.python_version(),
            "packages": {x.__name__: x.__version__ for x in (np, pd, scipy, pyarrow, sklearn)},
            "model_fits": 0, "new_training_perturbations": 0, "new_bootstrap_replicates": 0,
        }, indent=2) + "\n")


def cohort_data(build):
    cohorts = {}
    baseline_columns = ["id", "M0", "R0", "M1", "R1", "aim3_base", "aim3_common", "linked", "proxy1",
                        "validM1", "validR1", "age", "sbp", "dbp", "female", "education", "access"]
    for cohort in COHORTS:
        baseline = build.parquet(BASE_FILES[cohort], baseline_columns)
        pred = build.parquet(PROB_FILES[cohort])
        eligible, paired = baseline.loc[baseline.aim3_base], baseline.loc[baseline.aim3_common]
        require(set(ids(paired)) == set(ids(pred)), f"{cohort} paired cohort membership")
        require(eligible.M0.eq(0).all() and eligible.R0.eq(0).all() and paired.linked.all()
                and (~paired.proxy1.eq("PROXY")).all()
                and paired.validM1.all() and paired.validR1.all(), f"{cohort} inclusion rules")
        y = pred[["M1", "R1"]].to_numpy(dtype=int)
        require(np.isin(pred[["M1", "R1"]], [0, 1]).all().all(), f"{cohort} invalid retained outcomes")
        require(np.array_equal(paired.set_index("id").loc[pred.id, ["M1", "R1"]], y),
                f"{cohort} outcome alignment")
        flow = one(build.read(FLOW_FILES[cohort]), dataset=cohort.split()[0])
        match([len(eligible), len(paired), *y.sum(axis=0)],
              [flow.baseline_N, flow.common_pair_N, flow.Y_M_events, flow.Y_R_events], f"{cohort} census")
        match(paired.education.isin(["LOW", "HIGH"]).sum(), flow.education_mappable_N, f"{cohort} education support")
        bs_wave, fu_wave, years, wave, context = CONTEXT[cohort]
        k = (len(paired) + 9) // 10
        meta = dict(cohort=cohort, n=len(paired), capacity=k, evaluation_context=context,
                    horizon_years=years, baseline_wave=bs_wave, followup_wave=fu_wave, wave_window=wave)
        cohorts[cohort] = dict(pred=pred, baseline=baseline, paired=paired, y=y, meta=meta)
        for metric, value, unit, denom, source in [
            ("baseline_eligible", len(eligible), "people", None, FLOW_FILES[cohort]),
            ("paired_prediction", len(paired), "people", len(eligible), FLOW_FILES[cohort]),
            ("outside_paired_set", len(eligible) - len(paired), "people", len(eligible), FLOW_FILES[cohort]),
            ("M_events", int(y[:, 0].sum()), "events", len(paired), FLOW_FILES[cohort]),
            ("R_events", int(y[:, 1].sum()), "events", len(paired), FLOW_FILES[cohort]),
            ("capacity", k, "people per list", len(paired), PROB_FILES[cohort]),
            ("horizon", years, "nominal years", None, SAP / "SAP01_AIM3_COMMON_OBSERVATION_SUPPORT.csv"),
        ]:
            build.record("FIG01", "A", metric, value, unit, source, denominator=denom, **meta)
            build.record("TABLE01", "Cohorts", metric, value, unit, source, denominator=denom,
                         numerator=value if unit in ("people", "events") else None, **meta)
    build.input(SAP / "SAP01_AIM3_COMMON_OBSERVATION_SUPPORT.csv")
    for key, label in [
        ("shared_design", "Identical participants, baseline predictor set, training-partition preprocessing, "
                          "grouped CHARLS validation folds and ridge logistic specification"),
        ("target_M", "Measurement-defined blood pressure elevation"),
        ("target_R", "Reported professional recognition of hypertension"),
        ("external_design", "Frozen full-development CHARLS BASE models applied to ELSA and HRS"),
    ]:
        build.record("FIG01", "B", key, None, "design element", DESIGN_LOCK, label_text=label)
    perturbation = Path("PHASEII/STAB01/STAB01_SCIENTIFIC_PROTOCOL.md")
    mitigation = Path("PHASEIII/OPT04/OPT04_EXECUTION_SPEC.md")
    for key, label, source in [
        ("target_variation", "Different prediction targets under the original paired design", DESIGN_LOCK),
        ("training_variation", "Different training-community samples with the evaluation design fixed", perturbation),
        ("ranking_selection", "Predicted risks and rankings, then fixed-capacity Top-K selection", DESIGN_LOCK),
        ("consequences", "List membership and observed event capture", opt("OPT08", "MECHANISM_SYNTHESIS")),
        ("mitigation", "Strategy comparisons on membership and event capture", mitigation),
    ]:
        build.input(source)
        build.record("FIG01", "C", key, None, "design element", source, label_text=label)
    build.check("Baseline flags, one-to-one identity, observed outcomes, and official flow", 3, str(AIM))
    attrition(build, cohorts)
    return cohorts


def attrition(build, cohorts):
    source = SAP / "SAP01_ATTRITION_ACCOUNTING.csv"
    raw = build.read(source).query('aim == "AIM3" and endpoint == "PAIRED"')
    output = []
    for name, data in cohorts.items():
        base = data["baseline"]
        scoped = raw[raw.dataset.eq(name.split()[0])].copy()
        scoped["current_N"] = scoped.N
        scoped["correction_source"] = ""
        if name == "HRS CORR01":
            old = build.parquet(PROD / "08_analytic_inputs/BASELINE_LABEL_PREDICTORS_HRS.parquet",
                                ["id", "aim3_base", "aim3_common", "linked", "proxy1", "validM1", "validR1"])
            require(np.array_equal(ids(base), ids(old)) and base.aim3_base.equals(old.aim3_base),
                    "Correction changed baseline universe")
            entered = base.aim3_common & ~old.aim3_common
            require((~base.aim3_common & old.aim3_common).sum() == 0
                    and (old.loc[entered, "linked"] & old.loc[entered, "proxy1"].eq("SELF")
                         & old.loc[entered, "validM1"] & ~old.loc[entered, "validR1"]).all(),
                    "CORR01 change is outside linked unresolved pairs")
            for category, sign in [("VALID_OBSERVED", 1), ("LINKED_ENDPOINT_UNRESOLVED", -1)]:
                use = scoped.category.eq(category)
                scoped.loc[use, "current_N"] = scoped.loc[use, "N"] + sign * entered.sum()
                scoped.loc[use, "correction_source"] = str(BASE_FILES[name])
        risk = base.loc[base.aim3_base]
        actual_linked_unresolved = int((risk.linked & ~risk.proxy1.eq("PROXY") & ~risk.aim3_common).sum())
        match(one(scoped, category="LINKED_ENDPOINT_UNRESOLVED").current_N, actual_linked_unresolved,
              f"{name} linked unresolved status")
        match(scoped.current_N.sum(), len(risk), f"{name} exclusive baseline status")
        match(one(scoped, category="VALID_OBSERVED").current_N, len(data["paired"]), f"{name} paired status")
        output.append(scoped.assign(cohort=name, source_file=str(source)))
    build.supp("S10_ATTRITION", pd.concat(output, ignore_index=True))
    build.check("Exclusive follow-up accounting, including four CORR01 entrants", 18, source)


def table1(build, cohorts):
    labels = {
        "age": "Age, years",
        "sbp": "Systolic blood pressure, mm Hg",
        "dbp": "Diastolic blood pressure, mm Hg",
    }
    summary_rows = {name: {} for name in cohorts}
    for name, data in cohorts.items():
        y, paired, meta = data["y"], data["paired"], data["meta"]
        counts = one(build.read(FLOW_FILES[name]), dataset=name.split()[0])
        scope = summary_rows[name]
        scope.update({"Baseline eligible, n": int(counts.baseline_N),
                      "Paired prediction population, n": len(paired),
                      "Window (nominal years)": f'{meta["wave_window"]} (~{meta["horizon_years"]} years)',
                      "Selected per list, K": meta["capacity"]})
        for col, label in labels.items():
            vals = paired[col].dropna().to_numpy()
            mean, sd = float(vals.mean()), float(vals.std(ddof=1))
            for metric, value in [("mean", mean), ("sample_SD", sd), ("observed_n", len(vals))]:
                build.record("TABLE01", "Baseline", f"{col}_{metric}", value,
                             {"age": "years", "sbp": "mm Hg", "dbp": "mm Hg"}[col] if metric != "observed_n" else "people",
                             BASE_FILES[name], denominator=len(vals), source_locator=f"aim3_common, {col}",
                             calculation="Available values only, SD with n−1", **meta)
            require(col == "age" or len(vals) == len(paired), "Missing BP among baseline-eligible paired participants")
            scope[f"{label}, mean (SD)"] = f"{mean:.1f} ({sd:.1f})"
            scope[f"{label} missing"] = len(paired) - len(vals)
            build.record("TABLE01", "Baseline", f"{col}_missing", len(paired) - len(vals), "people",
                         BASE_FILES[name], denominator=len(paired), **meta)
        def category(label, count, locator, panel="Baseline"):
            rate = 100 * count / len(paired)
            scope[label] = f"{count:,} ({'<0.1' if 0 < rate < .05 else f'{rate:.1f}'})"
            build.record("TABLE01", panel, label, int(count), "people", BASE_FILES[name],
                         numerator=int(count), denominator=len(paired), source_locator=locator,
                         percentage=rate, **meta)

        for label, mask in [("Female", paired.female.eq(1)), ("Male", paired.female.eq(0)),
                            ("Sex missing", paired.female.isna())]:
            category(label, mask.sum(), "aim3_common, female")
        education = paired.education.fillna("UNOBSERVED")
        require(education.isin(["LOW", "HIGH", "FOREIGN_OTHER", "UNOBSERVED"]).all(), "Unknown education code")
        for label, value in [("Lower education", "LOW"), ("Higher education", "HIGH"),
                             ("Foreign/other qualification", "FOREIGN_OTHER"), ("Education unobserved", "UNOBSERVED")]:
            category(label, education.eq(value).sum(), f"aim3_common, education == {value}")
        category("Education not mappable, total", (~education.isin(["LOW", "HIGH"])).sum(),
                 "aim3_common, education outside LOW/HIGH")
        access = paired.access.fillna("UNOBSERVED")
        if name == "ELSA":
            measures = {"EASY": "GP access easy", "DIFFICULT": "GP access difficult",
                        "PREFERENCE_NOT_TO_GO": "Prefers not to visit GP", "UNOBSERVED": "GP access unobserved"}
        else:
            period = {"CHARLS": "past month", "HRS CORR01": "since last interview"}[name]
            contact = {"CHARLS": "Hospital/outpatient contact", "HRS CORR01": "Doctor contact"}[name]
            measures = {"CONTACT": f"{contact}, {period}", "NO_CONTACT": f"No contact, {period}",
                        "UNOBSERVED": f"Contact unobserved, {period}"}
        require(access.isin(measures).all(), "Unknown access code")
        for value, label in measures.items():
            category(label, access.eq(value).sum(), f"aim3_common, access == {value}")
        for col, t in enumerate(TARGETS):
            category(f"{t} events", y[:, col].sum(), f"aim3_common, {t}1 == 1", panel="Observed outcomes")
        counts = states(y)
        for state, index in STATE_CODES.items():
            category(f"Joint state {state}", counts[index], f"aim3_common, binary (M1,R1) == {state}",
                     panel="Observed outcomes")
    # Ordered domain sections keep the source-specific items visibly distinct.
    first = summary_rows["CHARLS"]
    health = [label for name in cohorts for label in summary_rows[name] if "contact" in label.lower() or "GP" in label]
    parts = [
        ("Population", list(first)[:4]),
        ("Baseline characteristics", list(first)[4:list(first).index(health[0])]),
        ("Source-specific healthcare measures", health),
        ("Observed outcomes", ["M events", "R events", *(f"Joint state {x}" for x in STATE_CODES)]),
    ]
    groups = {title: [[label, *(summary_rows[name].get(label, "—") for name in cohorts)] for label in keys]
              for title, keys in parts}
    return groups


def phase1_performance(build, cohorts):
    internal_path = AIM / "PROD01_AIM3_INTERNAL_PERFORMANCE.csv"
    external_path = AIM / "PROD01_AIM3_EXTERNAL_TRANSPORT.csv"
    corrected_path = CORR / "CORR01_HRS_PERFORMANCE.csv"
    perf = pd.concat([
        build.read(internal_path).assign(source_file=str(internal_path)),
        build.read(external_path).query('dataset == "ELSA"').assign(source_file=str(external_path)),
        build.read(corrected_path).assign(source_file=str(corrected_path)),
    ], ignore_index=True)
    perf["point_outside_reported_CI"] = (perf.value.lt(perf.CI95_low) | perf.value.gt(perf.CI95_high))
    slopes = perf.query('dataset == "CHARLS" and metric == "calibration_slope"').copy()
    bf = AIM / "PROD01_BOOTSTRAP_PERFORMANCE.parquet"
    boot = build.parquet(bf, ["dataset", "block", "target", "metric", "bootstrap", "value"])
    flags = []
    for r in slopes.itertuples():
        vals = boot.loc[boot.dataset.eq("CHARLS") & boot.block.eq(r.block) & boot.target.eq(r.target) &
                        boot.metric.eq("calibration_slope")]
        require(len(vals) == vals.bootstrap.nunique() == 200, "Missing calibration bootstrap scalar")
        match(np.quantile(vals.value, [.025, .975]), [r.CI95_low, r.CI95_high], f"Slope {r.block}/{r.target}")
        flags.append(dict(predictor_set=r.block, target=r.target, n=r.N, events=r.events,
                          slope=r.value, CI95_low=r.CI95_low, CI95_high=r.CI95_high,
                          below_point=int(vals.value.lt(r.value).sum()), bootstrap_n=len(vals),
                          above_upper=bool(r.value > r.CI95_high), source_file=r.source_file,
                          uncertainty_source=str(bf)))
    build.supp("S02_CHARLS_CALIBRATION_SLOPE_CHECK", pd.DataFrame(flags))
    build.supp("S02_PHASE_I_PERFORMANCE", perf)
    metrics = (("AUROC", roc_auc_score, 3), ("AUPRC", average_precision_score, 3),
               ("Brier", brier_score_loss, 4), ("log_loss", log_loss, 4))
    rows = []
    for cohort, block in [("CHARLS", "FULL"), *((name, "BASE") for name in COHORTS)]:
        data = cohorts[cohort]
        context = INTERNAL if cohort == "CHARLS" else EXTERNAL
        for i, target in enumerate(TARGETS):
            truth = data["y"][:, i]
            prob = data["pred"][f"{block}_{target}"]
            row = [cohort, block, target, int(truth.sum())]
            for metric, function, decimals in metrics:
                q = one(perf, dataset=cohort.split()[0], domain=context, block=block, target=target, metric=metric)
                match(function(truth, prob), q.value, f"{cohort}/{block}/{target}/{metric}")
                match([len(truth), truth.sum()], [q.N, q.events], "Performance denominator")
                build.record("TABLE02", "A", metric, q.value, "score", q.source_file,
                             target=target, model="B0", predictor_set=block, denominator=len(truth),
                             event_denominator=int(truth.sum()), source_locator=f"{context}/{block}/{target}/{metric}",
                             rederived_from=str(PROB_FILES[cohort]), **ci_args(q, q.source_file), **data["meta"])
                row.append(f"{q.value:.{decimals}f} [{q.CI95_low:.{decimals}f}, {q.CI95_high:.{decimals}f}]")
            rows.append(row)
    build.check("Frozen predictions reproduce main AUROC, AP, Brier and log loss", 32, AIM)
    build.check("Archived scalars reproduce all original internal calibration slope limits", len(flags), bf)
    return rows


def rankings_and_fusion(build, cohorts):
    full_key = ("CHARLS", "FULL")
    rank_boot = AIM / "PROD01_BOOTSTRAP_RANKS.parquet"
    rb = build.parquet(rank_boot)
    benchmark = build.read("SYN01/SYN01_CORE_NUMBERS.csv")
    fusion_ci = opt("OPT02", "PAIRED_CAPTURE_DIFFERENCES")
    fusion_draws = Path("PHASEIII/OPT02/OPT02_BOOTSTRAP_PAIRED_DRAWS.csv.gz")
    attr = []
    capture_rows, state_rows, capacity_rows, main_rows = [], [], [], []
    original_composition = {}
    for cohort, block in [full_key, *((name, "BASE") for name in COHORTS)]:
        data = cohorts[cohort]
        pred, y, meta = data["pred"], data["y"], data["meta"]
        source = PROB_FILES[cohort]
        predictor_ids = ids(pred)
        p = pred[[f"{block}_M", f"{block}_R"]].to_numpy()
        require(np.isfinite(p).all() and ((p > 0) & (p < 1)).all(), "Invalid frozen probabilities")
        ranks = rankdata(p, method="average", axis=0)
        rho = float(np.corrcoef(ranks.T)[0, 1])
        is_full = (cohort, block) == full_key
        common = dict(predictor_set=block, model="B0", **meta)
        syn = benchmark.query('results_section == "R1"')
        ref = one(syn, cohort=cohort, predictor_set=block, metric="Spearman rho")
        match(rho, ref.estimate, f"{cohort}/{block} Spearman")
        rank_unc = {}
        if is_full:
            q = one(build.read(RANKS), dataset="CHARLS", block="FULL", metric="Spearman", fraction="ALL")
            match(rho, q.value, "Frozen Spearman")
            rank_unc = ci_args(q, RANKS)
            check_rank_interval(rb, "Spearman", "ALL", q)
            build.record("FIG02", "A", "spearman_rho", rho, "correlation", source,
                         denominator=len(y), calculation="Pearson correlation of average ranks", **rank_unc, **common)
        build.record("TABLE02", "B", "spearman_rho", rho, "correlation", source, denominator=len(y),
                     calculation="Pearson correlation of average ranks", **rank_unc, **common)
        top_results = []
        for pct in (10, 20):
            k = (pct * len(y) + 99) // 100
            a, b = [top(scores, predictor_ids, k) for scores in p.T]
            masks = np.zeros((2, len(y)), dtype=bool)
            masks[0, a] = masks[1, b] = True
            shared = masks.all(axis=0)
            m_only, r_only = masks[0] & ~masks[1], masks[1] & ~masks[0]
            neither = ~masks.any(axis=0)
            counts = (int(shared.sum()), int(m_only.sum()), int(r_only.sum()))
            inter, mo, ro = counts
            require(mo == ro == k - inter and inter + mo + ro + neither.sum() == len(y), "List subset algebra")
            overlap = inter / k
            jaccard = inter / (2 * k - inter)
            scoped = dict(common, capacity=k, capacity_pct=pct)
            intervals = {}
            if is_full:
                for metric, val in [("top_N", k), ("overlap_N", inter), ("overlap_fraction", overlap),
                                    ("M_high_only_N", mo), ("R_high_only_N", ro)]:
                    q = one(build.read(RANKS), dataset="CHARLS", block="FULL", metric=metric, fraction=str(pct / 100))
                    match(val, q.value, f"Frozen ranking {metric}/{pct}")
                    check_rank_interval(rb, metric, pct / 100, q)
                    intervals[metric] = ci_args(q, RANKS)
            if pct == 10:
                ref = one(syn, cohort=cohort, predictor_set=block, metric="Top-10% overlap fraction")
                match(overlap, ref.estimate, f"{cohort}/{block} overlap")
                for label, count, d in [("shared", inter, k), ("M_only", mo, k), ("R_only", ro, k),
                                        ("neither", int(neither.sum()), len(y))]:
                    build.record("FIG02", "B", label, count, "people", source, numerator=count,
                                 denominator=d, source_locator=f"Frozen top-{k}, {label}", **scoped)
                build.record("FIG02", "B", "overlap", overlap, "fraction", source, numerator=inter,
                             denominator=k, calculation="Intersection/K", **intervals.get("overlap_fraction", {}), **scoped)
            for metric, value, d, orig in [("selection_capacity", k, len(y), "top_N"),
                                            ("shared", inter, k, "overlap_N"),
                                            ("overlap", overlap, k, "overlap_fraction"),
                                            ("jaccard", jaccard, 2 * k - inter, "")]:
                build.record("TABLE02", "B", metric, value,
                             "fraction" if metric in ("overlap", "jaccard") else "people", source,
                             denominator=d, numerator=inter if metric != "selection_capacity" else k,
                             **intervals.get(orig, {}), **scoped)
            capacity_rows.append(dict(cohort=cohort, predictor_set=block, n=len(y), capacity_pct=pct, k=k,
                                      shared=inter, M_only=mo, R_only=ro, neither=int(neither.sum()),
                                      overlap=overlap, Jaccard=jaccard, overlap_CI95_low=intervals.get("overlap_fraction", {}).get("lower"),
                                      overlap_CI95_high=intervals.get("overlap_fraction", {}).get("upper"),
                                      uncertainty_type=intervals.get("overlap_fraction", {}).get("uncertainty_type"),
                                      source_file=str(source), uncertainty_source=str(RANKS) if is_full else ""))
            capture = y[a].sum(axis=0), y[b].sum(axis=0)
            for list_target, count, mask in zip(TARGETS, capture, masks, strict=True):
                for target, n_event, total in zip(TARGETS, count, y.sum(axis=0), strict=True):
                    capture_rows.append(dict(cohort=cohort, predictor_set=block, list_target=list_target,
                                             evaluation_target=target, k=k, capacity_pct=pct, n=len(y),
                                             captured=int(n_event), event_denominator=int(total),
                                             recall=n_event / total, precision=n_event / k, source_file=str(source)))
                    build.record("TABLE02", "B", "observed_capture", int(n_event), "events", source,
                                 target=target, list_target=list_target, numerator=int(n_event), denominator=int(total),
                                 recall=n_event / total, **scoped)
                s = states(y[mask])
                state_rows.append(composition_row(cohort, block, pct, k, f"{list_target}_list", s, source))
            for group, mask in [("shared", shared), ("M_only", m_only), ("R_only", r_only), ("neither", neither)]:
                s = states(y[mask])
                state_rows.append(composition_row(cohort, block, pct, k, group, s, source))
                if is_full and pct == 10:
                    original_composition[group] = s
            top_results.append([k, inter, overlap, jaccard, capture, intervals])
            if is_full and pct == 10:
                points = pd.DataFrame(dict(M_percentile=100 * ranks[:, 0] / len(y),
                                           R_percentile=100 * ranks[:, 1] / len(y),
                                           M_selected=masks[0], R_selected=masks[1],
                                           membership=np.select([shared, m_only, r_only], ["Shared", "M only", "R only"], "Neither")))
                # Positions suffice to reproduce the glyphs. Never export respondent identifiers, raw scores or outcomes.
                restricted = build.out / "Source_Data/Restricted/FIG02_PANEL_A_RANKS_LOCAL.csv"
                points.sort_values(["M_percentile", "R_percentile", "membership"]).to_csv(restricted, index=False)
                restricted.chmod(0o600)
                for j, target in enumerate(TARGETS):
                    threshold = float((100 * ranks[:, j] / len(y))[masks[j]].min())
                    build.record("FIG02", "A", "selection_boundary", threshold, "rank percentile",
                                 source, target=target, numerator=k, denominator=len(y),
                                 calculation="Smallest midrank percentile among the frozen selected rows", **scoped)
                    cut = p[a[-1] if j == 0 else b[-1], j]
                    boundary_ties = int((p[:, j] == cut).sum())
                    require(boundary_ties == 1, "The selection boundary includes tied probabilities and requires an annotated cutoff")
                build.check("Full rank scatter marks, frozen membership and untied score cutoffs", len(points), source)
            if pct == 10:
                verify_fusion(build, cohort, block, y, ranks, predictor_ids, a, b, k,
                              source, common, fusion_ci, fusion_draws, attr)
        t10, t20 = top_results
        rank_display = f"{rho:.3f}"
        overlap_display = f"{100 * t10[2]:.1f}%"
        if is_full:
            rank_display += f" [{rank_unc['lower']:.3f}, {rank_unc['upper']:.3f}]"
            u = t10[5]["overlap_fraction"]
            overlap_display += f" [{100 * u['lower']:.1f}, {100 * u['upper']:.1f}]"
        main_rows.append([cohort, block, t10[0], rank_display, t10[1], overlap_display, t10[3],
                          *[int(v) for pair in t10[4] for v in pair], f"{t20[1]}/{t20[0]} ({100*t20[2]:.1f}%)"])
    build.supp("S03_CROSS_CAPTURE", pd.DataFrame(capture_rows))
    build.supp("S03_JOINT_STATE_MEMBERSHIP", pd.DataFrame(state_rows))
    build.supp("S04_CAPACITY_SENSITIVITY", pd.DataFrame(capacity_rows))
    build.supp("S07_OPT01_CONTRASTS", pd.DataFrame(attr))
    build.check("Frozen rank and capacity reconciliation plus existing FULL interval quantiles", 15, RANKS)
    build.check("Original and rank-fusion lists reproduce recorded cross-capture; matched reference deltas checked", 32, fusion_ci)
    build.check("Six same-target BASE fusion interval limits reproduce the archived paired bootstrap draws", 6, fusion_draws)
    return main_rows, original_composition


def check_rank_interval(boot, metric, fraction, row):
    q = boot.loc[boot.dataset.eq("CHARLS") & boot.block.eq("FULL") & boot.metric.eq(metric)
                 & boot.fraction.astype(str).eq(str(fraction))]
    require(len(q) == q.bootstrap.nunique() == 200, f"Missing frozen rank draws {metric}/{fraction}")
    match(np.quantile(q.value, [.025, .975]), [row.CI95_low, row.CI95_high], f"Rank interval {metric}/{fraction}")


def composition_row(cohort, block, pct, k, group, counts, source):
    return dict(cohort=cohort, predictor_set=block, capacity_pct=pct, k=k, membership=group,
                group_n=int(sum(counts)), **{f"state_{state}": int(counts[index]) for state, index in STATE_CODES.items()},
                source_file=str(source))


def verify_fusion(build, cohort, block, y, ranks, participant_ids, a, b, k,
                  source, common, fusion_ci, fusion_draws, full_contrasts):
    full = (cohort, block) == ("CHARLS", "FULL")
    stage = "OPT01" if full else "OPT02"
    stage_path = opt(stage, "STRATEGY_COMPARISON")
    rows = build.read(stage_path)
    code = cohort.split()[0]
    if not full:
        rows = rows.loc[rows.cohort.eq(code) & rows.predictor_set.eq(block) & rows.evaluation_subset.eq("common_pair")]
    f = top(ranks.mean(axis=1), participant_ids, k)
    counts = {strategy: y[ix].sum(axis=0) for strategy, ix in zip("ABC", (a, b, f), strict=True)}
    for strategy, values in counts.items():
        ref = one(rows, strategy=strategy)
        match([k, *values], [ref.selected_n, ref.M_captured_n, ref.R_captured_n], f"{code}/{block}/{strategy} capture")
    events = y.sum(axis=0)
    for i, (target, comparator) in enumerate(zip(TARGETS, "AB", strict=True)):
        delta = int(counts["C"][i] - counts[comparator][i])
        rate = 100 * delta / events[i]
        uncertainty = {}
        if not full:
            q = one(build.read(fusion_ci), cohort=code, predictor_set=block, evaluation_subset="common_pair",
                    fusion_strategy="C", reference_strategy=comparator, target=target)
            match([counts["C"][i], counts[comparator][i], delta, rate, events[i], k],
                  [q.fusion_captured_n, q.reference_captured_n, q.capture_count_difference,
                   q.capture_rate_difference_pp, q.target_event_denominator, q.selection_capacity], f"{code}/{target} paired interval scope")
            require(q.ci_status == "percentile_95" and q.bootstrap_valid == 2000, "Conditional interval unavailable")
            design = one(build.read(opt("OPT02", "BOOTSTRAP_SUMMARY")), cohort=code,
                         predictor_set=block, evaluation_subset="common_pair")
            draws = build.read(fusion_draws).query('cohort == @code and predictor_set == @block and evaluation_subset == "common_pair"')
            valid = draws.loc[draws.valid.eq(True)]
            require(len(valid) == valid.replicate.nunique() == q.bootstrap_valid, "Missing paired fusion replicates")
            match(np.quantile(valid[f"C_vs_{comparator}_{target}_pp"], [.025, .975]),
                  [q.conditional_ci95_low_pp, q.conditional_ci95_high_pp], f"{code}/{target} conditional interval limits")
            uncertainty = dict(uncertainty_type=FIXED_CI, lower=q.conditional_ci95_low_pp,
                               upper=q.conditional_ci95_high_pp, uncertainty_n=q.bootstrap_valid,
                               uncertainty_source=str(fusion_ci), uncertainty_draws=str(fusion_draws),
                               resampling_unit=design.resampling_unit)
        meta = dict(common, model="Equal-weight rank fusion", target=target,
                    reference_strategy=comparator, fusion_capture=int(counts["C"][i]),
                    reference_capture=int(counts[comparator][i]), denominator=int(events[i]),
                    numerator=delta, source_locator=f"Strategy C versus {comparator}; evaluation outcome {target}",
                    rederived_from=str(source))
        build.record("FIG04", "A", "recall_change", rate, "percentage points", stage_path,
                     calculation="100 × observed count difference / all events of evaluation target", **uncertainty, **meta)
        build.record("FIG04", "A", "capture_change", delta, "events", stage_path,
                     calculation="Fusion capture minus capture by the corresponding target-specific list", **meta)
    if full:
        for strategy in "CDE":
            q = one(rows, strategy=strategy)
            for comparator in "AB":
                for i, target in enumerate(TARGETS):
                    count = int(q[f"{target}_captured_n"])
                    delta = count - int(counts[comparator][i])
                    full_contrasts.append(dict(cohort=cohort, predictor_set=block, k=k, fusion=strategy,
                                               reference=comparator, target=target, fusion_capture=count,
                                               reference_capture=int(counts[comparator][i]), events=int(events[i]),
                                               count_change=delta, recall_change_pp=100 * delta / events[i],
                                               uncertainty_type="Point estimate", source_file=str(stage_path)))


def historical_stability(build, n, k):
    data = build.read(STAB_RESULTS)
    cases = [("independent_refit_overlap", "M", "M–M independent refits"),
             ("independent_refit_overlap", "R", "R–R independent refits"),
             ("matched_cross_target_overlap", "M_vs_R", "M–R matched perturbations")]
    for family, key, label in cases:
        q = one(data, family=family, target_or_contrast=key, unit="fraction_of_531")
        match(q.mcse_mean, q.sd / math.sqrt(q.n), f"STAB01 reported MCSE for {key}")
        build.record("FIG02", "C", "overlap", 100 * q["mean"], "percent", STAB_RESULTS,
                     target=key, cohort="CHARLS", predictor_set="FULL", model="B0", capacity=k, n=n,
                     evaluation_context=label, denominator=k, uncertainty_n=int(q.n),
                     uncertainty_type=EMPIRICAL, lower=q.p05 * 100, upper=q.p95 * 100,
                     mcse=100 * q.mcse_mean, source_locator=f"{family}/{key}", calculation="100 × historical fraction")
    build.copy_supp("S05_HISTORICAL_STABILITY", STAB_RESULTS)
    build.check("STAB01 historical summary and MCSE formula", len(cases), STAB_RESULTS)


def target_switch(build, data, partition):
    meta = dict(data["meta"], predictor_set="FULL", model="B0", comparison="Target switch",
                evaluation_context="Original CHARLS FULL OOF, M-risk list to R-risk list")
    only_m, only_r, shared = [partition[z] for z in ("M_only", "R_only", "shared")]
    k = meta["capacity"]
    placements = int(sum(only_m))
    require(placements == sum(only_r) == k - sum(shared), "Original switch list replacements")
    build.record("FIG03", "A", "replaced_places", placements, "people", PROB_FILES["CHARLS"],
                 numerator=placements, denominator=k, calculation="K − intersection", **meta)
    for j, t in enumerate(TARGETS):
        i = [2, 1][j]
        lost, gained, shared_events = [int(x[i] + x[3]) for x in (only_m, only_r, shared)]
        numbers = {
            "removed_events": (lost, "Observed target events in M-only list portion"),
            "added_events": (gained, "Observed target events in R-only list portion"),
            "capture_before": (lost + shared_events, "Shared + removed events"),
            "capture_after": (gained + shared_events, "Shared + added events"),
            "net_capture_difference": (gained - lost, "Added − removed"),
            "absolute_capture_difference": (abs(gained - lost), "|Added − removed|"),
            "event_identity_turnover": (gained + lost, "Added + removed"),
        }
        for metric, (value, formula) in numbers.items():
            build.record("FIG03", "B", metric, value, "events", PROB_FILES["CHARLS"], numerator=value,
                         target=t, denominator=int(data["y"][:, j].sum()), calculation=formula,
                         rederived_from="S03_JOINT_STATE_MEMBERSHIP.csv, CHARLS FULL Top-10%", **meta)
        check = [[43, 36, -7, 79], [10, 12, 2, 22]][j]
        match([lost, gained, gained-lost, gained+lost], check, f"Verified original switch {t}")
    build.check("Original M-to-R switch replacements and event gains/losses", 9, PROB_FILES["CHARLS"])


def refits_and_models(build, data):
    ids_refit = build.parquet(OPT04_KEY, ["row", "id", "M1", "R1"]).sort_values("row")
    y = ids_refit[["M1", "R1"]].to_numpy(dtype=int)
    require(np.array_equal(ids(ids_refit), ids(data["pred"])) and np.array_equal(y, data["y"]),
            "Mismatch between original and OPT04 validation cohorts")
    k = data["meta"]["capacity"]
    base_meta = dict(cohort="CHARLS", predictor_set="FULL", n=len(y), capacity=k, evaluation_context=FIXED_REFIT)
    with np.load(build.input(OPT04_SEL), allow_pickle=False) as archive:
        selection = archive["selection"]
        p = archive["mean_OOF_probability"]
        require(tuple(archive["model"]) == MODELS and tuple(archive["target"]) == TARGETS
                and np.array_equal(archive["perturbation"], np.arange(1, 51))
                and archive["complete"].all() and selection.shape == (5, 50, len(y), 2)
                and (selection.sum(axis=2) == k).all(), "Unexpected retained list archive shape or metadata")
    key = ids(ids_refit)
    for mi, model in enumerate(MODELS):
        for j, t in enumerate(TARGETS):
            for draw in range(50):
                ranked = top(p[mi, draw, :, j], key, k)
                require(np.array_equal(np.sort(ranked), np.flatnonzero(selection[mi, draw, :, j])),
                        f"Frozen list membership mismatch for {model}/{t}/draw {draw+1}")
    build.check("Retained lists rebuilt with locked tie rule", 500, OPT04_SEL)
    bridge_draw_logs(build)
    common_risk = reference_losses(build, y, p, selection, key, k)
    pair_asset = build.read(PAIRS)
    performance_path = opt("OPT04", "PERTURBATION_PERFORMANCE")
    performance = build.read(performance_path)
    observed_path = opt("OPT08", "OBSERVED_CAPTURE_VARIABILITY")
    observed = build.read(observed_path)
    stability_path = opt("OPT04", "LIST_STABILITY")
    stability = build.read(stability_path)
    paired_stability_path = opt("OPT04", "PAIRED_STABILITY_DIFFERENCES")
    paired_stability = build.read(paired_stability_path)
    bridge = []
    calc = {}
    for mi, model in enumerate(MODELS):
        for j, target in enumerate(TARGETS):
            events = y[:, j].astype(bool)
            e = int(events.sum())
            s = selection[mi, :, :, j]
            captured = (s & events).sum(axis=1)
            a, b = s[::2], s[1::2]
            inter = (a & b).sum(axis=1)
            lost, added = (a & ~b & events).sum(axis=1), (b & ~a & events).sum(axis=1)
            net = added - lost
            absolute = np.abs(net)
            identity = lost + added
            shared = (a & b & events).sum(axis=1)
            require(np.array_equal(net, captured[1::2] - captured[::2]), "Capture accounting invariant")
            attrs = dict(intersection_n=inter, refit_replacements_n=k - inter, refit_overlap_pct=100 * inter / k,
                         captured_a_n=captured[::2], captured_b_n=captured[1::2], shared_event_n=shared,
                         only_a_events_n=lost, only_b_events_n=added, net_capture_diff_n=-net,
                         absolute_capture_diff_n=absolute, absolute_capture_diff_pp=100 * absolute / e,
                         replaced_event_identities_n=identity, meets_2pp_reference=100 * absolute >= 2 * e)
            frame = pair_asset.loc[pair_asset.model.eq(model) & pair_asset.target.eq(target)
                                   & pair_asset.record_type.eq("refit_pair")].sort_values("pair")
            match(frame[["pair", "draw_a", "draw_b"]], np.column_stack([np.arange(1, 26), np.arange(1, 50, 2),
                                                                      np.arange(2, 51, 2)]), "Frozen pairs")
            for metric, values in attrs.items():
                actual = frame[metric]
                if metric == "meets_2pp_reference":
                    actual = actual.astype(str).str.lower().map({"false": 0, "true": 1})
                match(actual, values, f"{model}/{target} pair {metric}")
            draws = observed.loc[observed.model.eq(model) & observed.target.eq(target)
                                 & observed.record_type.eq("draw")].sort_values("draw")
            match(draws.observed_captured_n, captured, f"{model}/{target} observed counts")
            loss = np.array([log_loss(events, scores) for scores in p[mi, :, :, j]])
            frozen_losses = performance.loc[performance.model.eq(model) & performance.reference_model.isna()
                                            & performance.target.eq(target) & performance.metric.eq("log_loss")
                                            & performance.record_type.eq("perturbation")].sort_values("index")
            match(frozen_losses.value, loss, f"{model}/{target} per-draw log loss")
            calc[model, target] = dict(refit_overlap_pct=attrs["refit_overlap_pct"],
                                       mean_observed_capture=captured, mean_absolute_capture_difference=absolute,
                                       mean_log_loss=loss, identity_turnover=identity,
                                       refit_replacements_n=attrs["refit_replacements_n"], event_denominator=e)
            if model == "B0":
                refs = dict(base_meta, target=target, model=model, comparison=f"{target} refitting", denominator=e,
                            verified_against=str(PAIRS))
                build.record("FIG03", "A", "replaced_places", float((k - inter).mean()), "people", OPT04_SEL,
                             calculation="Mean of (K − intersection) across 25 disjoint pairs",
                             **dict(refs, denominator=k, event_denominator=e))
                for metric, values, formula in [
                    ("absolute_capture_difference", absolute, "Mean of |B − A| across pairs"),
                    ("event_identity_turnover", identity, "Mean of observed events unique to either paired list"),
                ]:
                    build.record("FIG03", "B", metric, float(values.mean()), "events", OPT04_SEL,
                                 calculation=formula, uncertainty_n=25, **refs)
                for metric, v, unit in [
                    ("total_events", e, "events"),
                    ("absolute_capture_difference_mean", float(absolute.mean()), "events"),
                    ("absolute_recall_difference_mean", float((100 * absolute / e).mean()), "percentage points"),
                    ("capture_SD", float(captured.std(ddof=1)), "events"),
                    ("mean_observed_capture", float(captured.mean()), "events"),
                    ("pairs_reaching_2pp", int(attrs["meets_2pp_reference"].sum()), "pairs"),
                ]:
                    build.record("FIG03", "C", metric, v, unit, OPT04_SEL, **refs)
                displayed = dict(intersection_n=inter, replaced_places=k-inter, events_list_a=captured[::2],
                                 events_list_b=captured[1::2], removed_events=lost, added_events=added,
                                 absolute_capture_difference=absolute, net_capture_difference=net,
                                 event_identity_turnover=identity, absolute_recall_difference=100*absolute/e)
                for pi in range(25):
                    for metric, values in displayed.items():
                        build.record("FIG03", "C", metric, float(values[pi]),
                                     {"intersection_n": "people", "replaced_places": "people",
                                      "absolute_recall_difference": "percentage points"}.get(metric, "events"),
                                     OPT04_SEL, refit_pair=pi+1, draw_a=2*pi+1, draw_b=2*pi+2,
                                     source_locator=f"B0 selection, target {target}, perturbations {2*pi+1} and {2*pi+2}",
                                     calculation="B minus A; archived OPT08 detail uses A minus B" if metric == "net_capture_difference" else None,
                                     **refs)
                if target == "R":
                    match([captured[0], captured[1], lost[0], added[0], identity[0]], [51, 51, 12, 12, 24],
                          "Documented equal-capture R example")
                bridge.append(dict(comparison=f"{target}–{target} independent", source_file=str(OPT04_SEL),
                                   capacity=k, evaluation_n=len(y), **summary(attrs["refit_overlap_pct"])))
            if model in MAIN_MODELS:
                q = one(stability, model=model, target=target, record_type="summary", metric="independent_overlap")
                derived = summary(attrs["refit_overlap_pct"])
                match([derived[v] for v in ["estimate", "lower", "upper", "mcse"]],
                      [q["mean"], q.p05, q.p95, q.mcse_mean], "OPT04 overlap distribution")
                est = derived.pop("estimate")
                build.record("FIG04", "B", "mean_overlap", est, "percent", stability_path, denominator=k,
                             target=target, model=model, rederived_from=str(OPT04_SEL), **derived, **base_meta)
    match_overlap = 100 * (selection[0, :, :, 0] & selection[0, :, :, 1]).sum(axis=1) / k
    bridge.append(dict(comparison="M–R matched", capacity=k, evaluation_n=len(y),
                       source_file=str(OPT04_SEL), **summary(match_overlap)))
    build.supp("S05_RETAINED_B0_BRIDGE", pd.DataFrame(bridge))
    build.check("Frozen OPT08 pair statistics, observed per-draw counts and OPT04 log loss", 250, PAIRS)
    tradeoffs(build, calc, common_risk, performance, observed, pair_asset, paired_stability, paired_stability_path,
              base_meta)


def bridge_draw_logs(build):
    hist = build.json(STAB / "restricted/draw_log.json")
    lookup = {(r["replicate"], r["repeat"] + 1, r["fold"] + 1): r for r in hist}
    source = Path("PHASEIII/OPT04/restricted/outer_training_draws.jsonl")
    later = [json.loads(line) for line in build.input(source).read_text().splitlines()]
    seen = set()
    for r in later:
        key = r["perturbation"], r["repeat"], r["fold"]
        ordered = "\n".join(r["ordered_community_draw"]).encode()
        require(key not in seen and hashlib.sha256(ordered).hexdigest() == r["draw_hash"] == lookup[key]["draw_hash"]
                and r["sampled_rows"] == lookup[key]["sample_rows"], "Bridge draw mismatch")
        seen.add(key)
    require(len(hist) == len(lookup) == 2000 and len(seen) == 500, "Bridge draw record count")
    build.check("OPT04 training draws match retained STAB01 keys, ordered multiset hashes and sizes", len(seen), source)


def reference_losses(build, y, p, selection, key, k):
    losses_path = opt("OPT08", "EXPECTED_CAPTURE_LOSS")
    loss_tab = build.read(losses_path)
    common_losses = {}
    for ref_model, system in [("B0", "B0_common"), ("B1", "B1_common_sensitivity")]:
        for direction, (basis, apply) in [("forward", (slice(0, 25), slice(25, 50))),
                                           ("reverse", (slice(25, 50), slice(0, 25)))]:
            for j, target in enumerate(TARGETS):
                risk = p[MODELS.index(ref_model), basis, :, j].mean(axis=0)
                reference = top(risk, key, k)
                optimal = risk[reference].sum()
                for mi, model in enumerate(MODELS):
                    s = selection[mi, apply, :, j]
                    loss = optimal - np.array([risk[mask].sum() for mask in s])
                    expect = loss_tab.loc[loss_tab.model.eq(model) & loss_tab.target.eq(target)
                                          & loss_tab.direction.eq(direction) & loss_tab.reference_system.eq(system)
                                          & loss_tab.record_type.eq("draw")].sort_values("draw")
                    require(len(expect) == len(loss) == 25 and (loss >= -1e-10).all(), "Wrong common risk evidence scope")
                    match(expect.expected_loss_n, loss, "OPT08 common reference expected losses")
                    match(expect.observed_selected_capture_n, s @ y[:, j], "OPT08 separate observed capture")
                    common_losses[model, target, system, direction] = loss
    build.check("Both split directions and common-risk references matched to the original expected-loss draws", 1000, losses_path)
    return common_losses


def tradeoffs(build, calc, common, performance, observed, pairs, paired_stability, stability_path, meta):
    contrasts_path = opt("OPT08", "COMMON_REFERENCE_COMPARISONS")
    contrast_table = build.read(contrasts_path)
    declared = [
        ("refit_overlap_pct", "percent", opt("OPT04", "LIST_STABILITY")),
        ("mean_observed_capture", "events", opt("OPT08", "OBSERVED_CAPTURE_VARIABILITY")),
        ("mean_absolute_capture_difference", "events", PAIRS),
        ("mean_log_loss", "log loss", opt("OPT04", "PERTURBATION_PERFORMANCE")),
        ("capture_SD", "events", opt("OPT08", "OBSERVED_CAPTURE_VARIABILITY")),
    ]
    for model in MAIN_MODELS:
        vals = calc[model, "R"]
        ref = calc["B1", "R"]
        specs = dict(meta, model=model, target="R", event_denominator=vals["event_denominator"],
                     rederived_from=str(OPT04_SEL))
        for name, unit, source in declared:
            values = vals["mean_observed_capture" if name == "capture_SD" else name]
            average = float(values.std(ddof=1) if name == "capture_SD" else values.mean())
            build.record("FIG04", "C", name, average, unit, source, comparison="Model estimate",
                         uncertainty_n=len(values), denominator=meta["capacity"] if name == "refit_overlap_pct" else None,
                         calculation="Sample SD across draws" if name == "capture_SD" else "Arithmetic mean",
                         **specs)
            if model not in ("M1", "M3"):
                continue
            if name == "capture_SD":
                delta = average - ref["mean_observed_capture"].std(ddof=1)
                build.record("FIG04", "C", name, delta, "events", source, comparison="Candidate minus B1",
                             uncertainty_n=50, calculation="Difference of sample SDs across the same 50 draws", **specs)
                continue
            d = summary(values - ref[name])
            if name == "refit_overlap_pct":
                q = one(paired_stability, record_type="summary", model=model, reference_model="B1", target="R",
                        metric="independent_overlap_difference")
                source = stability_path
            elif name == "mean_observed_capture":
                q = one(observed, record_type="paired_summary", model=model, comparison_model="B1", target="R",
                        metric="observed_captured_n")
            elif name == "mean_absolute_capture_difference":
                q = one(pairs, record_type="paired_summary", model=model, comparison_model="B1", target="R",
                        metric="absolute_capture_diff_n")
            else:
                q = one(performance, record_type="summary", model=model, reference_model="B1", target="R",
                        metric="log_loss")
            check_summary(d, q, f"{model} − B1 {name}")
            estimate = d.pop("estimate")
            build.record("FIG04", "C", name, estimate, "percentage points" if name == "refit_overlap_pct" else unit,
                         source, comparison="Candidate minus B1", calculation="Mean of matched candidate minus B1 values", **d, **specs)
        for system in ("B0_common", "B1_common_sensitivity"):
            for direction in ("forward", "reverse"):
                values = common[model, "R", system, direction]
                d = summary(values)
                estimate = d.pop("estimate")
                build.record("FIG04", "C", "expected_capture_loss", estimate, "expected events",
                             opt("OPT08", "EXPECTED_CAPTURE_LOSS"), comparison="Model estimate", reference_system=system,
                             direction=direction, calculation="Mean sum(reference risk in reference list − reference risk in model list)",
                             **d, **specs)
                if model in ("M1", "M3"):
                    delta = summary(values - common["B1", "R", system, direction])
                    q = one(contrast_table, model=model, comparison_model="B1", record_type="paired_summary", target="R",
                            direction=direction, reference_system=system, metric="expected_loss_n")
                    check_summary(delta, q, f"{model} − B1 expected loss, {system}/{direction}")
                    est = delta.pop("estimate")
                    build.record("FIG04", "C", "expected_capture_loss", est, "expected events", contrasts_path,
                                 reference_system=system, direction=direction, comparison="Candidate minus B1",
                                 calculation="Mean matched difference in reference-based loss", **delta, **specs)
    build.check("Main R model contrasts and conditional MCSE", 16, contrasts_path)


def check_summary(calc, frozen, label):
    match([calc[key] for key in ["estimate", "lower", "upper", "mcse", "uncertainty_n"]],
          [frozen["mean"], frozen.p05, frozen.p95, frozen.mcse_mean, frozen.n], label)


def supplements(build):
    inc_path = AIM / "PROD01_AIM3_BLOCK_INCREMENT.csv"
    corr_inc = CORR / "CORR01_HRS_INCREMENTS.csv"
    inc = build.read(inc_path)
    primary = inc.loc[inc.dataset.eq("CHARLS") & inc.target.eq("R_MINUS_M")
                      & inc.block.isin(["BASE_SES", "BASE_ACCESS"]) & inc.metric.isin(["AUROC", "Brier", "log_loss"])]
    sb = AIM / "PROD01_BOOTSTRAP_INCREMENTS.parquet"
    drawn = build.parquet(sb)
    require(len(primary) == 6 and ((primary.CI95_low < 0) & (primary.CI95_high > 0)).all(),
            "Prespecified primary increment coverage mismatch")
    for q in primary.itertuples():
        z = drawn.loc[drawn.dataset.eq("CHARLS") & drawn.target.eq(q.target)
                      & drawn.metric.eq(q.metric) & drawn.block.eq(q.block)]
        require(len(z) == z.bootstrap.nunique() == 200, "Incomplete prior scalar bootstrap records")
        match(np.quantile(z.gain, [.025, .975]), [q.CI95_low, q.CI95_high], "S01 paired increment quantiles")
    build.copy_supp("S01_PRESPECIFIED_INCREMENTAL_GAIN", inc_path, primary)
    build.check("Six prespecified differences in incremental gain and interval limits", 6, inc_path)
    for name, prod_tail, corr_tail in [
        ("CALIBRATION_BINS", "CALIBRATION", "CALIBRATION"),
        ("SUBGROUP_PERFORMANCE", "SUBGROUP_PERFORMANCE", "SUBGROUPS"),
        ("ORIGINAL_RANK_DIAGNOSTICS", "RISK_RANK_COMPARISON", "RANKS"),
        ("OTHER_INCREMENTAL_GAINS", "BLOCK_INCREMENT", "INCREMENTS"),
    ]:
        source = AIM / f"PROD01_AIM3_{prod_tail}.csv"
        corrected = CORR / f"CORR01_HRS_{corr_tail}.csv"
        left = build.read(source).query('dataset != "HRS"')
        if name == "OTHER_INCREMENTAL_GAINS":
            left = left.drop(index=primary.index)
        build.supp(f"S02_{name}", pd.concat([left.assign(source_file=str(source)),
                                            build.read(corrected).assign(source_file=str(corrected))], ignore_index=True))
    build.copy_supp("S02_MISSINGNESS_SENSITIVITY", AIM / "PROD01_AIM3_MISSINGNESS_SENSITIVITY.csv")
    for index, stage, tails in [
        ("S06", "OPT08", ("EXPECTED_CAPTURE_LOSS", "COMMON_REFERENCE_COMPARISONS", "REPLACEMENT_DECOMPOSITION",
                         "BOUNDARY_ANALYSIS", "OBSERVED_CAPTURE_VARIABILITY", "REFIT_PAIR_COMPARISONS",
                         "MECHANISM_SYNTHESIS")),
        ("S07", "OPT01", ("STRATEGY_COMPARISON", "JOINT_OUTCOME_CAPTURE", "WEIGHT_TRADEOFF")),
        ("S07", "OPT02", ("STRATEGY_COMPARISON", "JOINT_OUTCOME_CAPTURE", "PAIRED_CAPTURE_DIFFERENCES", "BOOTSTRAP_SUMMARY")),
        ("S08", "OPT03", ("PREDICTION_PERFORMANCE", "FIXED_CAPACITY_CAPTURE", "JOINT_OUTCOME_PERFORMANCE",
                         "HYPERPARAMETERS", "PAIRED_MODEL_COMPARISONS", "CALIBRATION_BINS")),
        ("S08", "OPT04", ("PERTURBATION_PERFORMANCE", "LIST_STABILITY", "PAIRED_STABILITY_DIFFERENCES",
                         "JOINT_OUTCOME_PERFORMANCE", "SELECTION_BOUNDARY")),
        ("S08", "OPT05", ("EXTERNAL_PREDICTION_PERFORMANCE", "EXTERNAL_FIXED_CAPACITY_CAPTURE",
                         "EXTERNAL_PAIRED_COMPARISONS", "FINAL_HYPERPARAMETERS", "EXTERNAL_JOINT_OUTCOME_PERFORMANCE",
                         "EXTERNAL_JOINT_CALIBRATION", "BOOTSTRAP_SUMMARY")),
        ("S09", "OPT06A", ("STRATEGY_COMPARISON", "EVENT_CAPTURE", "BOUNDARY_ANALYSIS", "HELDOUT_DRAW_AGREEMENT")),
    ]:
        for tail in tails:
            build.copy_supp(f"{index}_{stage}_{tail}", opt(stage, tail))
    params_source = Path("PHASEIII/OPT04/restricted/selected_full_parameters.json")
    params = pd.DataFrame(build.json(params_source))
    params[["C_M", "C_R"]] = np.asarray(params.pop("cs").tolist())
    build.supp("S08_OPT04_FIXED_TUNING_BY_FOLD", params.assign(source_file=str(params_source)))
    opt05_scope(build)
    opt06_scope(build)
    build.copy_supp("S10_HRS_POPULATION_RECONCILIATION", HRS / "03_corrected_derivations/CORR01_ANALYTIC_POPULATION_RECONCILIATION.csv")
    build.copy_supp("S10_HRS_RECOGNITION_TRANSITIONS", HRS / "02_label_patch/CORR01_LABEL_TRANSITION_SUMMARY.csv")
    nhanes = PROD / "01_aim1/PROD01_AIM1_WEIGHTED_ESTIMATES.csv"
    build.copy_supp("S10_NHANES_CROSS_SECTIONAL_CONTEXT", nhanes, build.read(nhanes).query('dataset == "NHANES"'))
    for source in [
        "PHASEIII/OPT06B/OPT06B_SCIENTIFIC_REPORT.md",
        "PHASEIII/OPT07/OPT07_SCIENTIFIC_REPORT.md",
        "PHASEIII/OPT07B/OPT07B_SCIENTIFIC_REPORT.md",
        "adjudication/HRS_R_CORR01_PI_LOCK/CORR01_PI_SCIENTIFIC_LOCK.md",
        "PHASEII/STAB01/INDEPENDENT_AUDIT/STAB01_INDEPENDENT_AUDIT_REPORT.md",
    ]:
        build.input(source)


def opt05_scope(build):
    path = opt("OPT05", "FINAL_HYPERPARAMETERS")
    params = build.read(path)
    for model, target, param, value in [("B1", "M", "C", 1.0), ("B1", "R", "C", 1.0), ("M1", "both", "kappa", 0)]:
        q = one(params, model=model, target=target, parameter=param, selected=True)
        match(q.candidate, value, "OPT05 full-development hyperparameter")
    for c in ("ELSA", "HRS"):
        with np.load(build.input(f"PHASEIII/OPT05/restricted/{c}_external_predictions.npz"), allow_pickle=False) as z:
            m = list(z["models"])
            require(np.array_equal(z["probability"][m.index("M1")], z["probability"][m.index("B1")]),
                    f"OPT05 {c}: zero sharing fails B1 identity check")
    build.check("External zero-coupling choice and exact B1/M1 prediction identity", 5, path)


def opt06_scope(build):
    path = Path("PHASEIII/OPT06A/restricted/consensus_lists_and_construction_inputs.npz")
    rows = []
    frozen = build.read(opt("OPT06A", "STRATEGY_COMPARISON"))
    with np.load(build.input(path), allow_pickle=False) as z:
        for model in ("B0", "B1"):
            for target in TARGETS:
                for half, direction in [(0, "forward"), (1, "reverse")]:
                    s2, s3 = (z[f"{model}_{target}_{half}_{s}_rows"] for s in ("S2", "S3"))
                    require(len(set(s2)) == len(set(s3)) == 531 and set(s2) == set(s3), "Risk constraint changed a list")
                    split = ("forward_1_25_to_26_50", "reverse_26_50_to_1_25")[half]
                    q = frozen.loc[frozen.model.eq(model) & frozen.target.eq(target)
                                   & frozen.direction.eq(split) & frozen.record_type.eq("strategy")]
                    require(one(q, strategy="S3").heldout_overlap_pct < one(q, strategy="S1").heldout_overlap_pct,
                            "The holdout comparison disagrees with the accepted OPT06A reporting boundary")
                    rows.append(dict(model=model, target=target, direction=direction, k=531,
                                     S2_S3_symmetric_difference=0, source_file=str(path)))
    build.supp("S09_RISK_CONSTRAINT_IDENTITY", pd.DataFrame(rows))
    build.check("OPT06A fixed-list identity with and without the 1% risk constraint", len(rows), path)


def md_table(headers, rows):
    def cell(val):
        return str(val).replace("|", "&#124;")
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
                      *["| " + " | ".join(map(cell, row)) + " |" for row in rows]])


def main_tables(build, demographics, performance, prioritization, matrix_path):
    h1 = ["Characteristic", *COHORTS]
    h2a = ["Cohort", "Predictors", "Target", "Events", "AUROC [95% CI]", "AP [95% CI]",
           "Brier [95% CI]", "Log loss [95% CI]"]
    h2b = ["Cohort", "Predictors", "K", "Spearman ρ", "Shared", "Overlap, %", "Jaccard",
           "M list, M", "M list, R", "R list, M", "R list, R", "Top-20% shared"]
    titles = [
        "Table 1. Cohort characteristics and observed outcome distributions",
        "Table 2A. Target-specific prediction performance",
        "Table 2B. Fixed-capacity prioritization",
    ]
    table1 = [f"# {titles[0]}",
              "Baseline summaries refer to the complete paired prediction populations. Categorical cells give n (%)."]
    for group, rows in demographics.items():
        table1.extend([f"## {group}", md_table(h1, rows)])
    table1.extend(["[Table 1 notes](../FIGTAB01_TABLE_NOTES.md#table-1)",
                   "[Numerical source data](../Source_Data/TABLE01_SOURCE_DATA.csv)"])
    (build.out / "Main_Tables/TABLE01.md").write_text("\n\n".join(table1) + "\n")
    table2 = [
        "# Table 2. Predictive performance and fixed-capacity prioritization",
        "## A. Target-specific predictive performance", md_table(h2a, performance),
        "## B. Fixed-capacity prioritization", md_table(h2b, [
            [*row[:6], f"{row[6]:.3f}", *row[7:]] for row in prioritization]),
        "Capture columns give observed counts for the indicated evaluation outcome in a target-specific list. "
        "Paired cohort counts and event denominators appear in Table 1.",
        "[Table 2 notes](../FIGTAB01_TABLE_NOTES.md#table-2)",
        "[Numerical source data](../Source_Data/TABLE02_SOURCE_DATA.csv)",
    ]
    (build.out / "Main_Tables/TABLE02.md").write_text("\n\n".join(table2) + "\n")
    pages = [
        dict(sheet="Table 1", title=titles[0], headers=h1, groups=demographics,
             widths=[280, 170, 170, 170], note="Complete paired prediction cohorts. Categorical cells give n (%)."),
        dict(sheet="Table 2A", title=titles[1], headers=h2a, groups={"": performance},
             widths=[112, 94, 65, 69, 144, 144, 153, 153],
             note="Original 95% full-pipeline percentile bootstrap intervals."),
        dict(sheet="Table 2B", title=titles[2], headers=h2b, groups={"": prioritization},
             widths=[110, 87, 54, 143, 69, 155, 72, 78, 78, 78, 78, 138],
             note="M list, R gives R events captured by the M-risk list. The list columns report counts."),
    ]
    matrix_path.write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("--workbook-input", required=True, type=Path, help="Temporary typed table input for XLSX rendering")
    args = parser.parse_args()
    build = Build(args.project.resolve(), args.output.resolve())
    build.load_authority()
    cohorts = cohort_data(build)
    demo = table1(build, cohorts)
    perf = phase1_performance(build, cohorts)
    ranks, composition = rankings_and_fusion(build, cohorts)
    data = cohorts["CHARLS"]
    historical_stability(build, data["meta"]["n"], data["meta"]["capacity"])
    target_switch(build, data, composition)
    refits_and_models(build, data)
    supplements(build)
    main_tables(build, demo, perf, ranks, args.workbook_input)
    build.save()
    print(f"{len(build.input_hashes)} input fingerprints, {len(build.checks)} reconciliation groups, "
          f"{len(build.supplement)} supplementary datasets")


if __name__ == "__main__":
    main()
