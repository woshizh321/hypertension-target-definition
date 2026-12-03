"""Generate the R1–R4 numerical record and the reviewable supplementary tables."""

import argparse
from pathlib import Path

import pandas as pd

from build_evidence import COHORTS, MAIN_MODELS, MODELS, TARGETS, md_table, one


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def main_source(root, asset):
    return read(root / f"Source_Data/{asset}_SOURCE_DATA.csv")


def supp(root, name):
    return read(root / "Supplementary" / f"{name}.csv")


def whole(x):
    return f"{int(x):,}"


def signed(x, places=0):
    return f"{x:+.{places}f}".replace("-", "−")


def limits(lo, hi, precision=3):
    return f"[{lo:.{precision}f}, {hi:.{precision}f}]".replace("-", "−")


def write(path, paragraphs):
    path.write_text("\n\n".join(paragraphs) + "\n")


def numerical(root):
    census = main_source(root, "FIG01")
    rank = main_source(root, "FIG02")
    evidence = main_source(root, "TABLE02")
    capture = main_source(root, "FIG03")
    models = main_source(root, "FIG04")
    ranking_runs = [("CHARLS", "FULL"), *((name, "BASE") for name in COHORTS)]

    def cv(cohort, metric):
        return one(census, panel="A", cohort=cohort, metric=metric).estimate

    def oc(panel, target, metric, comparison=None):
        key = {"comparison": comparison} if comparison else {}
        return one(capture, panel=panel, target=target, metric=metric, **key).estimate

    group = [
        "# FIGTAB01 numerical results",
        "Review evidence from the frozen Phase I and CORR01 assets, separately specified STAB01, and exploratory "
        "Phase III. Numeric source files retain full precision. The values below use display rounding.",
        "## R1. Concordant risk rankings can produce discordant priority lists",
        md_table(["Cohort", "Baseline eligible", "Paired N", "Nominal years", "M events", "R events", "K per list"], [
            [name, *[whole(cv(name, m)) for m in ["baseline_eligible", "paired_prediction", "horizon",
                                                  "M_events", "R_events", "capacity"]]] for name in COHORTS]),
    ]
    rows = []
    for cohort, block in ranking_runs:
        key = dict(cohort=cohort, predictor_set=block)
        rho = one(evidence, panel="B", metric="spearman_rho", **key)
        top = one(evidence, panel="B", metric="overlap", capacity_pct=10, **key)
        j = one(evidence, panel="B", metric="jaccard", capacity_pct=10, **key)
        def observed(list_target):
            return " / ".join(whole(one(evidence, panel="B", metric="observed_capture", capacity_pct=10,
                                       list_target=list_target, target=t, **key).estimate) for t in TARGETS)
        rows.append([cohort, block, f"{rho.estimate:.3f}", f"{whole(top.numerator)}/{whole(top.denominator)} ({top.estimate:.1%})",
                     f"{j.estimate:.3f}", observed("M"), observed("R")])
    group += [
        md_table(["Cohort", "Predictors", "Spearman ρ", "Shared / K (overlap)", "Jaccard",
                  "M-risk list captures M / R", "R-risk list captures M / R"], rows),
        "CHARLS FULL Spearman ρ was 0.917 (original 95% CI 0.783–0.950). Each list contained 177 people outside "
        "the other list, and 354/531 were shared (66.7%, original 95% CI 44.0–77.6%). CHARLS results use averaged "
        "held-out predictions. ELSA and HRS use the unchanged complete-development CHARLS BASE models, with longer "
        "nominal outcome windows. The complete BASE rank and overlap estimates are descriptive. "
        "[Figure 2 source data](Source_Data/FIG02_SOURCE_DATA.csv) · [Table 2](Main_Tables/TABLE02.md)",
        "At 20% capacity, the CHARLS FULL intersection was 821/1,061 (77.4%). The six original R-minus-M differences "
        "in incremental gain from adding education or healthcare contact to BASE all had intervals that included zero. "
        "The complete comparisons include AUROC, Brier score and log loss for both domains. "
        "[Capacity sensitivity](Supplementary/S04_CAPACITY_SENSITIVITY.csv) · "
        "[Six prespecified contrasts](Supplementary/S01_PRESPECIFIED_INCREMENTAL_GAIN.csv)",
        "## R2. Target-dependent disagreement persists under training perturbations",
    ]
    historical = rank.loc[rank.panel.eq("C")]
    bridge = supp(root, "S05_RETAINED_B0_BRIDGE")
    group += [
        md_table(["STAB01 comparison", "Comparisons", "Mean overlap (%)", "Empirical P5–P95 (%)", "MCSE (pp)"], [
            [q.evaluation_context, whole(q.uncertainty_n), f"{q.estimate:.2f}",
             limits(q.lower, q.upper, 2), f"{q.mcse:.3f}"] for q in historical.itertuples()]),
        "STAB01 kept the CHARLS FULL evaluation cohort, scores' held-out folds and 531-person capacity fixed. "
        "The original overlap was 66.7%. Its position in the historical empirical range is descriptive. "
        "The 200 historical perturbations support the archived summary. Historical individual predictions, "
        "pair intersections and full fit logs are unavailable. "
        "[Historical stability table](Supplementary/S05_HISTORICAL_STABILITY.csv)",
        f"The retained B0 bridge gave within-target overlap of {bridge.iloc[0].estimate:.2f}% (M) and "
        f"{bridge.iloc[1].estimate:.2f}% (R) across 25 disjoint pairs. The matched cross-target mean was "
        f"{bridge.iloc[2].estimate:.2f}% across 50 draws. The 500 fold-level training draw records matched the "
        "first 50 historical draws. The retained probabilities came from OPT04. "
        "[Retained B0 bridge](Supplementary/S05_RETAINED_B0_BRIDGE.csv)",
        "## R3. Membership disagreement and event capture quantify different consequences of prioritization",
    ]
    places = [row.estimate for row in capture.loc[capture.panel.eq("A")].itertuples()]
    group += [
        f"The original M-to-R switch replaced {places[0]:.0f} of 531 places. Same-target B0 refitting replaced "
        f"{places[1]:.2f} places on average for M and {places[2]:.2f} for R, using 25 disjoint pairs for each target. "
        "These are descriptions of a single original switch and of the specified refitting comparisons, respectively.",
        md_table(["Evaluation outcome", "Events before", "Events after", "Removed", "Added", "Signed net", "Event identities exchanged"], [
            [t, *[whole(oc("B", t, v, "Target switch")) for v in ["capture_before", "capture_after", "removed_events", "added_events"]],
             signed(oc("B", t, "net_capture_difference", "Target switch")), whole(oc("B", t, "event_identity_turnover", "Target switch"))]
            for t in TARGETS]),
        md_table(["B0 refit outcome", "Total events", "Mean capture (SD)", "Mean absolute difference, events",
                  "Mean event identities exchanged", "Mean absolute recall change (pp)", "Pairs ≥2 pp"], [
            [t, whole(oc("C", t, "total_events")), f'{oc("C", t, "mean_observed_capture"):.2f} ({oc("C", t, "capture_SD"):.2f})',
             f'{oc("C", t, "absolute_capture_difference_mean"):.2f}',
             f'{oc("B", t, "event_identity_turnover", f"{t} refitting"):.2f}',
             f'{oc("C", t, "absolute_recall_difference_mean"):.3f}', f'{whole(oc("C", t, "pairs_reaching_2pp"))}/25'] for t in TARGETS]),
        "Observed event identity turnover adds the numbers gained and lost, while net capture subtracts the losses "
        "from the gains. Across the two outcomes, similar mean absolute count changes become different recall changes "
        "because the event denominators differ. In retained R draws 1 and 2, each list captured 51 events, with 12 "
        "unique to each list. Figure 3C includes every pair. The two-percentage-point scale is descriptive. "
        "[Figure 3 source data](Source_Data/FIG03_SOURCE_DATA.csv) · [Full refit pair evidence](Supplementary/S06_OPT08_REFIT_PAIR_COMPARISONS.csv)",
        "## R4. Mitigation strategies yield different trade-offs in membership and event capture",
    ]
    fused = models.loc[models.panel.eq("A") & models.metric.eq("recall_change")]
    group += [
        md_table(["Cohort", "Predictors", "Outcome", "Own list → fusion", "Change, events", "Recall change, pp",
                  "Conditional 95% CI, pp"], [
            [q.cohort, q.predictor_set, q.target, f"{whole(q.reference_capture)} → {whole(q.fusion_capture)}",
             signed(q.numerator), signed(q.estimate, 3),
             limits(q.lower, q.upper, 3) if pd.notna(q.lower) else "—"] for q in fused.itertuples()]),
        "Every comparison uses its evaluated target's original list as the reference. The six complete BASE intervals "
        "come from paired evaluation cluster bootstraps conditional on the frozen scores, with 2,000 replicates. All "
        "six include zero. CHARLS FULL is a four- and one-event increase on this fixed sample. Its paired intervals "
        "are unavailable. [Figure 4 source data](Source_Data/FIG04_SOURCE_DATA.csv)",
    ]
    tradeoffs = [
        ("R overlap, %", "refit_overlap_pct", 3, {}),
        ("R mean observed capture, events", "mean_observed_capture", 2, {}),
        ("R capture SD, events", "capture_SD", 2, {}),
        ("R mean absolute pair difference, events", "mean_absolute_capture_difference", 2, {}),
        ("R mean log loss", "mean_log_loss", 6, {}),
    ]
    for ref, system in [("B0", "B0_common"), ("B1", "B1_common_sensitivity")]:
        for direction in ("forward", "reverse"):
            tradeoffs.append((f"R expected loss, {ref} {direction} (expected events)", "expected_capture_loss", 3,
                              dict(reference_system=system, direction=direction)))
    rows = []
    for label, metric, places, keys in tradeoffs:
        get = lambda model, comp: one(models, panel="C", metric=metric, model=model, comparison=comp, **keys)
        model_estimates = [f"{get(m, 'Model estimate').estimate:.{places}f}" for m in MAIN_MODELS]
        deltas = []
        for model in ["M1", "M3"]:
            q = get(model, "Candidate minus B1")
            deltas.append(signed(q.estimate, places) + (f" ({q.mcse:.{places}f})" if pd.notna(q.mcse) else ""))
        rows.append([label, *model_estimates, *deltas])
    group += [
        md_table(["Metric", *MAIN_MODELS, "M1 − B1 (MCSE)", "M3 − B1 (MCSE)"], rows),
        "All model entries refer to the same 50 CHARLS FULL training draws, 5,303 evaluable participants, 267 R events "
        "and 531 places. Overlap values and absolute capture differences use 25 disjoint pairs. Overlap contrasts "
        "use percentage points. Common-reference expected losses use 25 matched evaluation draws per direction. "
        "Capture SD contrasts are differences of sample SDs. The MCSEs represent finite-draw precision conditional "
        "on the evaluation data and procedure. The matched M and R overlap ranges appear in Figure 4B.",
        "M1 improved R list overlap by 2.870 pp relative to B1, with 1.32 fewer observed events captured on average. "
        "The capture SD fell and the mean pairwise absolute difference increased by 0.08 events. Both B0 common "
        "references had higher expected loss with M1. B1 common-reference differences had opposite signs by split. "
        "For M3, the R mean pairwise absolute difference fell by 0.48 events. Ten pairs improved, ten worsened and "
        "five tied. Its mean capture fell by 0.08 events and common-reference expected losses rose in both directions.",
        "OPT05 selected C=1 for both tuned ridge tasks and κ=0 for partial sharing. M1 and B1 predictions were "
        "identical in both external cohorts. External evaluations use one frozen BASE model per strategy. OPT06A had "
        "lower holdout overlap than the mean-risk list in all eight model–target–direction comparisons, with the same "
        "lists under its constrained and unconstrained frequency rules. [Supplementary S8–S9](Supplementary/FIGTAB01_SUPPLEMENT.md#s8-complete-model-comparisons)",
    ]
    write(root / "FIGTAB01_NUMERICAL_RESULTS.md", group)


def supplementary(root):
    primary = supp(root, "S01_PRESPECIFIED_INCREMENTAL_GAIN")
    flags = supp(root, "S02_CHARLS_CALIBRATION_SLOPE_CHECK")
    cap = supp(root, "S04_CAPACITY_SENSITIVITY")
    cap = cap.loc[cap.capacity_pct.eq(20)]
    synth = supp(root, "S06_OPT08_MECHANISM_SYNTHESIS")
    core = synth.loc[synth.record_type.eq("core_summary")]
    perf = supp(root, "S08_OPT05_EXTERNAL_PREDICTION_PERFORMANCE")
    opt05capture = supp(root, "S08_OPT05_EXTERNAL_FIXED_CAPACITY_CAPTURE")
    held = supp(root, "S09_OPT06A_HELDOUT_DRAW_AGREEMENT")
    strategy = supp(root, "S09_OPT06A_STRATEGY_COMPARISON")
    opt06events = supp(root, "S09_OPT06A_EVENT_CAPTURE")
    attrition = supp(root, "S10_ATTRITION")
    index = supp(root, "SUPPLEMENT_DATA_INDEX")
    paragraphs = [
        "# Supplementary results",
        "The linked CSV tables retain estimate precision and source paths. Within-cohort estimates refer to the stated "
        "paired population unless a row names an education-mappable subset or another sensitivity population.",
        "## S1. Six original prespecified contrasts",
        "Differences are the R-target gain minus the M-target gain, in the complete paired CHARLS population (N=5,303, "
        "602 M and 267 R events). Gains are extended minus BASE for AUROC and BASE minus extended for each loss. "
        "The intervals are from 200 paired full-pipeline community-bootstrap replicates.",
        md_table(["Added domain", "Measure", "R-minus-M gain", "Original 95% CI"], [
            ["Education" if q.block == "BASE_SES" else "Healthcare contact", q.metric.replace("_", " "),
             signed(q.gain, 6), limits(q.CI95_low, q.CI95_high, 6)] for q in primary.itertuples()]),
        "Each original interval includes zero. The [full-precision S1 table](S01_PRESPECIFIED_INCREMENTAL_GAIN.csv) retains all six contrasts.",
        "## S2. Original prediction performance, calibration and sensitivities",
        "The source tables include every original internal predictor block and the full and education-mappable external "
        "sets, using corrected HRS assets for all affected domains. AP uses the average-precision convention. "
        "The original education-mappable HRS R-minus-M AUROC gain is secondary and pertains to 1,613 people. "
        "The matched population and estimates are in the other gains table.",
        md_table(["CHARLS predictors", "Target", "Observed calibration slope", "Original 95% CI", "Archived slopes below point / 200"], [
            [q.predictor_set, q.target, f"{q.slope:.4f}", limits(q.CI95_low, q.CI95_high, 4),
             f"{q.below_point}/200"] for q in flags.itertuples()]),
        "The original CHARLS calibration slope points all lie above their respective upper limits. Archived scalar "
        "draws reproduce the original percentiles. The exact cause and coverage of the intervals remain unresolved. "
        "Calibration intercepts, slopes, fixed-bin probabilities, subgroup denominators, and fully observed "
        "source-information sensitivity are included below.",
        "## S3. Cross-capture matrices and four-state composition",
        "S3 contains separate M and R observed counts, event denominators, Recall@K and Precision@K for each "
        "original risk list. Joint states are available for each complete list, intersection, both target-only subsets "
        "and the neither-selected subset, under both capacity fractions. A person can meet both outcomes.",
        "## S4. Capacity sensitivity",
        md_table(["Cohort", "Predictors", "Shared / K at 20%", "Overlap (%)", "Jaccard", "Original overlap 95% CI (%)"], [
            [q.cohort, q.predictor_set, f"{whole(q.shared)}/{whole(q.k)}", f"{100*q.overlap:.1f}", f"{q.Jaccard:.3f}",
             limits(100*q.overlap_CI95_low, 100*q.overlap_CI95_high, 1) if pd.notna(q.overlap_CI95_low) else "—"]
            for q in cap.itertuples()]),
        "Top-20% uses the ceiling of 20% of paired N. The complete BASE comparisons use deterministic descriptive "
        "estimates. The original education-mappable external rank diagnostics and their respective intervals are in S2.",
        "## S5. Historical stability and retained B0 bridge",
        "Historical STAB01 records the original-list retention and selection-frequency counts as well as the primary "
        "overlap families. Empirical 5th–95th percentiles describe variation under the fixed perturbation design. "
        "The original individual predictions, per-draw overlaps and complete fitted-model logs were unavailable. "
        "The retained B0 bridge reproduces 500 historical draw records and uses separately archived OPT04 predictions. "
        "The first 50 draws are shared by design between the two records.",
        "## S6. Observed capture, event turnover and probability-reference analyses",
        "All rows use the CHARLS FULL paired cohort (N=5,303, M/R events 602/267, K=531). Actual event metrics "
        "describe 50 lists or 25 disjoint pairs. Expected loss and replacement-risk gaps use fixed probabilities "
        "from the specified construction half. The reverse direction swaps construction and evaluation halves. "
        "Forward and reverse results, B0 and B1 common references, and each model's own reference are retained separately.",
    ]
    rows = []
    for model in MODELS:
        for t in TARGETS:
            q = one(core, model=model, target=t, reference_system="B0_common", direction="forward")
            def two(system, field, precision):
                return " / ".join(f"{one(core, model=model, target=t, reference_system=system, direction=d)[field]:.{precision}f}"
                                  for d in ["forward", "reverse"])
            rows.append([model, t, f"{q.mean_observed_capture_n:.2f}", f"{q.sd_observed_capture_n:.2f}",
                         f"{q.mean_absolute_refit_capture_diff_n:.2f}", f"{q.mean_replaced_event_identities_n:.2f}",
                         two("B0_common", "expected_loss_n_mean", 3), two("B1_common_sensitivity", "expected_loss_n_mean", 3)])
    paragraphs += [
        md_table(["Model", "Outcome", "Mean capture", "Capture SD", "Mean absolute pair difference",
                  "Mean event turnover", "B0 expected loss, F / R", "B1 expected loss, F / R"], rows),
        "Expected event units are sums of estimated probabilities. The risk gap is the mean reference-score difference "
        "between the removed and added subsets for a given list, conditional on the selected split and reference. "
        "The boundary file retains rank 85–95 percentile analyses, replacement counts, distances and correlations. "
        "The individual units in the CSVs are model draws or pairs with aggregate counts and probabilities.",
        "## S7. Decision-level fusion",
        "OPT01 gives all CHARLS FULL strategies and state compositions, the available deterministic weight trade-off and "
        "point contrasts for rank fusion, normalized probability fusion and expected minimax regret. OPT02 gives "
        "strategy and state summaries plus paired recall contrasts against both original references for the original "
        "BASE and education-mappable comparisons. The matching outcome-specific M and R contrasts supply Figure 4A.",
        "## S8. Complete model comparisons",
        "Five models appear in the archived fixed internal (OPT03), perturbed internal (OPT04) and frozen external "
        "(OPT05) evaluations. B0 is original ridge, B1 tuned ridge, M1 partial parameter sharing, M2 four-state "
        "modeling and M3 community bagging. Internal tuning, fixed perturbation settings, external development settings, "
        "calibration and the applicable paired comparisons appear in the corresponding data tables.",
        "External BASE models use unchanged CHARLS-derived predictions. ELSA has 2,075 participants (383 M, 142 R, "
        "K=208) and HRS CORR01 has 1,623 (196 M, 186 R, K=163). B1 selected C=1 for both targets and M1 selected "
        "κ=0, producing identical B1 and M1 scores. External model comparisons describe related four-year outcomes.",
        md_table(["Cohort", "Model", "Target", "AUROC", "AP", "Brier", "Log loss", "Calibration slope", "Captured / events"], [
            [r.cohort if r.cohort != "HRS" else "HRS CORR01", r.model, r.target, f"{r.AUROC:.4f}", f"{r.AP:.4f}",
             f"{r.Brier:.5f}", f"{r.log_loss:.6f}", f"{r.calibration_slope:.4f}",
             f"{one(opt05capture, cohort=r.cohort, model=r.model, target=r.target).captured_events}/{r.target_events}"]
            for r in perf.itertuples()]),
        "## S9. Held-out perturbation comparisons",
        "OPT06A compared mean-risk consensus (S1) with frequency consensus (S2) and its 1% expected-capture constraint "
        "(S3). Forward uses draws 1–25 for construction and 26–50 for evaluation. Reverse swaps the halves. "
        "All eight evaluated rows give lower mean holdout overlap for S3 than S1. S2 and S3 selected the same 531 "
        "people within every row. MCSE conditions on the constructed lists and 25 evaluation draws.",
    ]
    held_rows = []
    for model in ["B0", "B1"]:
        for t in TARGETS:
            for label, direction in [("Forward", "forward_1_25_to_26_50"), ("Reverse", "reverse_26_50_to_1_25")]:
                keys = dict(model=model, target=t, direction=direction)
                q = one(held, record_type="paired_summary", strategy="S3", reference="S1", **keys)
                a, b = [one(strategy, record_type="strategy", strategy=s, **keys) for s in ["S1", "S3"]]
                count = [one(opt06events, strategy=s, **keys).captured_events for s in ["S1", "S3"]]
                held_rows.append([model, t, label, f"{a.heldout_overlap_pct:.3f}", f"{b.heldout_overlap_pct:.3f}",
                                  f"{signed(q['mean'], 3)} ({q.mcse:.3f})", f"{count[0]} → {count[1]}"])
    paragraphs += [
        md_table(["Model", "Target", "Direction", "S1 overlap (%)", "S3 overlap (%)", "S3 − S1 pp (MCSE)",
                  "Observed capture S1 → S3"], held_rows),
        "## S10. Cohort flow, HRS CORR01 and endpoint definitions",
        md_table(["Disposition from baseline", *COHORTS], [
            [label, *[(whole(q.current_N) if pd.notna(q.current_N) else "Unavailable") for q in [
                one(attrition, cohort=c, category=key) for c in COHORTS]]]
            for key, label in [
                ("VALID_OBSERVED", "Both outcomes ascertainable"), ("KNOWN_DEATH", "Known death"),
                ("PROXY_ONLY", "Known proxy follow-up"), ("LINKED_ENDPOINT_UNRESOLVED", "Linked, one or both outcomes unresolved"),
                ("KNOWN_NONRESPONSE", "Known nonresponse"), ("UNRESOLVED_FOLLOWUP", "Unresolved follow-up"),
            ]]),
        "ELSA source records did not support separately identifying death and nonresponse in this accounting. "
        "Known proxies are excluded. In HRS, four linked self interviews with valid M and previously unresolved R "
        "entered under CORR01. The corresponding linked-unresolved count fell from 199 to 195. A total of 129 "
        "previously unresolved R classifications became positive across the HRS 2018 source population. "
        "The HRS baseline population stayed at 2,366. The corrected paired N is 1,623 and the corrected "
        "education-mappable subset is 1,613.",
        "HRS 2018 QC005 code 6 describes prior reported hypertension with no current hypertension or medication. "
        "It counts positive for the agreed history-based recognition endpoint. The correction removed an unsupported "
        "positive mapping for code 3, which was absent from the analyzed release. The archived HRS 2014 rules and "
        "the Aim 2 recognition pathway remained in force. [CORR01 scientific lock](../../adjudication/HRS_R_CORR01_PI_LOCK/CORR01_PI_SCIENTIFIC_LOCK.md)",
        "Measurement-defined elevation uses the original ≥140 mm Hg systolic or ≥90 mm Hg diastolic threshold. "
        "CHARLS and HRS use the mean of at least two valid paired readings. ELSA wave 4 uses readings two and three "
        "of three valid pairs, and wave 6 averages at least two valid pairs after source condition checks. R refers "
        "to historical professional recognition, with cohort-specific confirmatory and routing rules. The NHANES "
        "2015–2016 weighted state table provides cross-sectional context and uses the original examination sample "
        "weights, strata and PSUs. See the [original protocol](../../analysis/LABELBIAS_PROD01/00_lock/PROD01_ANALYSIS_LOCK.md).",
        "## Related exploratory records",
        "The archive also contains Phase III explorations of joint probabilities, decision scores and learning the "
        "M+/R− outcome. They fall outside the four display questions in this package. "
        "[OPT06B](../../PHASEIII/OPT06B/OPT06B_SCIENTIFIC_REPORT.md) · "
        "[OPT07](../../PHASEIII/OPT07/OPT07_SCIENTIFIC_REPORT.md) · "
        "[OPT07B](../../PHASEIII/OPT07B/OPT07B_SCIENTIFIC_REPORT.md)",
        "## Full-precision data tables",
    ]
    descriptions = ["Prespecified gain", "Phase I performance and sensitivities", "Cross-capture and composition",
                    "Capacity sensitivity", "Stability", "Consequences and reference risks", "Fusion", "Model comparisons",
                    "Held-out perturbations", "Cohort and endpoint details"]
    for i, label in enumerate(descriptions, start=1):
        paths = index[index.file.str.startswith(f"S{i:02d}_")]
        links = "\n".join(f"- [{p.file.removesuffix('.csv').split('_', 1)[1].replace('_', ' ').title()}]({p.file})"
                          for p in paths.sort_values("file").itertuples())
        paragraphs += [f"### S{i}. {label}", links]
    write(root / "Supplementary/FIGTAB01_SUPPLEMENT.md", paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    numerical(args.output)
    supplementary(args.output)


if __name__ == "__main__":
    main()
