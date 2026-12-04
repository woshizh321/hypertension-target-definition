"""Prepare revision displays using the certified FIGTAB01 ledgers."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import shutil


COHORTS = ("CHARLS", "ELSA", "HRS CORR01")
SCOPES = (("CHARLS", "FULL"), ("CHARLS", "BASE"), ("ELSA", "BASE"), ("HRS CORR01", "BASE"))
MODELS = ("B0", "B1", "M1", "M3")
TARGETS = ("M", "R")
LOCK = "analysis/LABELBIAS_PROD01/00_lock/PROD01_ANALYSIS_LOCK.md"
LOSS_TABLE = "S06_R_COMMON_REFERENCE_LOSS.csv"
CAPTURE_METRICS = (
    ("Mean capture, events", "mean_observed_capture", 2),
    ("Capture SD, events", "capture_SD", 2),
    ("Mean absolute pair difference, events", "mean_absolute_capture_difference", 2),
    ("Mean log loss", "mean_log_loss", 6),
)
CLINICAL_STATES = {
    "Joint state 00": "M−/R−",
    "Joint state 10": "M+/R−",
    "Joint state 01": "M−/R+",
    "Joint state 11": "M+/R+",
}
HEALTHCARE = {
    "CHARLS": ("Hospital/outpatient contact, past month", "No contact, past month", "Contact unobserved, past month"),
    "ELSA": ("GP access easy", "GP access difficult", "Prefers not to visit GP", "GP access unobserved"),
    "HRS CORR01": ("Doctor contact, since last interview", "No contact, since last interview",
                   "Contact unobserved, since last interview"),
}
ELSA_WITHHELD_GP = {"Prefers not to visit GP", "GP access unobserved"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), reader.fieldnames


def write_csv(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def one(rows, **selectors):
    hits = [r for r in rows if all(r[key] == value for key, value in selectors.items())]
    if len(hits) != 1:
        raise ValueError(f"Expected one row for {selectors}. Found {len(hits)}.")
    return hits[0]


def cohort_name(cohort):
    return "HRS" if cohort == "HRS CORR01" else cohort


def number(value):
    return int(Decimal(value))


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", "&#124;") for v in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def text_file(path, blocks):
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one original text block starting with {old[:100]!r}")
    return text.replace(old, new)


def figure_sources(original, output):
    source = original / "Source_Data"
    destination = output / "Source_Data"
    for name in ("FIG01", "FIG02", "FIG04"):
        filename = f"{name}_SOURCE_DATA.csv"
        records, fields = read(source / filename)
        for row in records:
            row["display_cohort"] = cohort_name(row["cohort"])
        fields += ["display_cohort"]
        if name == "FIG01":
            fields += ["display_role", "definition_text"]
            for row in records:
                if row["panel"] == "A":
                    row["display_role"] = (
                        "CHARLS provided data for model development and internal evaluation." if row["cohort"] == "CHARLS"
                        else "External evaluation in ELSA and HRS used frozen CHARLS BASE models."
                    )
                if row["metric"] == "target_M":
                    row["definition_text"] = "Mean SBP ≥140 or DBP ≥90 mm Hg at follow-up"
                if row["metric"] == "target_R":
                    row["label_text"] = "Participant-reported prior recognition of\nhypertension by a healthcare professional"
        if name == "FIG02":
            records = [r for r in records if r["metric"] != "selection_boundary"]
        if name == "FIG04":
            original_figure4 = records
            displayed = {key for _, key, _ in CAPTURE_METRICS}
            records = [r for r in records if r["panel"] != "C" or r["metric"] in displayed]
        write_csv(destination / filename, records, fields)
    shutil.copy2(source / "FIG03_SOURCE_DATA.csv", destination)
    return original_figure4, fields


def prepare_table1(original, destination):
    path = original / "Source_Data/TABLE01_SOURCE_DATA.csv"
    rows, fields = read(path)
    scoped_measures = {label: owner for owner, labels in HEALTHCARE.items() for label in labels}
    for r in rows:
        r["display_cohort"] = cohort_name(r["cohort"])
        r["display_metric"] = CLINICAL_STATES.get(r["metric"], r["metric"])
        r["display_status"] = "available"
        if r["cohort"] == "ELSA" and r["metric"] in ELSA_WITHHELD_GP:
            for key in ("numerator", "denominator", "estimate", "percentage", "calculation"):
                r[key] = ""
            r.update(display_status="withheld", status_source="JBI candidate disclosure screening")
        elif r["metric"] == "Foreign/other qualification" and r["cohort"] != "ELSA":
            if number(r["estimate"]) != 0:
                raise ValueError("Nonzero count conflicts with the inapplicable education display category.")
            for key in ("numerator", "denominator", "estimate", "percentage"):
                r[key] = ""
            r.update(display_status="not_applicable", status_source=LOCK)
        elif r["metric"] == "Education not mappable, total":
            r["display_status"] = "subtotal"
        elif r["metric"].endswith("_missing") or "missing" in r["metric"] or "unobserved" in r["metric"]:
            r["display_status"] = "missingness_count"
    for metric, owner in scoped_measures.items():
        for cohort in COHORTS:
            if cohort == owner:
                continue
            base = one(rows, cohort=cohort, metric="paired_prediction")
            row = {key: base[key] for key in ["asset", "cohort", "display_cohort", "n", "capacity",
                                             "evaluation_context", "horizon_years", "wave_window"]}
            rows.append(dict(row, panel="Baseline", metric=metric, display_metric=metric,
                             source_file=LOCK, display_status="not_applicable", status_source=LOCK,
                             source_locator=f"Source-specific healthcare category for {cohort_name(owner)}"))
    write_csv(destination / path.name, rows, fields + ["display_cohort", "display_metric", "display_status", "status_source"])
    return rows


def table1_display(records):
    def cell(cohort, metric, sd=None):
        r = one(records, cohort=cohort, metric=metric)
        if r["display_status"] == "not_applicable":
            return "—"
        if r["display_status"] == "withheld":
            return "Withheld"
        if metric == "horizon":
            return f'{r["wave_window"]} (~{number(r["estimate"])} years)'
        if sd:
            deviation = one(records, cohort=cohort, metric=sd)["estimate"]
            return f'{Decimal(r["estimate"]):.1f} ({Decimal(deviation):.1f})'
        n = number(r["estimate"])
        if r["percentage"]:
            pct = Decimal(r["percentage"])
            percent = "<0.1" if 0 < pct < Decimal("0.05") else f"{pct:.1f}"
            return f"{n:,} ({percent})"
        return n

    def display(label, metric, sd=None):
        return [label, *(cell(name, metric, sd) for name in COHORTS)]

    return {
        "Population": [
            display("Baseline eligible, n", "baseline_eligible"),
            display("Paired prediction population, n", "paired_prediction"),
            display("Window (nominal years)", "horizon"),
            display("Selected per list, K", "capacity"),
        ],
        "Baseline characteristics": [
            item for key, label in [("age", "Age, years"), ("sbp", "Systolic blood pressure, mm Hg"),
                                    ("dbp", "Diastolic blood pressure, mm Hg")]
            for item in [display(f"{label}, mean (SD)", f"{key}_mean", f"{key}_sample_SD"),
                         display(f"{label} missing", f"{key}_missing")]
        ] + [display(label, label) for label in [
            "Female", "Male", "Sex missing", "Lower education", "Higher education", "Foreign/other qualification",
            "Education unobserved", "Education not mappable, total",
        ]],
        "Source-specific healthcare measures": [display(label, label) for labels in HEALTHCARE.values() for label in labels],
        "Observed outcomes": [display("M events", "M events"), display("R events", "R events")] + [
            display(clinical, code) for code, clinical in CLINICAL_STATES.items()
        ],
    }


def table2_display(original, destination):
    path = original / "Source_Data/TABLE02_SOURCE_DATA.csv"
    rows, fields = read(path)
    for r in rows:
        r["display_cohort"] = cohort_name(r["cohort"])
    write_csv(destination / path.name, rows, fields + ["display_cohort"])
    predictive, prioritization = [], []
    for name, block in SCOPES:
        key = dict(cohort=name, predictor_set=block)
        display = [cohort_name(name), block]
        for target in TARGETS:
            block_a = [one(rows, panel="A", metric=m, target=target, **key) for m in ["AUROC", "AUPRC", "Brier", "log_loss"]]
            predictive.append([*display, target, number(block_a[0]["event_denominator"]),
                               *(interval(r, 4) for r in block_a)])
        kscope = dict(key, panel="B", capacity_pct="10.0")
        rho = one(rows, metric="spearman_rho", panel="B", **key)
        shared = one(rows, metric="shared", **kscope)
        overlap = one(rows, metric="overlap", **kscope)
        jac = one(rows, metric="jaccard", **kscope)
        top20 = one(rows, metric="overlap", panel="B", capacity_pct="20.0", **key)
        overlap_text = f'{Decimal(overlap["estimate"]):.1%}'
        if overlap["lower"]:
            overlap_text += f' [{100*Decimal(overlap["lower"]):.1f}, {100*Decimal(overlap["upper"]):.1f}]'
        capture = []
        for listed in TARGETS:
            for outcome in TARGETS:
                observed = one(rows, metric="observed_capture", list_target=listed, target=outcome, **kscope)
                capture.append(f'{number(observed["estimate"])} ({Decimal(observed["recall"]):.1%})')
        prioritization.append([*display, number(shared["capacity"]), interval(rho, 3) if rho["lower"] else float(rho["estimate"]),
                               number(shared["estimate"]), overlap_text, float(jac["estimate"]), *capture,
                               f'{number(top20["numerator"]):,}/{number(top20["denominator"]):,} ({Decimal(top20["estimate"]):.1%})'])
    return predictive, prioritization


def interval(r, decimals):
    estimate, lo, hi = [Decimal(r[k]) for k in ["estimate", "lower", "upper"]]
    return f"{estimate:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def main_tables(original, output, workbook):
    folder = output / "Main_Tables"
    source = output / "Source_Data"
    demographics = table1_display(prepare_table1(original, source))
    performance, prioritization = table2_display(original, source)
    h1 = ["Characteristic", "CHARLS", "ELSA", "HRS"]
    h2a = ["Cohort", "Predictors", "Target", "Events", "AUROC [95% CI]", "AP [95% CI]",
           "Brier [95% CI]", "Log loss [95% CI]"]
    h2b = ["Cohort", "Predictors", "K", "Spearman ρ", "Shared", "Overlap, %", "Jaccard",
           "M list, M", "M list, R", "R list, M", "R list, R", "Top-20% shared"]
    titles = ["Table 1. Cohort characteristics and observed outcome distributions",
              "Table 2A. Target-specific predictive performance", "Table 2B. Fixed-capacity prioritization"]
    note1 = ("Complete paired prediction cohorts. Categorical cells give n (%). A dash denotes an inapplicable "
             "category. Both marked ELSA GP cells are withheld for disclosure control.")
    note2b = "Capture cells give count (Recall@K). The first label names the risk list and the second names the observed outcome."
    blocks = [f"# {titles[0]}", note1]
    for group, data in demographics.items():
        blocks += [f"## {group}", table(h1, data)]
    text_file(folder / "TABLE01.md", blocks + [
        "[Table 1 notes](../FIGTAB01_TABLE_NOTES.md#table-1)", "[Numerical source data](../Source_Data/TABLE01_SOURCE_DATA.csv)"])
    priority_md = [[*r[:3], f"{r[3]:.3f}" if isinstance(r[3], float) else r[3], *r[4:6],
                    f"{r[6]:.3f}", *r[7:]] for r in prioritization]
    text_file(folder / "TABLE02.md", [
        "# Table 2. Predictive performance and fixed-capacity prioritization",
        "## A. Target-specific predictive performance", table(h2a, performance),
        "## B. Fixed-capacity prioritization", table(h2b, priority_md), note2b,
        "[Table 2 notes](../FIGTAB01_TABLE_NOTES.md#table-2)", "[Numerical source data](../Source_Data/TABLE02_SOURCE_DATA.csv)"])
    pages = [
        dict(sheet="Table 1", title=titles[0], headers=h1, groups=demographics,
             widths=[280, 170, 170, 170], note=note1),
        dict(sheet="Table 2A", title=titles[1], headers=h2a, groups={"": performance},
             widths=[108, 93, 64, 69, 158, 158, 158, 158],
             note="Original 95% full-pipeline percentile bootstrap intervals."),
        dict(sheet="Table 2B", title=titles[2], headers=h2b, groups={"": prioritization},
             widths=[100, 85, 52, 146, 66, 154, 71, 89, 89, 89, 89, 146], note=note2b),
    ]
    workbook.write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def model_row(records, metric, decimal_places, **selectors):
    conditions = dict(metric=metric, panel="C", **selectors)
    values = [f'{Decimal(one(records, model=m, comparison="Model estimate", **conditions)["estimate"]):.{decimal_places}f}'
              for m in MODELS]
    for m in ("M1", "M3"):
        q = one(records, model=m, comparison="Candidate minus B1", **conditions)
        v = f'{Decimal(q["estimate"]):+.{decimal_places}f}'.replace("-", "−")
        if q["mcse"]:
            v += f' ({Decimal(q["mcse"]):.{decimal_places}f})'
        values.append(v)
    return values


def supplementary(original, output, fig4, fields):
    src = original / "Supplementary"
    dest = output / "Supplementary"
    for p in src.glob("*.csv"):
        if p.name != "SUPPLEMENT_DATA_INDEX.csv":
            shutil.copy2(p, dest)
    loss_rows = [r for r in fig4 if r["panel"] == "C" and r["metric"] == "expected_capture_loss"]
    write_csv(dest / LOSS_TABLE, [dict(r, display_table="S6a") for r in loss_rows], fields + ["display_table"])
    catalog, catalog_fields = read(src / "SUPPLEMENT_DATA_INDEX.csv")
    catalog.append(dict(file=LOSS_TABLE, rows=len(loss_rows)))
    write_csv(dest / "SUPPLEMENT_DATA_INDEX.csv", sorted(catalog, key=lambda r: r["file"]), catalog_fields)

    displayed = []
    for reference, code in [("B0 common reference", "B0_common"), ("B1 common reference", "B1_common_sensitivity")]:
        for direction in ("forward", "reverse"):
            displayed.append([reference, direction.title(), *model_row(loss_rows, "expected_capture_loss", 3,
                                                                       reference_system=code, direction=direction)])
    notes = [
        "### Table S6a. Common-reference expected R capture loss",
        table(["Reference", "Direction", *MODELS, "M1 − B1 (MCSE)", "M3 − B1 (MCSE)"], displayed),
        "CHARLS FULL, 5,303 paired participants, 267 observed R events and 531 places per list. Expected loss is the "
        "sum of R probabilities in the reference top-531 list minus that sum for the evaluated list, using the same "
        "reference probabilities for every model. The B0 and B1 references use original ridge and tuned ridge "
        "probabilities, respectively. Forward uses the mean probabilities from draws 1–25 as the reference and uses "
        "lists from draws 26–50 for evaluation. Reverse swaps the halves. Estimates average 25 held-out draws per "
        "direction. Candidate-minus-B1 contrasts use matched draws. Parentheses report the Monte Carlo standard "
        "error of each paired mean contrast. Expected-event units quantify model-based loss under the stated "
        "probability reference. Full-precision estimates, contrast MCSEs and available model-mean MCSEs are in the source table. "
        f"[Table S6a source data]({LOSS_TABLE})",
    ]
    path = src / "FIGTAB01_SUPPLEMENT.md"
    text = replace_once(path.read_text(encoding="utf-8"), "## S7. Decision-level fusion",
                        "\n\n".join(notes) + "\n\n## S7. Decision-level fusion")
    text = replace_once(text, "### S6. Consequences and reference risks",
                        f"### S6. Consequences and reference risks\n\n- [Table S6a common-reference R losses]({LOSS_TABLE})")
    (dest / path.name).write_text(text, encoding="utf-8")


def numerical_results(original, output, fig4):
    text = (original / "FIGTAB01_NUMERICAL_RESULTS.md").read_text(encoding="utf-8")
    text = replace_once(text, "# FIGTAB01 numerical results", "# FIGTAB01 REV1 numerical results")
    text = text.replace("| HRS CORR01 |", "| HRS |")
    text = text.replace("Event identities exchanged", "Event-positive individuals unique to either list")
    text = text.replace("Mean event identities exchanged", "Mean event identity turnover")
    text = text.replace("Mean absolute recall change (pp)", "Mean absolute recall difference (pp)")
    text = replace_once(text,
        "Observed event identity turnover adds the numbers gained and lost, while net capture subtracts the losses from the gains. "
        "Across the two outcomes, similar mean absolute count changes become different recall changes because the event denominators differ.",
        "Event identity turnover counts event-positive individuals unique to either list (G + L). The absolute net capture "
        "difference is |G − L|. The ordering of these quantities follows from their definitions. The evidence here "
        "is the observed size of the gap in each comparison. Similar mean absolute count differences yield different "
        "recall differences because the event denominators differ. The pair means are descriptive.")
    text = replace_once(text,
        "from paired evaluation cluster bootstraps conditional on the frozen scores, with 2,000 replicates.",
        "from 2,000 paired evaluation cluster bootstrap replicates conditional on the frozen scores. "
        "They quantify evaluation-sample variability with model development and tuning held fixed.")

    start = text.index("| Metric | B0 | B1 | M1 | M3 |")
    finish = text.index("M1 improved R list overlap", start)
    overlap_rows = []
    for t in TARGETS:
        row = [t]
        for m in MODELS:
            q = one(fig4, panel="B", metric="mean_overlap", model=m, target=t)
            row.append(f'{Decimal(q["estimate"]):.3f} [{Decimal(q["lower"]):.3f}, {Decimal(q["upper"]):.3f}]')
        overlap_rows.append(row)
    replacement = [
        table(["Outcome", *MODELS], overlap_rows),
        "Figure 4B shows mean overlap (%) and empirical P5–P95 from 25 disjoint pairs, with 531 places per list.",
        table(["R metric", *MODELS, "M1 − B1 (MCSE)", "M3 − B1 (MCSE)"],
              [[label, *model_row(fig4, metric, dp)] for label, metric, dp in CAPTURE_METRICS]),
        "Figure 4C uses the same 50 CHARLS FULL draws and 267 observed R events. Absolute pair differences use 25 pairs. "
        "Capture SD contrasts are descriptive differences in sample SD. Monte Carlo SEs quantify finite-draw precision. "
        "Supplementary Table S6a gives all four forward and reverse common-reference loss comparisons and their matched "
        "contrasts. Each reference uses model-based expected events. "
        "[Table S6a](Supplementary/FIGTAB01_SUPPLEMENT.md#table-s6a-common-reference-expected-r-capture-loss)",
    ]
    text = text[:start] + "\n\n".join(replacement) + "\n\n" + text[finish:]
    text = replace_once(text,
        "The capture SD fell and the mean pairwise absolute difference increased by 0.08 events.",
        "The capture SD fell from 2.92 to 2.79 events and the mean absolute pair difference increased by 0.08 events.")
    text = replace_once(text,
        "Both B0 common references had higher expected loss with M1. B1 common-reference differences had opposite signs by split.",
        "Expected loss increased with M1 in both B0-reference directions. The B1-reference differences had opposite signs across directions.")
    text = replace_once(text,
        "Its mean capture fell by 0.08 events and common-reference expected losses rose in both directions.",
        "Its mean capture fell by 0.08 events, R mean overlap fell by 0.264 percentage points, and expected loss "
        "rose under both common references in both directions. These capture-variability estimates describe the retained "
        "perturbations and provide exploratory evidence.")
    text = replace_once(text,
        "identical in both external cohorts. External evaluations use one frozen BASE model per strategy.",
        "identical in both external cohorts. The external comparison therefore evaluates a zero-coupling solution. "
        "External evaluations use one frozen BASE model per strategy and approximately four-year outcome windows.")
    (output / "FIGTAB01_REV1_NUMERICAL_RESULTS.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output path")
    parser.add_argument("--workbook-input", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    for name in ["Main_Figures", "Main_Tables", "Source_Data", "Supplementary"]:
        (args.output / name).mkdir()
    fig4, fields = figure_sources(args.original, args.output)
    main_tables(args.original, args.output, args.workbook_input)
    supplementary(args.original, args.output, fig4, fields)
    numerical_results(args.original, args.output, fig4)


if __name__ == "__main__":
    main()
