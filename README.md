# Membership and event capture in fixed-capacity risk prioritization: a multi-cohort study of hypertension-related outcomes

This repository contains the analysis and display code accompanying the study. It compares how prediction target and variation in model fitting affect membership of a fixed-capacity list, the number of observed events captured and which events are captured. It also evaluates trade-offs with rank fusion, regularization, partial parameter sharing and bagging.

- **M** is measurement-defined blood pressure elevation, using mean systolic blood pressure ≥140 mm Hg or mean diastolic blood pressure ≥90 mm Hg and source-specific valid-reading rules.
- **R** is participant-reported professional recognition of hypertension, using the cohort-specific questionnaire and history rules. The documented HRS 2018 correction is included. The two outcomes measure different observations and neither is a clinical reference standard for the other. [Variable definitions](documentation/VARIABLE_DEFINITIONS.md)
- **CHARLS** provided 2013–2015 development and community-grouped internal evaluation, with about two years of follow-up. **ELSA** waves 4–6 and **HRS** 2014–2018 provided about four years of external follow-up using frozen CHARLS BASE models. **NHANES** 2015–2016 supplied supplementary cross-sectional context. [Study design](documentation/STUDY_DESIGN.md)

## Data and environment

Obtain data under the providers' conditions through [CHARLS](https://charls.pku.edu.cn), [ELSA and the UK Data Service](https://www.elsa-project.ac.uk/data-and-documentation), [HRS](https://hrsdata.isr.umich.edu) and [CDC/NCHS for NHANES](https://www.cdc.gov/nchs/nhanes). The repository includes code and local interface specifications. Source data, individual predictions, private provenance and manuscript aggregate datasets are held separately. Permission to redistribute aggregate datasets must be established with the relevant providers. [Access and source interfaces](DATA_ACCESS.md)

Use Python 3.14.4 and install the pinned package versions with `python -m pip install -r environment/requirements.txt`. Set `DATA_ROOT`, `SOURCE_CONFIG` and `PROJECT_ROOT` for the original pipeline. For the secondary and exploratory analyses, follow the instructions for the separate private workspace and its trusted authority files. Keep inputs and all generated outputs outside the Git checkout. [Software environment](environment/README.md) · [Source configuration example](documentation/source_paths.example.json) · [Private exploratory configuration](documentation/PHASEIII_REPRODUCIBILITY.md)

## Analysis order

1. Construct cohort outcomes, apply the corrected HRS mapping, prepare baseline predictors and run the original paired M and R analyses. The six prespecified incremental-prediction contrasts and the separate original FULL prioritization comparison belong to this stage. [Phase I workflow](documentation/ANALYSIS_WORKFLOW.md)
2. For the subsequently specified stability analysis, use the original CHARLS FULL cohort, paired predictions and folds, and the trusted private STAB01 authority. The historical analysis used 200 training-community perturbations. [STAB01 workflow](documentation/STAB01_REPRODUCIBILITY.md)
3. Use existing authorized snapshots for the later exploratory comparisons of fusion, models, matched refits, external evaluation and event capture. The modules include null and unfavorable comparisons, the complete five-model comparison, observed events and replacements, and split-reference expected capture loss. [Execution order and Supplement S1–S10 map](documentation/PHASEIII_REPRODUCIBILITY.md)
4. Render the manuscript displays from verified local aggregate ledgers. The plotting steps use saved estimates and uncertainty intervals without model fitting. [Display workflow and inputs](documentation/MANUSCRIPT_DISPLAYS.md)

## Main figure and table scripts

| Exhibit | Script | Input |
| --- | --- | --- |
| Figure 1 · Study design and analytical framework | [render_figures.py](code/manuscript_displays/render_figures.py), `--figures 1` | Revised cohort and design ledger |
| Figure 2 · Rankings and membership | [render_figures.py](code/manuscript_displays/render_figures.py), `--figures 2` | Revised summary and frozen aggregate CHARLS FULL rank-difference quantiles and intervals |
| Figure 3 · Membership and observed capture | [render_figures.py](code/manuscript_displays/render_figures.py), `--figures 3` | Saved turnover, observed capture and perturbation summaries |
| Figure 4 · Mitigation trade-offs | [render_figures.py](code/manuscript_displays/render_figures.py), `--figures 4` | Saved fusion contrasts and model summaries |
| Table 1 · Cohort characteristics and outcome distributions | [prepare_revision.py](code/manuscript_displays/prepare_revision.py) and [render_workbook.py](code/manuscript_displays/render_workbook.py) | Cohort flow, baseline characteristics and observed states, with the paired ELSA GP suppressions |
| Table 2 · Prediction and prioritization results | [prepare_revision.py](code/manuscript_displays/prepare_revision.py) and [render_workbook.py](code/manuscript_displays/render_workbook.py) | Original predictive metrics and same-list capture and ranking ledgers |
| Figure S1 · Calibration | [render_figure_s1.py](code/manuscript_displays/render_figure_s1.py) | Locally screened calibration bins in the reader-facing aggregate workbook |

## Reproducibility limits

- The historical STAB01 participant predictions and per-draw intersections were incompletely retained. The later 50 matched draws reused the historical sampling records and provide a direct basis for the later comparisons. Complete independent verification of the 200-draw results remains unavailable.
- The 50-draw optimization experiment held selected outer-fold hyperparameters fixed across perturbations. The later event-capture and mitigation work was exploratory. Expected capture loss is conditional on the reference model.
- External performance uses the observed four-year outcome windows. The results do not establish calibration of two-year absolute risk in ELSA or HRS. The original CHARLS calibration-slope percentile intervals are retained with unresolved coverage and shift.
- Code and documentation permit inspection and authorized local execution with the required inputs. This publication update used syntax, synthetic checks and local display comparisons with saved data. Independent end-to-end reproduction from licensed raw inputs remains unestablished.

## Citation and license

Cite the accompanying manuscript when available and identify the repository commit used for any reproduction. No code DOI or release tag is assigned. The [MIT license](LICENSE) applies to original repository code. Provider terms govern source data and derived participant records.
