# Exploratory execution and Supplement S1–S10

The scripts preserve the original exploratory calculations, seeds, folds, fitted-score rules and archived comparisons. The public adaptations configure paths and move literal private fingerprints to local authority files. The original Phase I comparison, the separately specified STAB01 analysis and the later exploratory analyses belong to different parts of the study chronology.

## Private workspace

Use a locally authorized archive, separate from the Git checkout:

- `LABELBIAS_RESEARCH_ROOT` points to the private root with the original layout: `analysis/LABELBIAS_PROD01/`, `adjudication/`, `00_governance/`, `PHASEII/STAB01/RESULTS/` and `PHASEIII/OPT*/`. The latter directories supply the original run records, specifications, code when needed for historical source identity, and controlled prediction archives. An authorized maintainer must supply these snapshots. Public code alone cannot authenticate or supply them.
- `LABELBIAS_EXPLORATORY_AUTHORITY` points to a trusted private JSON file. Its top-level `files` object maps project-root-relative paths to expected lowercase SHA-256 digests. For OPT01 the input paths are listed in `ASSETS`, for OPT02 and OPT03 in `load_provenance()` and `LOCKED`, and for OPT04 the additional path is `PHASEII/STAB01/RESULTS/restricted/draw_log.json`. Obtain the expected values from the project custodian. Computing expected values from whichever inputs are present would not establish historical identity.
- Phase I uses a separate `LABELBIAS_PHASE1_AUTHORITY` file with an `input_sha256` object keyed by `CHARLS`, `ELSA` and `HRS`, and an `hrs_ordered_id_targets_sha256` string. STAB01 uses its [own private authority and trusted reference](STAB01_REPRODUCIBILITY.md).
- All command outputs below go to a new, access-controlled directory outside the checkout and outside the frozen archive. Keep individual outputs, local manifests and all provenance files private. The runner verifies archival dependencies. Newly exported files and the public adapter's own code identity are distinct from the archival identities expected by downstream historical checks.

## Recommended order and entry points

Run only the stages whose authorized dependencies are available. Use the original authorized lineage for subsequent historical-reference checks. The commands below document the entry points, including the ones that fit models or resample. They were not used to rerun scientific analyses for this release.

| Stage | Command from the repository root | Scope |
| --- | --- | --- |
| OPT01 | `python code/exploratory/OPT01/opt01.py --output-dir "$RUN_ROOT/OPT01"` | Original CHARLS FULL lists, rank and probability fusion, and minimax regret |
| OPT02 | `python code/exploratory/OPT02/opt02.py --output-dir "$RUN_ROOT/OPT02"` | Common BASE strategy comparisons, education-mappable sensitivity and conditional paired intervals |
| OPT03 | `python code/exploratory/OPT03/opt03_fit.py --output-dir "$RUN_ROOT/OPT03"`, then [opt03_evaluate.py](../code/exploratory/OPT03/opt03_evaluate.py) with the same output | Independent ridge, tuned ridge, shared coefficients, four-state multinomial ridge and community bagging |
| OPT04 | `python code/exploratory/OPT04/opt04_fit.py --output-dir "$RUN_ROOT/OPT04"`, then [opt04_evaluate.py](../code/exploratory/OPT04/opt04_evaluate.py) with the same output | 50 matched CHARLS FULL perturbations, with the prior selected outer-fold hyperparameters fixed |
| OPT05 | `python code/exploratory/OPT05/opt05_models.py baseline --output-dir "$RUN_ROOT/OPT05"`, then [opt05_external.py](../code/exploratory/OPT05/opt05_external.py) with `baseline-qc`, [opt05_models.py](../code/exploratory/OPT05/opt05_models.py) with `develop`, and [opt05_external.py](../code/exploratory/OPT05/opt05_external.py) with `evaluate`, all with the same output | Frozen CHARLS BASE models evaluated in ELSA and corrected HRS, with no external fitting or recalibration. Zero coupling is the selected external shared-model setting. |
| OPT06A | `python code/exploratory/OPT06A/opt06a.py --output-dir "$RUN_ROOT/OPT06A"` | Selection-frequency and constrained consensus comparison |
| OPT08 | `python code/exploratory/OPT08/opt08.py --output "$RUN_ROOT/OPT08"` | Observed capture and replacement, two split-reference directions, expected loss and model trade-offs |

The related joint-probability and M+/R− explorations appear separately in [OPT06B](../code/exploratory/OPT06B/opt06b.py), [OPT07](../code/exploratory/OPT07/opt07.py) and [OPT07B](../code/exploratory/OPT07B/opt07b.py). Use `--output-dir` for OPT06B and `--output` for OPT07 and OPT07B. These are the supplementary archival references outside the four main display questions.

## Supplement map

| Supplement | Primary entry |
| --- | --- |
| S1 – Six prespecified contrasts | [Original paired prediction](../code/analysis/03_aim3_prediction.py) |
| S2 – Original performance, calibration and sensitivities | [Original paired prediction](../code/analysis/03_aim3_prediction.py) and [historical calibration display](../code/figures/calibration_display.py). The disclosure-screened manuscript Figure S1 uses the [reader-facing renderer](../code/manuscript_displays/render_figure_s1.py) |
| S3/S4 – Cross-capture, joint states and capacity sensitivity | [Original ranking](../code/analysis/03_aim3_prediction.py), [OPT01](../code/exploratory/OPT01/opt01.py), [OPT02](../code/exploratory/OPT02/opt02.py) and [display evidence assembly](../code/manuscript_displays/build_evidence.py) |
| S5 – Historical stability and matched 50-draw bridge | [STAB01](STAB01_REPRODUCIBILITY.md) and [OPT04 evaluation](../code/exploratory/OPT04/opt04_evaluate.py) |
| S6/S6a – Observed capture, event turnover, expected loss | [OPT08](../code/exploratory/OPT08/opt08.py) and [REV1 table preparation](../code/manuscript_displays/prepare_revision.py) |
| S7 – Decision-level fusion | [OPT01](../code/exploratory/OPT01/opt01.py) and [OPT02](../code/exploratory/OPT02/opt02.py) |
| S8 – All five models | [OPT03](../code/exploratory/OPT03/opt03_evaluate.py), [OPT04](../code/exploratory/OPT04/opt04_evaluate.py) and [OPT05](../code/exploratory/OPT05/opt05_external.py) |
| S9 – Held-out perturbation comparisons | [OPT04](../code/exploratory/OPT04/opt04_evaluate.py) and [OPT06A](../code/exploratory/OPT06A/opt06a.py) |
| S10 – Cohort flow, HRS CORR01 and outcomes | [Outcome construction](../code/label_derivation/02_construct_primary_labels.py), [HRS recognition rule](../code/label_derivation/hrs_recognition.py) and [cross-sectional context](../code/analysis/02_aim1_aim2.py) |
