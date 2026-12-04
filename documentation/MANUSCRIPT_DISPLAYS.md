# Manuscript display workflow

Use authorized local display ledgers and the disclosure-screened aggregate workbook. The plotting steps read saved estimates and uncertainty intervals. They do not fit models, run bootstrap replicates or access participant records.

## Main figures and tables

Set `ORIGINAL_DISPLAYS` to an authorized original FIGTAB01 display directory containing `Source_Data/` and `Supplementary/`. Set `DISPLAY_STAGE` to an existing access-controlled directory outside the checkout. Its `rev1` subdirectory must be new.

```bash
python code/manuscript_displays/prepare_revision.py \
  --original "$ORIGINAL_DISPLAYS" --output "$DISPLAY_STAGE/rev1" \
  --workbook-input "$DISPLAY_STAGE/workbook.json"
python code/manuscript_displays/render_workbook.py \
  --matrix "$DISPLAY_STAGE/workbook.json" \
  --output "$DISPLAY_STAGE/rev1/Main_Tables/FIGTAB01_MAIN_TABLES.xlsx"
python code/manuscript_displays/render_figures.py --output "$DISPLAY_STAGE/rev1"
```

For Figure 2 alone, point `--output` to a prepared or otherwise authorized revised directory and pass `--figures 2`. Figure 2 reads two aggregate ledgers:

- `Source_Data/FIG02_SOURCE_DATA.csv` supplies Spearman correlation and its interval, the list-membership panel and the historical perturbation panel.
- `Supplementary/S02_ORIGINAL_RANK_DIAGNOSTICS.csv` supplies the frozen 5th, 25th, 50th, 75th and 95th quantiles and their archived 95% intervals for the CHARLS FULL difference in percentile rank (R minus M). Multiply the stored fractions and interval endpoints by 100 to display percentile-rank points.

The Figure 2 renderer requires only these two aggregate inputs. The revised display preparation omits individual-rank cutoffs. It also masks the two ELSA general-practice cells jointly in Table 1, its editable workbook and its revised table ledger. The portable Excel renderer uses the typed main-table matrix, with formatting that may vary by engine.

## Supplementary Figure S1

Set `SCREENED_SOURCE_WORKBOOK` to the authorized reader-facing Aggregate Source Data workbook with the candidate disclosure screening applied. Run:

```bash
python code/manuscript_displays/render_figure_s1.py \
  --workbook "$SCREENED_SOURCE_WORKBOOK" --output-dir "$DISPLAY_STAGE/calibration"
```

The renderer reads the **Original calibration bins underlying Figure S1** section in **S4 Performance**. It retains the saved bin positions and draws the available archived intervals. Empty bins and withheld observations leave gaps in the series. The historical scripts in `code/figures/` document the original-analysis displays. The archive ledgers prepared for local scientific review can contain unscreened summaries and are subject to the applicable data-use terms. Workbooks, source ledgers and generated exhibits stay outside the public checkout.

## Local evidence assembly

Use the verified original display ledgers whenever they are available. To assemble them from the saved pipeline assets, access to the authorized frozen outputs and reconciliation inputs is required:

```bash
python code/manuscript_displays/build_evidence.py --project "$LABELBIAS_RESEARCH_ROOT" \
  --output "$DISPLAY_STAGE/original" --workbook-input "$DISPLAY_STAGE/original-workbook.json"
python code/manuscript_displays/write_results.py --output "$DISPLAY_STAGE/original"
```

This separate route reconciles saved results and scores under access control. It is unnecessary when rendering already prepared aggregate inputs. Figure 4's common-reference expected losses are retained in Supplementary Table S6a. Empirical perturbation ranges, Monte Carlo precision and bootstrap intervals retain their recorded meanings.
