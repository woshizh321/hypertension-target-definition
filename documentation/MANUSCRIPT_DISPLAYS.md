# FIGTAB01 REV1 display reproduction

These entry points correspond to the current four manuscript figures, two main tables and Supplement S1–S10. Earlier figure scripts under `code/figures/` remain available for the original analysis.

With an authorized local FIGTAB01 source package already available, point `ORIGINAL_DISPLAYS` to its directory. It contains the original `Source_Data/` ledgers and `Supplementary/` tables. Choose an access-controlled, existing `DISPLAY_STAGE` outside the checkout. Its `rev1` subdirectory must be new.

```sh
python code/manuscript_displays/prepare_revision.py \
  --original "$ORIGINAL_DISPLAYS" --output "$DISPLAY_STAGE/rev1" \
  --workbook-input "$DISPLAY_STAGE/workbook.json"
python code/manuscript_displays/render_workbook.py \
  --matrix "$DISPLAY_STAGE/workbook.json" \
  --output "$DISPLAY_STAGE/rev1/Main_Tables/FIGTAB01_MAIN_TABLES.xlsx"
python code/manuscript_displays/render_figures.py --output "$DISPLAY_STAGE/rev1" --figures 1 3 4
```

The portable Excel renderer uses the same typed cell matrix as the revision's original workbook. Formatting can vary between spreadsheet engines. Figure 2A uses participant-level CHARLS ranks and membership, held only in the authorized local workspace. For the exact Figure 2, pass `--include-private-ranks` to the revision preparation step, with `Source_Data/Restricted/FIG02_PANEL_A_RANKS_LOCAL.csv` present in the original workspace. Render locally with `--figures 2`. The renderer requires those inputs for that figure.

Where an authorized original display package must be assembled from saved pipeline assets, run the two original evidence-assembly steps first:

```sh
python code/manuscript_displays/build_evidence.py --project "$LABELBIAS_RESEARCH_ROOT" \
  --output "$DISPLAY_STAGE/original" --workbook-input "$DISPLAY_STAGE/original-workbook.json"
python code/manuscript_displays/write_results.py --output "$DISPLAY_STAGE/original"
```

This route requires the private frozen output tree, including retained SYN01 and AUDIT01 reconciliation inputs. It reconciles and formats saved results and scores. Use the verified original ledgers if the private archives cannot be accessed. The source data and audit files are not part of the public repository. Figure 4's common-reference expected losses are retained in Supplement S6a. Empirical perturbation ranges, Monte Carlo precision and the various bootstrap intervals have distinct meanings and are kept separate in the source tables.
