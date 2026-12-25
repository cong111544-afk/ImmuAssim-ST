# ImmuAssim-ST

Gene-specific spatial expression reconstruction for neuroimmune profiling after cerebral ischemia.

ImmuAssim-ST estimates the benefit of neighborhood expression for individual target genes using cross-fitted ridge regression predictions. The model uses non-target transcript expression and Visium array coordinates.

## Data

- [GSE233814](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233814): four development sections and one held-out day 7 section.
- [GSE295060](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE295060): independent wild-type and Ppm1d-deficient sections.

Sample accessions and spatial dimensions are listed in `docs/provenance/Dataset_Manifest.csv`. Raw data and generated outputs are not distributed in this repository.

## Installation

Python 3.13 is recommended.

```bash
python -m pip install -r requirements.txt
python scripts/run_tests.py
```

## Analysis

Run from the repository root. Use a new output directory for each fit.

```bash
python scripts/prepare_data.py data
python scripts/run_real_data.py --data data --out runs/seed2026 --seed 2026
python scripts/utility_and_biology_analysis.py --data data --out runs/addon_seed2026 --seed 2026
python scripts/evaluate_run.py --run runs/seed2026 --coords runs/addon_seed2026/Spot_Coordinates.csv.gz --out runs/eval_seed2026
python scripts/extra_controls.py --data data --addon runs/addon_seed2026 --out runs/extra_seed2026 --seed 2026 --draws 10
python scripts/summarize_results.py --eval runs/eval_seed2026 --addon runs/addon_seed2026 --run runs/seed2026 --out runs/summary_seed2026
python scripts/program_recovery.py --run runs/seed2026 --out runs/summary_seed2026
python scripts/plot_analyses.py runs runs/figures
```

The plotting script generates analysis plots rather than the final manuscript layout. Molecular association analyses report transcript correlations and candidate ligand–receptor co-detection.

## Source

- `src/strict_nested_v3`: nested model fitting and utility estimation.
- `src/reference_implementation`: regression models and spatial data utilities.
- `scripts`: data preparation, evaluation, expression-program analysis and plotting.

