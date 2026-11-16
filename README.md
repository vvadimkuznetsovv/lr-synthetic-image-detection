# Likelihood Ratios in Synthetic Image Detection: Validation under Generator and Data Source Shift

P.M. Urvachev, Yu.V. Dubenko, V.A. Kuznetsov, N.H. Basma  
Kuban State Technological University, Krasnodar

Code for reproducing the experiments of the paper. Scores, per-image likelihood ratios, generator registry
and the manifest with the revisions of all external code are in the Zenodo deposit:
<https://doi.org/10.5281/zenodo.24275525>. No data, images or weights are stored in this repository.

## Contents

- `src/forensic_metrics.py` – Cllr, Cllr_min, ELUB bounds, Tippett curves, bootstrap, multiple-comparison adjustments.
- `src/families.py` – registry of generators and their families.
- `scripts/` – data preparation, feature extraction, detector scoring, experiments, appendices, tables and figures;
  `run-*.sh` are the launchers of the calibration steps, `fetch-*.sh` download the public datasets.
- `data/generator_release_dates.csv` – release dates of the generators (used by the time-split check).
- `tests/` – unit tests of the metrics (`python -m pytest tests -q`).

## Quick check without GPU

Download the deposit, unpack it, and recompute table 1 and the ELUB bounds from the stored scores:

    pip install numpy scipy scikit-learn
    python scripts/kd1_final_deposit_check.py <deposit_dir> [--variant main|no_resize|equal_factor] [--out <dir>]

Pooled calibration (needs the saved per-image LR files of the full run, `pooled_<detector>[_ownpool]_iso.json`):

    python -B scripts/kd1_final_deposit_pooled.py <deposit_dir> --runs <dir_with_json> --out <dir>

## Full pipeline

All paths hang off one data root: `export LRSID_DATA=/path/to/data` (default `./data`). The launchers
change to the repository root themselves. Public detectors are cloned from their own repositories at the
revisions listed in `manifest.yaml` of the deposit; the SPAI detector needs a separate environment
(timm 0.4.12, yacs), set `SPAI_PYTHON` to its interpreter. A Hugging Face token is read from `HF_TOKEN`.

1. Data: `fetch-ntire.sh`, `fetch-openfake.sh`, `fetch-zenodo.sh` (Synthbuster, OpenForensics; RAISE-1k for the controls is downloaded by hand),
   `fetch_model_weights.py` (generator weights for own images).
2. Three processing variants: `prepare_images.py`, `prepare_openfake.py` (main: crop/resize to 768),
   `prepare_no_resize.py` (no downscaling), `prepare_kd1_controls.py` (equal downscaling factor and other reals),
   `make_matched_reals.py`.
3. Own images: `caption_reals.py` (prompts), `generate_corpus.py`.
4. Features and scores: `extract_image_features.py` (CLIP), `train_strong_detector.py` (ResNet-50),
   `score_external_detectors.py` (published detectors), `run-kd1-external.sh`, `run-kd1-modern-full.sh`,
   `run-kd1-bfree.sh`, `run-kd1-spai-*.sh`, `run-kd1-univfd.sh`, `run-kd-quickgelu.sh`.
5. Core experiments: `e_kd1_generator_shift.py` (generator shift), `e_kd1_pooled_calibration.py`
   (pooled calibration), `e_kd3_mechanism.py` (own images, `run-kd3-analysis.sh`).
6. Appendices and checks: `kd1_*.py` (leave-one-generator-out, family exclusion, reverse arm, factorial and
   equal-factor controls, bootstrap, binormal model, few-shot fixes, robustness), launched by
   `run-kd1-v3-*.sh`, `run-kd1-family.sh`, `run-kd1-fullpath.sh`, `run-kd1-resample.sh`,
   `run-kd1-robustness.sh`, `run-kd1-review-fix.sh`.
7. Tables and figures: `kd1_article_tables.py`, `plot_kd_article_figures.py`.
8. Deposit: `kd1_build_deposit.py`, then `kd1_final_deposit_check.py` and `kd1_final_deposit_pooled.py`.
   Names to be kept out of the package are read from `LRSID_FORBIDDEN` (comma-separated).

Each script has a docstring with its arguments; the GPU steps expect one or several CUDA cards, the LR systems
run on CPU.

## Not distributed

NTIRE, OpenFake and RAISE images, detector and generator weights, and the code of the published detectors.
Fetch them from the original sources; their licences apply.

## Requirements

`pip install -r requirements.txt` (versions of the published run are listed in the file).

## License

MIT, see `LICENSE`.

## Citation

P.M. Urvachev, Yu.V. Dubenko, V.A. Kuznetsov, N.H. Basma. Likelihood Ratios in Synthetic Image Detection:
Validation under Generator and Data Source Shift. Manuscript, 2026.
Data: <https://doi.org/10.5281/zenodo.24275525>.
