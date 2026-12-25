# BARS

PyTorch code for **Coordinate Scaling and Feature Pairing in Exemplar-Free Class-Incremental Learning for Sensor Signals** (Guihao Qiu, Wenru Lin, Yong Lin, Yuxiang Zheng, and Tanfei Qu, Minjiang University).

BARS works in a frozen joint space made of 64-D mean-pooled temporal embeddings (1D-CNN or CfC) and 8-D physical descriptors. It stores only the centroid, diagonal variance, and sample count per class, shrinks variances toward the cross-class pooled estimate (`kappa = 5`), rescales centered source-class residuals coordinate-wise within `[0.33, 3.0]`, and fits an inverse-frequency weighted closed-form Ridge classifier (`gamma = 3e-4`).

## Setup

Python 3.9+ is required. The CfC backbone depends on `ncps==1.0.1`.

```bash
git clone https://github.com/linjialu1/BARS.git
cd BARS
pip install -r requirements.txt
```

## Datasets

Public datasets are not included in this repository. Put them under `data/` using the layout below:

| Dataset | Split (`train / val / test`) | Layout under `data/` | Source |
|---|---:|---|---|
| UCI-HAR (9 ch, 50 Hz, 6 cls) | `5564 / 1788 / 2947` | `data/UCI HAR Dataset/{train,test}/...` | [UCI ML Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) |
| WISDM-6 (3 ch, 20 Hz, 6 cls A-F) | `15014 / 3547 / 5696` | `data/wisdm.zip` | [UCI WISDM (2019)](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) |
| UWave (3 ch, 8 cls, pre-norm) | `96 / 24 / 320` | `data/UWaveGestureLibrary_{TRAIN,TEST}.ts` | [UEA/TSML Archive](https://www.timeseriesclassification.com/description.php?Dataset=UWaveGestureLibrary) |
| CWRU (1 ch, 48 kHz, 10 cls) | `1400 / 300 / 600` | `data/cwru/*.mat` (see `configs/cwru_48k_manifest.json`) | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) |

Fixed split indices and subject lists are in `configs/splits/*.json`. Seeds, class orders, and hyperparameters are in `configs/protocol.json`, and controlled comparison settings are in `configs/controlled.json`.

## Usage

```bash
# Print Tables 3-9 and Appendix C summaries from results/
python scripts/print_paper_tables.py

# Run frozen-space benchmarks (BARS, Rigid, Neural-Rigid, FeTrIL, FeCAM, Diag-GNB, Diag-Gauss, BARS-Perm, Oracle-72D)
python scripts/run_bars_benchmark.py --dataset uci_har --backbone 1D-CNN --data-dir data
python scripts/run_bars_benchmark.py --dataset cwru --backbone CfC --data-dir data

# Run controlled replay comparison (BARS, FeTrIL++ Shift/Multi, Rigid-Bal, ablations, CWRU predictions)
python scripts/run_controlled.py --dataset uwave --backbone 1D-CNN --data-dir data
python scripts/run_controlled.py --dataset cwru --backbone CfC --data-dir data
# Optional flags: --encoders <dir> to load saved Task-1 encoders (.npz), --validate for the validation grid
python scripts/run_controlled.py --dataset uwave --backbone 1D-CNN --data-dir data --validate

# Run trainable 12-epoch baselines and offline Joint-CNN
python scripts/run_nonfrozen_baselines.py --dataset uci_har --methods EWC ER PASS DT2W CMD-PCL Joint-CNN --data-dir data

# Compute the 192-pair marginal dispersion summary
python scripts/run_dispersion.py --data-dir data

# Run unit tests (no dataset download needed)
pytest -v
```

## Main Results

Primary 64-D mean-pooled 1D-CNN benchmarks (`n = 8` paired streams per unit, Table 3 and Table 7):

| Method | UCI-HAR `A_T / F_T` | WISDM-6 `A_T / F_T` | UWave `A_T / F_T` | Mean `A_T` | Train KiB | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Joint-CNN (Offline) | 91.4 / N/A | 61.5 / N/A | 79.1 / N/A | 77.3 | - | - |
| EWC (PNAS'17) | 42.8 / 49.5 | 35.3 / 57.3 | 22.9 / 30.6 | 33.7 | 841.6 | 3.59 |
| ER (NeurIPS'19) | 73.5 / 21.3 | 43.4 / 44.5 | 45.6 / 35.6 | 54.2 | 508.0 | 2.88 |
| PASS (CVPR'21) | 40.5 / -3.3 | 37.1 / 52.0 | 26.0 / 23.4 | 34.6 | 302.4 | 5.21 |
| DT2W (ICASSP'23) | 48.4 / 45.7 | 42.0 / 43.4 | 25.8 / 23.3 | 38.7 | 301.4 | 14.46 |
| CMD-PCL (AAAI'26) | 49.2 / 47.5 | 43.6 / 41.2 | 28.7 / 27.0 | 40.5 | 301.4 | 15.72 |
| FeTrIL (WACV'23) | 82.3 / 19.6 | 51.3 / 35.4 | 59.7 / 19.6 | 64.4 | 151.5 | 1.67 |
| FeCAM (fixed) | 77.3 / 3.9 | 52.1 / 13.9 | **61.5** / 16.7 | 63.6 | 256.5 | 1.68 |
| **BARS** | **85.6** / 15.0 | **59.3** / 26.6 | 58.3 / 24.2 | **67.7** | 153.9 | 1.68 |

With per-unit validation tuning on the three 1D-CNN primary benchmarks (Appendix C.1), BARS averages `68.83%` macro accuracy compared with `68.39%` for expanded 64-D FeCAM and `66.93%` for expanded 72-D FeCAM. Across all eight benchmark-backbone units, BARS improves over class-weighted rigid translation (`Rigid-Bal`) by `+1.21 pp` on average, beats column permutation (Shuffled columns, archived key `BARS-Perm`) by `+2.37 pp`, and outperforms the controlled `FeTrIL++ Shift` variant by `+1.05 pp` while reducing mean per-stream replay and fitting time from `81.27 ms` to `11.18 ms` on precomputed features at equal replay counts (excluding feature extraction). On 48 kHz CWRU with CfC, BARS reaches `75.1%` macro accuracy (vs. `73.2%` Rigid, `67.2%` FeTrIL, `55.0%` FeCAM) and cuts missed faults from `0.79%` (`Rigid-Bal`) to `0.32%`.

## Code Layout

- `bars/`: encoder backbones, BARS replay and Ridge head, baselines, dataset loaders, 8-D physical descriptors, and evaluation metrics.
- `configs/`: experimental protocol, controlled comparison grid, CWRU file manifest, and fixed split indices in `splits/`.
- `scripts/`: CLI scripts for running benchmarks, controlled comparisons, dispersion summaries, and printing paper tables.
- `results/`: per-stream CSV/JSON logs and `controlled/` outputs corresponding to Tables 3-9 and the appendices.
- `tests/`: synthetic unit tests.

## License

Released under the [MIT License](LICENSE).
