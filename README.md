# Topsoil-Spectral-Regime

Code for reproducing the cross-validation splits and model training pipelines in:

> *Spectral encoding regimes govern texture-driven bias in continental soil carbon monitoring and cropland degradation screening*

## Installation

Requires Python 3.11+ (CUDA on Linux for neural training).

```bash
python -m pip install -r requirements.txt
```

## Verify Split Logic

Run the synthetic test (no soil data or GPU required):

```bash
python test_splits.py
```

Expected output: `All five split schemes passed.`

## Data Preparation

Raw spectra are not distributed. Obtain the public datasets directly from:
- **LUCAS (2009 & 2015 Vis–NIR)**: [European Soil Data Centre (ESDAC)](https://esdac.jrc.ec.europa.eu/)
- **USDA-KSSL (OSSL v1.3 Vis–NIR & MIR)**: [Open Soil Spectral Library (OSSL)](https://soilspectroscopy.org/)

Harmonize the cohort tables following Supplementary Method S1 before running the scripts below.

## Reproducing Results

> Use separate working directories for different data versions, as scripts write to relative paths (`results/`, `gpu/`).

### 1. Standalone Split Generation

```bash
python splits.py <dataset> <mode> <cohort.csv> <output.json>
# Example:
python splits.py lucas country europe.csv country5.json
```

| Dataset & Mode | Required CSV Columns |
| :--- | :--- |
| `lucas country` | `POINT_ID`, `OC_gkg`, `country` |
| `lucas spatial` | `POINT_ID`, `OC_gkg`, `x_laea`, `y_laea` |
| `lucas random` | `POINT_ID`, `OC_gkg` |
| `kssl state` | `id.layer_uuid_txt`, `region` |
| `kssl random` | `id.layer_uuid_txt` |

### 2. European LUCAS

Arrange the harmonized inputs as:

```text
processed/
├── LUCAS2009/                 features.csv, point_ids.npy, spectra.npy, wavelengths.npy
├── LUCAS2015/                 features.csv, point_ids.npy, spectra.npy, wavelengths.npy
└── LUCAS2009_2015_revisit/    features_2009.csv, features_2015.csv
```

Run preprocessing and training from `lucas/`:

```bash
cd lucas

# 1. Generate frozen splits and preprocessed spectra
python prepare.py /path/to/processed

# 2. Classical ML: <PLSR|RF|XGBoost> <raw|standard|snv|sg|absorbance> <split> <fold 0-4>
python classical.py PLSR standard l09_mineral_country5 0

# 3. Neural models: <cnn|mlp|transformer|cmome|sandcnn> <split> <fold 0-4>
python run.py cnn country 0 --tag standard --objective base
```

- `--objective` options: `base` (MSE), `log` (`log1p`), `weight` (sand inverse-frequency), `g2` (Gauch regularization), `dro` (GroupDRO).
- For cross-year transfer in `classical.py`, use `09to15` or `15to09` as `<split>`.
- For multi-model stacking, run `stacking.py` with validation and test predictions.
- Held-out predictions are saved to `results/<run>/oof.npz`.

### 3. North American KSSL

Place the locally prepared OSSL v1.3 files in the **repository root** (one level above `kssl/`):
- `KSSL_soilsite.gz`
- `KSSL_visnir.gz`, `KSSL_mir.gz`
- `KSSL_visnir_qc.csv`, `KSSL_mir_qc.csv`
- `KSSL_visnir_audit.csv`, `KSSL_pair_audit.csv`, `KSSL_mir_audit.csv`

Run preprocessing and batch training from `kssl/`:

```bash
cd kssl

# 1. Freeze splits and preprocess Vis–NIR / MIR arrays
python prepare.py

# 2. Generate GPU training schedule (gpu_plan.csv)
python plan.py

# 3. Run all classical ML jobs -> kssl/results/
python cpu.py

# 4. Run all neural jobs -> kssl/gpu/
python gpu.py
```

## License

MIT License.
