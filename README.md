# Colorblind Adapter

Course project learning a physical color-vision-deficiency transform from hyperspectral images.

## Pipeline

```text
ICVL spectrum -> CIE XYZ -> model input
ICVL spectrum -> shifted CIE LMS -> model target
XYZ or LMS -> sRGB -> display only
```

The condition is a scalar in `[-1, 1]`: positive for protanomaly, negative for deuteranomaly, and zero for normal vision. Its absolute value is severity. Train, validation, and test sets are split by scene.

## Setup

Create `.env` at the repository root:

```env
HF_TOKEN=hf_your_token_here
```

Then run:

```powershell
python -m pip install -r requirements.txt
python setup_data.py
python -m scripts.compute_normalization
```

`setup_data.py` downloads 60 ICVL scenes, extracts non-overlapping 256x256 patches, writes their manifest, and downloads the CIE LMS and XYZ tables.

## Experiments

```powershell
python train.py --model pointwise
python train.py --model linear
python train.py --model bilinear
python evaluate.py --model pointwise
```

Models and figures are written to `artifacts/`.

## Structure

```text
src/config.py          paths and constants
src/data_types.py      data containers
src/physiology.py      CIE curves and CVD shifts
src/simulator.py       spectral integration
src/color_spaces.py    display conversions
src/dataset.py         samples and scene splits
src/models.py          three pixelwise models
scripts/               data preparation utilities
train.py               training
evaluate.py            metrics and diagnostic figure
```

## Results

Raw test RMSE:

| Model | Known | Intermediate | L | M | S |
|---|---:|---:|---:|---:|---:|
| Pointwise | 471.06 | 461.14 | 604.38 | 522.80 | 164.65 |
| Linear | 1001.11 | 902.38 | 1134.97 | 1304.38 | 130.72 |
| Bilinear | 749.27 | 667.07 | 861.80 | 962.66 | 121.65 |


## Commands

```
python setup_data.py
python -m scripts.compute_normalization
python train.py --model pointwise
python evaluate.py --model pointwise
```