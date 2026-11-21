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

## Machado baseline

Useful references:

- [Original model, Machado et al. (2009)](https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/Machado_Oliveira_Fernandes_CVD_Vis2009_final.pdf)
- [Precomputed matrices, MSc thesis, Appendix A](https://www.inf.ufrgs.br/~oliveira/students_dissertations/Masters/Gustavo_Machado_Masters_thesis_UFRGS_2010.pdf)
- [Colour Science implementation](https://colour.readthedocs.io/en/latest/generated/colour.matrix_cvd_Machado2009.html)
- [Colour Science source code](https://colour.readthedocs.io/en/master/_modules/colour/blindness/machado2009.html)

Adaptation used here:

- XYZ input converted to linear RGB
- Published protan and deutan matrices
- Severity levels from `0.0` to `1.0`
- Linear interpolation between `0.1` levels
- No clipping before RGB RMSE
- Machado RGB compared with projected target LMS
- sRGB encoding for display only

## Structure

```text
src/config.py          paths and constants
src/data_types.py      data containers
src/physiology.py      CIE curves and CVD shifts
src/simulator.py       spectral integration
src/color_spaces.py    display conversions
src/machado.py         Machado RGB baseline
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

Projected RGB RMSE:

| Model | Known | Intermediate |
|---|---:|---:|
| Pointwise | 2256.20 | 2121.24 |
| Linear | 3941.51 | 3696.58 |
| Bilinear | 4159.09 | 3305.43 |
| Machado | 2416.33 | 2266.80 |

Simple observations:

- Pointwise model: lowest LMS error
- Pointwise model: lowest projected RGB error
- Pointwise and Machado: close RGB results
- Linear model: weakest overall result
- Bilinear model: better than linear in LMS
- S channel: smallest error
- Intermediate severities: no degradation
- Machado comparison: appearance baseline only
- No claim of better perceptual accuracy

## Commands

```
python setup_data.py
python -m scripts.compute_normalization
python train.py --model pointwise
python evaluate.py --model pointwise
```
