# Colorblind Adapter

Physics-guided simulation of red-green color vision deficiency from hyperspectral supervision.

## Scientific representation

The model does not predict an RGB image. It predicts a three-channel LMS cone-response field. RGB and sRGB are used only to display scientific representations on a conventional monitor.

```mermaid
flowchart LR
    H[Hyperspectral patch H] --> X[CIE XYZ input X]
    H --> T[Shifted LMS target C_target]
    X --> B[Normal XYZ-to-LMS baseline]
    X --> R[Learned residual]
    S[Signed CVD condition s] --> R
    B --> P[LMS prediction C_pred]
    R -->|multiplied by abs s| P

    X -. display only .-> DX[sRGB projection]
    T -. display only .-> DT[sRGB projection]
    P -. display only .-> DP[sRGB projection]
```

Solid arrows: scientific computation. Dashed arrows: display projection only.

```text
prediction = normal LMS baseline + abs(condition) * learned residual
```

The loss is computed between LMS responses, before RGB projection. Zero severity produces the shared normal-vision baseline exactly.

Condition convention:

```text
condition = 0    normal vision
condition > 0    protanomaly
condition < 0    deuteranomaly
abs(condition)   severity in [0, 1]
```

## Method

Each hyperspectral pixel is integrated against CIE sensitivity curves:

```text
ICVL spectrum -> CIE 1931 XYZ 2-degree functions -> model input
ICVL spectrum -> shifted CIE LMS 2-degree fundamentals -> model target
```

The simplified CVD simulator shifts the L fundamental toward shorter wavelengths for protanomaly and the M fundamental toward longer wavelengths for deuteranomaly. Severity scales the shift from 0 to 20 nm.

The code directly integrates the measured spectral values stored by ICVL. It does not apply a separate fixed solar illuminant. This is a simplified cone-level model, not a complete model of human perception or opponent processing.

## Data

- 60 deterministic ICVL scenes: first 60 scene names in lexicographic order
- 31 bands from 400 to 700 nm at 10 nm intervals
- 1,465 non-overlapping 256x256 patches
- Scene-level split: 42 train, 9 validation, 9 test
- 5 training conditions per patch
- Intermediate severities 0.25 and 0.75 reserved for evaluation

The scene-level split prevents patches from the same source scene from appearing in different subsets.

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

`setup_data.py` downloads the CIE reference tables and 60 ICVL scenes, extracts the patches, and writes the manifest. Normalization statistics and the train-fitted normal XYZ-to-LMS matrix are saved in `artifacts/normalization.npz`.

## Models

| Model | Parameters | Residual branch |
|---|---:|---|
| Linear | 15 | affine XYZ-condition mapping |
| Bilinear | 24 | explicit XYZ-condition interaction |
| Pointwise | 1,315 | nonlinear 1x1 network |

Train and evaluate:

```powershell
python train.py --model pointwise
python train.py --model linear
python train.py --model bilinear

python evaluate.py --model pointwise
python evaluate.py --model linear
python evaluate.py --model bilinear
```

Small pretrained checkpoints and normalization statistics are tracked in `artifacts/`. Evaluation figures are generated locally and ignored by Git.

## Machado baseline

Machado produces an RGB appearance simulation, whereas our model predicts LMS responses. The comparison is therefore performed only after projecting the LMS target and prediction into linear RGB.

Adaptation used here:

- XYZ converted to linear RGB
- Published protan and deutan matrices
- Severity matrices from 0.0 to 1.0 at 0.1 intervals
- Linear interpolation between neighboring levels
- No clipping before RGB RMSE
- sRGB encoding only for displayed figures

References:

- [Machado et al. (2009)](https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/Machado_Oliveira_Fernandes_CVD_Vis2009_final.pdf)
- [Precomputed matrices, Machado MSc thesis, Appendix A](https://www.inf.ufrgs.br/~oliveira/students_dissertations/Masters/Gustavo_Machado_Masters_thesis_UFRGS_2010.pdf)
- [Colour Science implementation](https://colour.readthedocs.io/en/latest/generated/colour.matrix_cvd_Machado2009.html)

## Results

Test results after adding the zero-severity residual constraint:

| Model | Known LMS RMSE | Intermediate LMS RMSE | Known RGB RMSE | Intermediate RGB RMSE |
|---|---:|---:|---:|---:|
| Pointwise | 334.44 | 282.76 | 1906.44 | 1564.74 |
| Bilinear | **288.96** | **271.00** | **1316.55** | **1089.01** |
| Linear | 744.69 | 591.05 | 1484.95 | 1203.56 |
| Machado | — | — | 2416.33 | 2266.80 |

Normalized MSE on known conditions:

```text
Pointwise  0.00007703
Bilinear   0.00009146
Linear     0.00036569
```

Observations:

- Bilinear model: lowest raw LMS and projected RGB RMSE
- Pointwise model: lowest normalized MSE
- Exact zero learned residual at severity 0 for all models
- Good generalization to unseen intermediate severities
- Machado: projected appearance baseline only
- No claim of clinical or perceptual superiority

Raw RMSE values depend on the ICVL sensor scale and should be interpreted only within this dataset.

Example on a held-out color-checker patch:

![Bilinear CVD simulation and LMS error maps](figures/simulation_bilinear.png)

The three images in the first row are display projections. The error maps in the second row remain in LMS response space and share one color scale.

Same patch and condition: [pointwise figure](figures/simulation_pointwise.png), [linear figure](figures/simulation_linear.png).

## Limitations

- Simplified shifted-fundamentals target
- No explicit opponent-color processing
- No separate fixed illuminant
- Fixed CIE 2-degree observer
- Approximate LMS-to-XYZ display projection
- Information loss and possible metamerism in the XYZ input
- Deterministic but non-balanced selection of 60 scenes
- Single dataset, split, and training seed
- No human or clinical validation
- Machado and LMS targets represent different quantities

## Structure

```text
src/config.py          paths and constants
src/data_types.py      scientific data containers
src/physiology.py      CIE curves and shifted fundamentals
src/simulator.py       spectral integration
src/color_spaces.py    display-only color conversions
src/machado.py         Machado RGB baseline
src/dataset.py         samples and scene-level splits
src/models.py          residual models
scripts/               data preparation and normalization
train.py               training
evaluate.py            metrics and diagnostic figure
figures/               selected report-ready figures
```

## Step 2: compensation

Research question: can a condition-aware image transformation improve visual discriminability under the frozen CVD simulator, while preserving the original appearance and remaining valid across unseen severities?

```text
linear RGB X -> compensation model -> X_comp = X + |s| G(X, s)
X_comp clipped to [0, 1] (what a screen shows) -> frozen bilinear simulator (s) -> LMS -> XYZ -> CIELAB
X -> frozen simulator (s = 0) -> normal-vision reference
```

`X_comp = X` exactly at `s = 0`. Training uses 70 DIV2K photographs with `s` in `{-1, -0.5, 0.5, 1}`. Validation and test contain 15 images each. Severities 0.25 and 0.75 remain unseen during training. sRGB is used only to decode photographs and display results.

```
python -m scripts.download_rgb
python train_compensation.py --model pointwise
python train_compensation.py --model adaptive
python train_compensation.py --model unet
python evaluate_compensation.py
```

Loss, in CIELAB delta-E units: `visibility + 0.1 fidelity + 10 gamut`

- visibility: colour differences of random pixel pairs and neighbouring pixels, compensated CVD view vs normal reference
- fidelity: delta-E between displayed compensated image and original, for a normal observer
- gamut: compensated linear RGB outside `[0, 1]`

Models (all start as identity):

- `pointwise`: per-pixel MLP on (linear RGB, s); same colour -> same output in every image
- `adaptive`: per-pixel MLP + summary of the whole image from a small CNN; consistent colours, no halos
- `unet`: small U-Net; can treat each region differently

```text
src/rgb_simulator.py   linear RGB -> perceived XYZ: bilinear (step 1), Machado, curve matrix
src/rgb_dataset.py     photo crops in linear RGB and image-level split
src/losses.py          visibility, fidelity and gamut losses
src/compensation.py    pointwise, adaptive and U-Net compensation models
train_compensation.py  training through a frozen simulator
evaluate_compensation.py  test metrics and final figure
```

Simulator check on DIV2K validation photos (mean delta-E, display white = 200k radiance units):

| Simulator | s=0 vs input | vs curve matrix, s=+1 | vs curve matrix, s=-1 |
|---|---:|---:|---:|
| Bilinear (step 1) | 1.08 | 6.95 | 13.61 |
| Curve matrix | 0.68 | - | - |

The s = +-1 gap is similar for dark and bright pixels: a modelling difference (shift learned on natural spectra vs fitted on CIE curves), not an offset artifact.

### Compensation results

Held-out DIV2K test set. Lower is better.

| Conditions | Method | Visibility | Fidelity delta-E | Out of gamut |
|---|---|---:|---:|---:|
| Known | Uncorrected | 2.425 | 0.000 | 0.00% |
| Known | Pointwise | 0.975 | 2.884 | 0.64% |
| Known | Adaptive | **0.825** | 3.368 | 0.68% |
| Known | U-Net | 1.244 | **2.038** | 0.50% |
| Unseen | Uncorrected | 1.473 | 0.000 | 0.00% |
| Unseen | Pointwise | 0.672 | 1.929 | 0.54% |
| Unseen | Adaptive | **0.523** | 2.321 | 0.78% |
| Unseen | U-Net | 0.844 | **1.365** | 0.46% |

Adaptive recovers the most visibility. U-Net preserves the original appearance best. Pointwise gives a simple intermediate compromise. All models remain the exact identity at zero severity.

The displayed CVD images are RGB projections, not the scientific LMS representation. Difference maps show delta-E 76 between uncorrected and compensated CVD projections and are clipped at their shared 95th percentile for readability.

Dark pixels show larger projected delta-E despite smaller linear-RGB corrections: correlation between luminance and projected delta-E is -0.498 for deutan severity 1. This indicates amplification in the simulator-to-XYZ-to-CIELAB evaluation chain near black, not stronger intervention by the compensation model.

Compensation limitations: empirical display-white scaling, delta-E 76 objective, 100 RGB photographs, one split and seed, no human validation.
