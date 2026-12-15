# Solution documentation: ygpentingkeisi, Underwater Vessel Noise Challenge (private rank 6)

Selected submission: `submission_sim18.csv` (ID gD6sqw2E, public 0.992418013).

## 1. Overview
- **Task:** predict `share_added_vessel`, the energy share of an added vessel passage in each 15-minute × 25-band test window.
- **Supervision:** no labelled windows exist, so training windows are generated on the fly on the GPU. Each one is a released
  South African (SA) background window plus VTUAD v1.3.2 vessel and ambient excerpts, converted to band power exactly as in the
  starter notebook. The label is computed with the challenge definition.
- **Model:** a minute-token transformer (custom PyTorch, pre-LN encoder, width 320, 8 heads) predicts the vessel-energy
  fraction of every minute-band cell. The share is the energy-weighted sum of these fractions.
- **Final submission:** the average of a 16-layer model (20.0 M parameters, seed 48) and a 20-layer model (24.9 M, seed 49).
- **Pretrained models:** none. **Thresholds or rounding:** none, apart from clamping to [0, 1].
- More detail, evaluation and limitations: `writeup/writeup.pdf`.

## 2. Files
| File | Purpose |
|---|---|
| `predict_sim18.py` | **Reproduces the submission** from the trained weights (inference only). |
| `notebook/vessel_noise_kaggle.py` / `.ipynb` | Full pipeline: data preparation, VTUAD conversion, simulator, model, training, inference. |
| `notebook/vessel_noise_2gpu.py` / `.ipynb` | Kaggle launcher that trains the two models in parallel on "GPU T4 x2" and averages them. |
| `tools/vtuad_background_bands.py` | Converts the 16 VTUAD background recordings to the band files the notebook reads. |
| `weights/model_seed48_sim18.zip`, `weights/model_seed49_sim18.zip` | Final weights. They are PyTorch state dicts; `.zip` is torch's own format. Also in GitHub release v1.0. |
| `requirements.txt` | Library versions. |

## 3. Environment
- **Training:** Kaggle notebook, accelerator "GPU T4 x2" (2× NVIDIA Tesla T4, 16 GB), Python 3.11, torch with CUDA.
- **Local inference check:** Windows 11, CPU, Python 3.11.5, torch 2.11.0, numpy 1.26.4, pandas 2.3.3, scipy 1.17.1,
  pyarrow 18.1.0.

## 4. Data
- **Challenge data:** `Test.csv`, `sample_submission.csv` and `South_African_Real_Acoustics.zip` from the Data tab.
- **External data:** VTUAD v1.3.2, https://doi.org/10.5281/zenodo.23037895, CC BY 4.0. Files used:
  - `vtuad_strict_wav_vessel.zip` (3 parts)
  - `vtuad_strict_wav_background.zip`
  - `registry_anonymized.csv`
- **Band files:** `vtuad_bands/` holds 2-second band power per clip.
  - The notebook builds the vessel files from Zenodo itself.
  - The background files come from `tools/vtuad_background_bands.py`. Its output is bit-identical to the training files.
- **How the test inputs are used:** for inference only. Note: some simulator settings, such as the vessel/ambient clip
  subsets and the prior widths, were chosen by analysing the unlabelled test inputs and leaderboard feedback. This is
  disclosed in Section 2.3 of the write-up.

## 5. How to reproduce the submission (inference, a few minutes on CPU)
```
pip install -r requirements.txt
# VESSEL_IN = folder with Test.csv, sample_submission.csv, South_African_Real_Acoustics.zip and vtuad_bands/
# weights/  = model_seed48_sim18.zip, model_seed49_sim18.zip
VESSEL_IN=/path/to/inputs REFERENCE_CSV=submission_sim18.csv python predict_sim18.py
```
- **Output:** `submission_sim18_reproduced.csv`.
- **Check:** RMS difference to the submitted file is 5.5e-5. The difference comes from floating-point kernel
  nondeterminism, so it is not bit-exact.

## 6. How to retrain
1. Put `vessel_noise_kaggle.py`, the challenge files, `vtuad_bands/` and the previous stage's weights in a Kaggle dataset.
2. Run `notebook/vessel_noise_2gpu.ipynb` on "GPU T4 x2". Final stage settings:
   - `SIM_PRESET='sim13+sim17+sim18'`, `SPLITS=['all']`, `VAL_SPLIT='seen'`, `AUX_D=0.5`
   - LR 1e-4, batch 1024
   - L16 seed 48 initialised from the sim17 L16 weights; L20 seed 49 initialised from the sim17 L20 weights
   - `TIME_BUDGET_H` 10.3
3. The weights were warm-started stage by stage (sim6 → sim7 → … → sim17 → sim18, about 5–11 h each). When the depth grew,
   the extra layers were identity-initialised. A full retrain from scratch is therefore about 100 GPU-hours.
4. Seeds are fixed, but GPU training is not bit-deterministic, so retrained weights give slightly different predictions.

## 7. Runtime
| Step | Time |
|---|---|
| Data preparation | About 2 min (SA grid + band files) |
| Final training stage | About 10.3 h on 2× T4 (two models in parallel) |
| Inference | Under 1 min for 1,500 windows; peak memory below 3 GB |
