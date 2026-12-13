# Synthetic supervision for controlled vessel additions on real South African backgrounds

Code for the research write-up of team **ygpentingkeisi** in the Zindi *Underwater Vessel Noise Challenge by the French
Embassy in South Africa* (2026). The task: estimate `share_added_vessel`, the energy share of a controlled vessel-passage
addition in a 15-minute × 25-band window of real South African (SA) underwater sound.

The approach trains a **minute-token transformer** on synthetic mixtures (released SA background windows + VTUAD v1.3.2
vessel and ambient excerpts, converted exactly as in the organisers' starter notebook). The model outputs a vessel-energy
fraction for every minute-band cell; the share is their energy-weighted sum, so every prediction comes with an attribution
map. Best public-leaderboard score: 0.99242 (RMSE 0.0076).

The write-up (`writeup/writeup.pdf`) reports held-out-period evaluation on real backgrounds, a received-energy baseline,
block-bootstrap uncertainty, occlusion-based interpretability, controls (real backgrounds without additions, time-reversed
backgrounds) and failures (overlap with ambient, unseen vessels, an unexplained simulation-to-test gap).

## Repository layout

| Path | Content |
|---|---|
| `notebook/vessel_noise_kaggle.py` / `.ipynb` | Full pipeline: SA data loading, VTUAD download + 2-s Hann band conversion, simulator, model, training, test inference. Same code in both files. |
| `notebook/vessel_noise_2gpu.py` / `.ipynb` | Launcher: two training processes in parallel on Kaggle "GPU T4 x2", averaged submission. |
| `tools/vtuad_background_bands.py` | Converts the 16 VTUAD background recordings to the band-power files the notebook reads. |
| `writeup/make_figures.py` | Reproduces all figures and numbers of the write-up (`writeup/figs`, `writeup/numbers.json`). |
| `writeup/holdout_check.py` | Period hold-out check (Table 2): the sim10 model (trained on training periods only), scored on training vs validation periods (`writeup/holdout.json`). |
| `writeup/build_pdf.py` | Builds `writeup/writeup.pdf` from the figures and numbers. |
| `analysis/diagnostics/` | Exploratory diagnostics cited in the write-up (leaderboard fingerprint, injection-recovery, failure modes, time-reversal / frequency-shift tests, group probes). They use absolute paths (`D:/Zindi/...`) and helper libraries in the same folder; adapt paths before use. |
| `writeup/writeup.pdf`, `figs/`, `*.json` | The write-up and the exact figures and numbers it reports. |

Trained weights are attached to the GitHub release `v1.0`: the final models (`model_seed48_sim18.zip` = 16 layers,
`model_seed49_sim18.zip` = 20 layers; PyTorch state dicts despite the extension) and the sim10 model used for the period
hold-out check (`model_seed42_sim10.zip`, 8 layers).

## Data access (not redistributed here)

* **SA backgrounds** — `South_African_Real_Acoustics.zip` and `Test.csv` from the challenge Data tab, under the challenge
  data-use terms. Not included in this repository.
* **VTUAD v1.3.2** — Zenodo record 23037895, doi:10.5281/zenodo.23037895, CC BY 4.0; upstream data Ocean Networks
  Canada hydrophones, AIS-labelled. Files used: `vtuad_strict_wav_vessel.zip` (three byte-split parts, 487 vessel-labelled
  clips used as vessels) and `vtuad_strict_wav_background.zip` (16 recordings, used as uncounted ambient additions), plus
  `registry_anonymized.csv`. Both are converted with the starter notebook's method: non-overlapping 2-s segments, mean
  removed, Hann one-sided periodogram, sum over each deci-decade band, linear averaging; no absolute calibration.
  * Vessel archive: the notebook downloads and converts it itself when `vtuad_bands/` is not provided.
  * Background recordings: convert them once with `python tools/vtuad_background_bands.py --zip vtuad_strict_wav_background.zip
    --registry registry_anonymized.csv --out vtuad_bands` (download commands in the script header) and add `vtuad_bands/` to
    the notebook inputs. The output is bit-identical to the files used for training (checked for all 16 recordings).
  * The final models use subsets: vessels `SIM['ref_pool']` (22 vessels, 23 clips) and ambient recordings `SIM['d_pool']`
    (9 recordings); the clip numbers are in the notebook's simulator presets. No VTUAD file is redistributed here.

## Reproducing

Environment used: Python 3.11, torch 2.11 (CUDA on Kaggle T4; CPU locally), numpy 1.26, pandas 2.3, scipy 1.17,
pyarrow 18, matplotlib 3.10, scikit-learn 1.8, reportlab 4.4, Pillow 12 (`pip install -r requirements.txt`).

**Training / inference (Kaggle).** Create a Kaggle dataset with `vessel_noise_kaggle.py`, `South_African_Real_Acoustics.zip`,
`Test.csv`, optionally `vtuad_bands/` and the warm-start weights; open `notebook/vessel_noise_2gpu.ipynb`, accelerator
"GPU T4 x2", Internet on (only needed for the VTUAD download), run all. Settings are in `COMMON`/`RUNS` (launcher) and `CFG`
(notebook); `SIM_PRESET` selects the simulator configuration (final model: `sim13+sim17+sim18`; generic world: `sim13+gen1`).
One stage takes about 10.3 h on two T4s; the final models were warm-started stage by stage (sim6 → … → sim18), with extra
transformer layers identity-initialised when the depth grew. Output: `submission.csv`, `run*/model_seed*.pt`, logs.

**Single process / local.** `python notebook/vessel_noise_kaggle.py` with environment variables `VESSEL_CFG` (JSON overrides
of `CFG`), `VESSEL_IN` (input folder), `VESSEL_WORK`, `VESSEL_TMP`. `VESSEL_QUICK=1` runs a tiny smoke test.

**Figures of the write-up.** Download the release weights into `weights/`, set `VESSEL_IN` to the folder with the SA data
(and optionally `vtuad_bands/`), then run `python writeup/make_figures.py` (CPU, about 20 minutes),
`python writeup/holdout_check.py` and `python writeup/build_pdf.py`.

**Seeds and determinism.** All generators are seeded (`SEED`, simulator generators, validation seed 12345). GPU kernels are not
bit-deterministic; repeated inference differs by less than 0.002 in predicted share.

**Cost.** Model sizes about 20 M (16 layers) and 25 M (20 layers) parameters; inference on the 1,500 test windows takes a few
seconds on a CPU, peak memory below 3 GB.

## Disclosure

Several simulator settings were chosen by analysing the unlabelled `Test.csv` inputs and the public leaderboard (vessel and
ambient clip subsets, channel widths, strength prior, addition structure, recorder mix and gap rates, and leaderboard-based
rescaling of some submissions). They are listed in Section 2.3 of the write-up, and their effect and cost are quantified there.

## Licence

Code: MIT (see `LICENSE`). VTUAD-derived material keeps its CC BY 4.0 attribution; SA data remain under the challenge terms.
