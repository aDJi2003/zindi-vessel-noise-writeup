"""Reproduce the selected leaderboard submission (submission_sim18.csv, ID gD6sqw2E) from the trained weights.

usage:
  set VESSEL_IN to a folder with Test.csv, sample_submission.csv, South_African_Real_Acoustics.zip and vtuad_bands/
  put model_seed48_sim18.zip and model_seed49_sim18.zip (GitHub release v1.0) in weights/
  python predict_sim18.py            -> submission_sim18_reproduced.csv
Runs on CPU in a few minutes (most of it loading the data the notebook prepares at import). The same inference code
as section 6 of notebook/vessel_noise_kaggle.py; GPU/CPU kernels are not bit-deterministic, so values agree with the
submitted file to about 1e-4 (measured RMS difference 5.5e-5).
"""
import os, json
os.environ.setdefault('VESSEL_CFG', json.dumps({"SIM_PRESET": "sim13+sim17+sim18", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8,
                                                "FF": 1280, "AUX_D": 0.5}))
import torch
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(ROOT, 'notebook', 'vessel_noise_kaggle.py'), encoding='utf-8').read()
exec(compile(src.split('# %% [markdown]\n# ## 5.')[0], 'notebook', 'exec'))   # data, simulator, model definitions
WDIR = os.environ.get('WEIGHTS_DIR', os.path.join(ROOT, 'weights'))
models = []
for fname, layers in (('model_seed48_sim18.zip', 16), ('model_seed49_sim18.zip', 20)):
    CFG['LAYERS'] = layers
    m_ = make_net().to(DEV)
    m_.load_state_dict(torch.load(os.path.join(WDIR, fname), map_location=DEV)); m_.eval()
    models.append(m_)

test = pd.read_csv((find('Test.csv') + find('test.csv'))[0], dtype={'ID': str})
sample = pd.read_csv((find('sample_submission.csv') + find('SampleSubmission.csv'))[0], dtype={'ID': str})
cols = [c for c in test.columns if c != 'ID']
Xt = torch.tensor(test[cols].to_numpy(np.float32).reshape(-1, NM, NB), device=DEV)
with torch.no_grad():
    preds = [predict_tta(m_, Xt) for m_ in models]
share = torch.stack([p[0] for p in preds]).mean(0).clamp(0, 1).cpu().numpy()
sub = pd.DataFrame({'ID': test['ID'], 'share_added_vessel': share, 'score_added_vessel': share})
sub = sample[['ID']].merge(sub, on='ID', how='left')[['ID', 'share_added_vessel', 'score_added_vessel']]
out = os.path.join(ROOT, 'submission_sim18_reproduced.csv')
sub.to_csv(out, index=False)
print('saved', out)
ref = os.environ.get('REFERENCE_CSV')
if ref and os.path.exists(ref):
    r = pd.read_csv(ref, dtype={'ID': str}).set_index('ID').loc[sub['ID']]
    print('RMS difference to', ref, ':', float(np.sqrt(np.mean((r['share_added_vessel'].to_numpy() - share) ** 2))))
