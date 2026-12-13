# %% [markdown]
# # Vessel noise: two training runs in parallel on Kaggle "GPU T4 x2"
#
# Each run is the unchanged single-GPU script `vessel_noise_kaggle.py` (add it to the input dataset) in its own
# process, pinned to one GPU with `CUDA_VISIBLE_DEVICES`, with its own working folder. When both finish, the two
# submissions are averaged into `/kaggle/working/submission.csv` (ensemble); each run's own files stay in
# `/kaggle/working/run0` and `/kaggle/working/run1`.
#
# Edit `COMMON` / `RUNS` below. Everything else needs no change.

# %%
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get('LAUNCH_ROOT', '/kaggle/working')
SCRIPT = os.environ.get('LAUNCH_SCRIPT') or (sorted(glob.glob('/kaggle/input/**/vessel_noise_kaggle.py', recursive=True)) or [None])[0]
assert SCRIPT, 'vessel_noise_kaggle.py not found: add it (from D:/Zindi/kaggle_upload) to the input dataset'
try:
    NGPU = len([l for l in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines() if l.strip()])
except FileNotFoundError:
    NGPU = int(os.environ.get('LAUNCH_NGPU', '1'))
print('script:', SCRIPT, '| GPUs:', NGPU)

COMMON = dict(N_MODELS=1, STEPS=300000, BATCH=1024, LR=3e-4, WARMUP=2000, D_MODEL=320, HEADS=8, FF=1280,
              SIM_PRESET='sim13+gen1', SPLITS=['all'], VAL_SPLIT='seen', AUX_D=0.5, TIME_BUDGET_H=10.3,
              VAL_PRESET2='sim13+sim17+sim18')
# gen1: GENERIC world (all 487 vessel clips, all background recordings, broad priors), trained FROM SCRATCH as an
# independent model family (no INIT_WEIGHTS).  Step caps from the measured speed on T4 x2 (12 layers ~0.23 s/step,
# 16 layers ~0.30 s/step incl. evals); TIME_BUDGET_H re-checks the budget at every evaluation
RUNS = [dict(COMMON, SEED=61, LAYERS=12, STEPS=150000),                 # GPU 0
        dict(COMMON, SEED=62, LAYERS=16, STEPS=115000, LR=2.5e-4)]      # GPU 1
if os.environ.get('LAUNCH_TEST'):              # local smoke test only
    RUNS = [dict(r, **json.loads(os.environ['LAUNCH_TEST'])) for r in RUNS]
RUNS = RUNS[:max(1, NGPU)]

# %%
procs = []
for gpu, cfg in enumerate(RUNS):
    work = f'{ROOT}/run{gpu}'
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VESSEL_CFG=json.dumps(cfg), VESSEL_WORK=work,
               VESSEL_TMP=os.path.join(os.environ.get('LAUNCH_TMP', '/tmp'), f'vessel{gpu}'))
    log = open(os.path.join(work, 'log.txt'), 'w')
    procs.append((subprocess.Popen([sys.executable, '-u', SCRIPT], env=env, stdout=log, stderr=subprocess.STDOUT), log))
    print('started run', gpu, json.dumps(cfg))
    time.sleep(int(os.environ.get('LAUNCH_STAGGER', '60')))  # stagger the data preparation of the two runs

t0 = time.time()
while any(p.poll() is None for p, _ in procs):
    time.sleep(int(os.environ.get('LAUNCH_POLL', '900')))
    for gpu in range(len(procs)):
        lines = open(f'{ROOT}/run{gpu}/log.txt', errors='replace').read().splitlines()
        print(f'[{(time.time() - t0) / 3600:.1f} h] run{gpu}:', lines[-1] if lines else '(no output yet)', flush=True)

# %%
for gpu, (p, log) in enumerate(procs):
    log.close()
    print(f'===== run{gpu} exit code {p.returncode}; last lines of its log:')
    print('\n'.join(open(f'{ROOT}/run{gpu}/log.txt', errors='replace').read().splitlines()[-22:]))

subs = [pd.read_csv(f'{ROOT}/run{g}/submission.csv', dtype={'ID': str}) for g in range(len(procs))
        if os.path.exists(f'{ROOT}/run{g}/submission.csv')]
assert subs, 'no run produced a submission'
ens = subs[0].copy()
for c in ('share_added_vessel', 'score_added_vessel'):
    ens[c] = np.mean([s_.set_index('ID').loc[ens['ID'], c].to_numpy() for s_ in subs], axis=0)
if len(subs) > 1:
    a, b = subs[0]['share_added_vessel'].to_numpy(), subs[1].set_index('ID').loc[subs[0]['ID'], 'share_added_vessel'].to_numpy()
    print('test RMS difference between the two runs:', np.sqrt(np.mean((a - b) ** 2)).round(4))
ens.to_csv(os.path.join(ROOT, 'submission.csv'), index=False)
print('saved', os.path.join(ROOT, 'submission.csv'), '(average of', len(subs), 'runs)')
print(ens.describe())
