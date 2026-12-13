"""Genuine period hold-out check.

The sim10 model was trained on the 'bgtrain' split only (background periods outside the validation blocks; confirmed in the
run logs of sim10 and of its warm start sim9), so the validation periods are unseen for it. In its own simulator world
(preset 'sim10'), with fixed seeds: its error on new windows from SEEN (training) periods versus UNSEEN (validation) periods,
with a block bootstrap over recorder x ~3-day clusters. The final sim18 models (trained on all periods, so both are seen)
are scored the same way in their own world for reference.
Output: writeup/holdout.json
"""
import os, json
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim17+sim18", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8, "FF": 1280, "AUX_D": 0.5})
import torch
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.environ.get('VESSEL_NOTEBOOK', os.path.join(ROOT, '..', 'notebook', 'vessel_noise_kaggle.py'))
SUB = os.environ.get('WEIGHTS_DIR', os.path.join(ROOT, '..', 'weights'))
src = open(NB_PATH, encoding='utf-8').read()
A2 = "        Bdb = self.G[self.starts[k][:, None] + self.ar]  # (n,15,25)\n"
src = src.replace(A2, A2 + "        self._bk = k.clone()\n")
exec(compile(src.split('# %% [markdown]\n# ## 5.')[0], 'nb', 'exec'))
torch.set_num_threads(int(os.environ.get('NTHREADS', '6')))


def load(path):
    sd = torch.load(path, map_location='cpu')
    CFG['LAYERS'] = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})
    CFG['AUX_D'] = 0.5 if 'cell_d.weight' in sd else 0.0
    n_ = make_net(); n_.load_state_dict(sd); n_.eval(); return n_


def run(X, nets, bs=500):
    P = []
    for i in range(0, len(X), bs):
        x, m, w = featurize(X[i:i + bs])
        with torch.no_grad():
            f = torch.stack([torch.sigmoid(n_(x, m)[0]) for n_ in nets]).mean(0)
        P.append((f * w).sum((1, 2)))
    return torch.cat(P).numpy()


def world(split, seed, n=8000):
    s = Simulator(split, DEV); s.hard = False
    g = torch.Generator(); g.manual_seed(seed)
    X, y, _ = s.batch(n, g)
    gid = s.gid_s[s._bk].numpy(); st = s.starts[s._bk].numpy()
    return X, y.numpy(), gid * 10 ** 7 + st // (3 * 1440)


def boot_diff(e1, c1, e2, c2, nb=1000, seed=0):
    rs = np.random.default_rng(seed)
    def groups(c):
        u, inv = np.unique(c, return_inverse=True); return [np.where(inv == k)[0] for k in range(len(u))]
    g1, g2 = groups(c1), groups(c2); out = []
    for _ in range(nb):
        a = np.concatenate([g1[k] for k in rs.integers(0, len(g1), len(g1))])
        b = np.concatenate([g2[k] for k in rs.integers(0, len(g2), len(g2))])
        out.append(np.sqrt(np.mean(e2[b] ** 2)) - np.sqrt(np.mean(e1[a] ** 2)))
    return np.quantile(out, [0.05, 0.95]).tolist()


def set_world(preset):
    SIM.clear(); SIM.update(_SIM_BASE)
    for name_ in preset.split('+'):
        SIM.update(SIM_PRESETS[name_])


out = {}
for name, preset, files in (('sim10 (trained on training periods only)', 'sim10', ['model_seed42_sim10.zip']),
                            ('sim18 (final, trained on all periods)', 'sim13+sim17+sim18', ['model_seed48_sim18.zip', 'model_seed49_sim18.zip'])):
    set_world(preset)
    Xs, ys, cs = world('bgtrain', 41000)   # training periods
    Xu, yu, cu = world('seen', 41001)      # validation periods
    nets = [load(os.path.join(SUB, f)) for f in files]
    es, eu = run(Xs, nets) - ys, run(Xu, nets) - yu
    out[name] = dict(rmse_seen_periods=float(np.sqrt(np.mean(es ** 2))), rmse_unseen_periods=float(np.sqrt(np.mean(eu ** 2))),
                     diff_ci90=boot_diff(es, cs, eu, cu), n_seen=int(len(ys)), n_unseen=int(len(yu)),
                     clusters_seen=int(len(np.unique(cs))), clusters_unseen=int(len(np.unique(cu))))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(os.path.join(ROOT, 'holdout.json'), 'w'), indent=1)
