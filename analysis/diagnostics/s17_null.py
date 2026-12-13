A1b = "            c = torch.where(self.U(n, g) < SIM['p_pool'], cp.clamp(max=len(length) - 1), c)\n"
H1 = "        if which == 'v' and getattr(self, '_vclip', None) is None:\n            self._vclip = c.clone()\n"
A2 = '        Bdb = self.G[self.starts[k][:, None] + self.ar]  # (n,15,25)\n'
H2 = '        self._bk = k.clone()\n'
LIB = 'import os, sys, json, glob\nos.environ[\'VESSEL_CFG\'] = json.dumps({"SIM_PRESET": "sim13+sim15", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8, "FF": 1280, "AUX_D": 0.5})\nimport torch, numpy as np, pandas as pd\nsrc = open(\'D:/Zindi/kaggle_pack/vessel_noise_kaggle.py\', encoding=\'utf-8\').read()\nassert src.count(A1b) == 1 and src.count(A2) == 1\nsrc = src.replace(A1b, A1b + H1).replace(A2, A2 + H2)\nexec(compile(src.split(\'# %% [markdown]\\n# ## 5.\')[0], \'nb\', \'exec\'))\ntorch.set_num_threads(8)\ndef load(path, layers, aux=0.5):\n    CFG[\'LAYERS\'] = layers; CFG[\'AUX_D\'] = aux\n    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location=\'cpu\')); n_.eval()\n    return n_\nN16 = load(\'D:/Zindi/submissions/model_seed42_sim15_L16.zip\', 16)\nN20 = load(\'D:/Zindi/submissions/model_seed43_sim15_L20.zip\', 20)\nN13 = load(\'D:/Zindi/submissions/model_seed42_sim13.zip\', 12)\ndef fw(X, nets, bs=500, aux=False):\n    out = []\n    for i in range(0, len(X), bs):\n        x, m, w = featurize(X[i:i + bs])\n        with torch.no_grad():\n            r = [n_(x, m, aux=True) for n_ in nets]\n            f = torch.stack([torch.sigmoid(q[0]) for q in r]).mean(0)\n            fd = torch.stack([torch.sigmoid(q[2]) for q in r]).mean(0) if aux else torch.zeros_like(f)\n        out.append(((f * w).sum((1, 2)), f, w, fd))\n    return tuple(torch.cat([o[k] for o in out]).numpy() for k in range(4))\nt = pd.read_csv(\'D:/Zindi/Test.csv\', dtype={\'ID\': str})\nXt = torch.tensor(t.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 15, 25))\nBASE = dict(SIM)\ndef world(upd, n=3000, seed=77, split=\'seen\', preset=None):\n    SIM.clear(); SIM.update(_SIM_BASE)\n    if preset:\n        for nm_ in preset.split(\'+\'): SIM.update(SIM_PRESETS[nm_])\n    else:\n        SIM.update(BASE)\n    SIM.update(upd)\n    sim = Simulator(split, DEV); g = torch.Generator(); g.manual_seed(seed)\n    X, y, _ = sim.batch(n, g)\n    out = (X, y.numpy(), sim.last_frac_d)\n    SIM.clear(); SIM.update(BASE)\n    return out\n'

exec(LIB.split("N16 = load")[0])
def load(path, layers, aux=0.5):
    CFG['LAYERS'] = layers; CFG['AUX_D'] = aux
    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location='cpu')); n_.eval(); return n_
exec(LIB.split("N13 = load(")[1].split("\n", 1)[1].split("BASE = dict(SIM)")[0])
Sd = 'D:/Zindi/submissions'
def ld(path, opts):
    for L_, a_ in opts:
        try: return load(path, L_, a_)
        except Exception: pass
    raise RuntimeError(path)
M = {'sim9': [ld(f'{Sd}/model_seed42_sim9.zip', [(8, 0.0)])],
     'sim10': [ld(f'{Sd}/model_seed42_sim10.zip', [(8, 0.0), (8, 0.5)])],
     'sim11': [ld(f'{Sd}/model_seed42_sim11.zip', [(8, 0.0), (8, 0.5)]), ld(f'{Sd}/model_seed43_sim11.zip', [(8, 0.0), (8, 0.5)])],
     'sim12': [ld(f'{Sd}/model_seed42_sim12.zip', [(8, 0.0), (8, 0.5)]), ld(f'{Sd}/model_seed43_sim12.zip', [(8, 0.0), (8, 0.5)])],
     'sim13': [ld(f'{Sd}/model_seed42_sim13.zip', [(12, 0.5)])],
     'sim15': [ld(f'{Sd}/model_seed42_sim15_L16.zip', [(16, 0.5)]), ld(f'{Sd}/model_seed43_sim15_L20.zip', [(20, 0.5)])],
     'sim16': [ld(f'{Sd}/model_seed44_sim16_L16.zip', [(16, 0.5)]), ld(f'{Sd}/model_seed45_sim16_L20.zip', [(20, 0.5)])]}
PUB = {'sim9': 0.9877, 'sim10': 0.9885, 'sim11': 0.9903, 'sim12': 0.99048, 'sim13': 0.9916, 'sim15': 0.99202, 'sim16': 0.9919}
def pred(nets, X):
    out = []
    for n_ in nets:
        CFG['AUX_D'] = 0.5 if getattr(n_, 'cell_d', None) is not None else 0.0
        out.append(fw(X, [n_])[0])
    return np.clip(np.mean(out, 0), 0, 1)
SIM.clear(); SIM.update(_SIM_BASE)
for nm_ in ('sim13', 'sim15'): SIM.update(SIM_PRESETS[nm_])
sim = Simulator('all', DEV); g = torch.Generator(); g.manual_seed(13100)
X, y, frac = sim.batch(16000, g); y = y.numpy(); fd = sim.last_frac_d.numpy(); fr = frac.numpy()
vclip = np.array(CLIP_NUM)[sim._vclip.numpy()]
gid = GID_np[np.searchsorted(S_np, sim.starts[sim._bk].numpy())]
Xn = X.numpy().astype(np.float64); Mlin = np.where(np.isfinite(Xn), 10 ** (np.nan_to_num(Xn) / 10), 0)
Vm = (fr * Mlin).sum(2); Dm = (fd * Mlin).sum(2)
masked = np.where(y > 0, (Vm * (Dm > Vm)).sum(1) / np.maximum(Vm.sum(1), 1e-30), 0)   # vessel energy in ambient-dominated minutes
P = {k: pred(v, X) for k, v in M.items()}
np.savez('D:/Zindi/work/s17_world15.npz', y=y, vclip=vclip, gid=gid, masked=masked, **{f'p_{k}': v for k, v in P.items()})
K_ = list(PUB); W = np.array([np.mean((P[k] - y) ** 2) for k in K_]); pub = np.array([(1 - PUB[k]) ** 2 for k in K_])
print('world RMSE: ' + '  '.join(f'{k} {np.sqrt(w):.5f}' for k, w in zip(K_, W)))
a_, b_ = np.polyfit(W, pub, 1); print(f'fit on this sample: public = {a_:.2f} x world + {b_:.2e}')
# null distribution of (K, a*) over 450-window subsets with 300 positives / 150 negatives
pos, neg = np.where(y > 0)[0], np.where(y == 0)[0]
E2 = np.stack([(P[k] - y) ** 2 for k in K_]); p16 = P['sim16']
rs = np.random.default_rng(0); Ks, As = [], []
for _ in range(20000):
    s = np.concatenate([rs.choice(pos, 300, replace=False), rs.choice(neg, 150, replace=False)])
    m = E2[:, s].mean(1); aa, bb = np.polyfit(W, m, 1)
    Ks.append(np.mean(m - W)); As.append(np.sum(p16[s] * y[s]) / np.sum(p16[s] ** 2))
Ks, As = np.array(Ks), np.array(As)
obsK = np.mean(pub - W)
print(f'observed mean(public - world) over the 7 models = {obsK:.2e}; null 450-subsets: q50 {np.median(Ks):.2e} q95 {np.quantile(Ks, .95):.2e} q99 {np.quantile(Ks, .99):.2e} | P(>= observed) = {np.mean(Ks >= obsK):.4f}')
print(f'null a*: q05/q50/q95 {np.quantile(As, [.05, .5, .95]).round(4)} | P(a* >= 1.0054) = {np.mean(As >= 1.0054):.4f} | joint P = {np.mean((Ks >= obsK) & (As >= 1.0054)):.4f}')
# where do errors common to ALL models come from?  common part = min over models of |e| when all errors share a sign
Emat = np.stack([P[k] - y for k in K_]); same = (np.sign(Emat) == np.sign(Emat[0])).all(0)
common = np.where(same, np.abs(Emat).min(0), 0.0)
tot = np.sum(common ** 2)
print(f'common-error energy (sum of min|e|^2 where all 7 agree in sign) = {tot / len(y):.2e} per window')
for lab, m in (('negatives', y == 0), ('vessel masked by ambient (>50% of its energy)', (y > 0) & (masked > 0.5)),
               ('vessel partly masked (10-50%)', (y > 0) & (masked > 0.1) & (masked <= 0.5)), ('clips 378/497', np.isin(vclip, [378, 497]) & (y > 0)),
               ('St Francis', gid == 11), ('share > 0.5', y > 0.5)):
    print(f'   {lab:45s}: {m.mean() * 100:5.1f}% of windows, {np.sum(common[m] ** 2) / tot * 100:5.1f}% of the common-error energy')
