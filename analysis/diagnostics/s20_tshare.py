# Offline handle on the under-prediction: template-based vessel share of strong blocks (identified pool clip excerpt
# + fitted smooth channel, capped per cell at the observed power) minus the sim17 prediction, test vs simulation
# (sim17 natural world, same estimator, same model).  Broken down by recorder group, clip and ambient overlap.
import os, json
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim17", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8, "FF": 1280, "AUX_D": 0.5})
import torch
import sys
sys.path.insert(0, 'D:/Zindi/work')
exec(open('D:/Zindi/work/s13_chan_lib.py', encoding='utf-8').read())
src = open('D:/Zindi/kaggle_pack/vessel_noise_kaggle.py', encoding='utf-8').read()
A1 = "            c = torch.where(self.U(n, g) < SIM['p_pool'], cp.clamp(max=len(length) - 1), c)\n"
A2 = "        Bdb = self.G[self.starts[k][:, None] + self.ar]  # (n,15,25)\n"
assert src.count(A1) == 1 and src.count(A2) == 1
src = src.replace(A1, A1 + "            if hard_ok:\n                self._vclip = c.clone()\n").replace(A2, A2 + "        self._bk = k.clone()\n")
exec(compile(src.split('# %% [markdown]\n# ## 5.')[0], 'nb', 'exec'))
torch.set_num_threads(8)
def load(path, layers, aux=0.5):
    CFG['LAYERS'] = layers; CFG['AUX_D'] = aux
    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location='cpu')); n_.eval(); return n_
NETS = [load('D:/Zindi/submissions/model_seed46_sim17_L16.zip', 16), load('D:/Zindi/submissions/model_seed47_sim17_L20.zip', 20)]
def fw(X, bs=500):
    P, AMB = [], []
    for i in range(0, len(X), bs):
        x, m, w = featurize(X[i:i + bs])
        with torch.no_grad():
            r = [n_(x, m, aux=True) for n_ in NETS]
            f = torch.stack([torch.sigmoid(q[0]) for q in r]).mean(0); fd = torch.stack([torch.sigmoid(q[2]) for q in r]).mean(0)
        P.append((f * w).sum((1, 2))); AMB.append((fd * w).sum(2))
    return torch.cat(P).numpy(), torch.cat(AMB).numpy()
VNUM = [int(c[0].split('__')[0].split('_')[1]) for c in vclips]
def tshare(A):
    r = ident_ch(A, VB, min_peak=10.0)
    if r is None or r['res'] > 1.3:
        return None
    obs = np.isfinite(A).all(1); L = np.where(obs[:, None], 10 ** (np.nan_to_num(A) / 10), 0.0)
    k, ci, a0, f = r['k'], r['clip'], r['a'], r['f']; am = a0 + 30 * (1 - f)
    pred = np.stack([VB.seg(ci, a0, am) / 30, VB.seg(ci, am, am + 30) / 30, VB.seg(ci, am + 30, a0 + 60) / 30])
    gain = 10 ** ((LO @ r['c']) / 10)
    V = np.minimum(pred * gain[None, :], L[k - 1:k + 2]) * obs[k - 1:k + 2, None]
    return V.sum() / L.sum(), VNUM[ci], k, r['res']
def run(X, p, amb, gid, extra=None):
    rows = []
    Xn = X.numpy().astype(np.float64) if torch.is_tensor(X) else X
    for i in np.where(p > 0.2)[0]:
        o = tshare(Xn[i])
        if o is None:
            continue
        ts, clip, k, res = o
        ov = amb[i, max(0, k - 1):k + 2].sum()
        rows.append(dict(i=int(i), gid=int(gid[i]), p=p[i], ts=ts, clip=clip, res=res, amb_in=ov, y=(extra[i] if extra is not None else np.nan)))
    return pd.DataFrame(rows)
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Xt = torch.tensor(t.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 15, 25))
gt = np.load('D:/Zindi/work/s11_test_site_proba.npy').argmax(1)
pt, ambt = fw(Xt)
Tt = run(Xt, pt, ambt, gt)
sim = Simulator('all', DEV); sim.hard = False
g = torch.Generator(); g.manual_seed(17100)
X, y, _ = sim.batch(9000, g)
gs = sim.gid_s[sim._bk].numpy()
ps, ambs = fw(X)
Ts = run(X, ps, ambs, gs, extra=y.numpy())
Tt.to_csv('D:/Zindi/work/s20_tshare_test.csv', index=False); Ts.to_csv('D:/Zindi/work/s20_tshare_sim.csv', index=False)
grp = lambda g_: np.where(g_ == 11, 'StFrancis', 'nonSF')
print(f'identified strong vessel blocks: test {len(Tt)}, sim {len(Ts)} | sim: template share - truth median {np.median(Ts.ts - Ts.y):+.4f}, '
      f'prediction - truth median {np.median(Ts.p - Ts.y):+.4f}')
def stat(d):
    v = (d.ts - d.p).to_numpy()
    return np.median(v), np.mean(v), v.std() / np.sqrt(max(len(v), 1)), len(v)
for lab, ft, fs in (('all', Tt.index >= 0, Ts.index >= 0), ('St Francis', grp(Tt.gid) == 'StFrancis', grp(Ts.gid) == 'StFrancis'),
                    ('non-SF', grp(Tt.gid) == 'nonSF', grp(Ts.gid) == 'nonSF'),
                    ('non-SF, ambient in block > 0.01', (grp(Tt.gid) == 'nonSF') & (Tt.amb_in > 0.01), (grp(Ts.gid) == 'nonSF') & (Ts.amb_in > 0.01)),
                    ('non-SF, p > 0.5', (grp(Tt.gid) == 'nonSF') & (Tt.p > 0.5), (grp(Ts.gid) == 'nonSF') & (Ts.p > 0.5))):
    a, b = stat(Tt[ft]), stat(Ts[fs])
    print(f'{lab:32s}: (template share - prediction) test median {a[0]:+.4f} mean {a[1]:+.4f}+-{a[2]:.4f} (n {a[3]}) | sim median {b[0]:+.4f} '
          f'mean {b[1]:+.4f}+-{b[2]:.4f} (n {b[3]}) | test - sim mean {a[1] - b[1]:+.4f} (z {(a[1] - b[1]) / np.hypot(a[2], b[2]):+.1f})')
print('per clip (test - sim mean of template share - prediction), clips with >= 3 test blocks:')
for cl in sorted(set(Tt.clip)):
    a, b = Tt[Tt.clip == cl], Ts[Ts.clip == cl]
    if len(a) >= 3 and len(b) >= 5:
        da, db = (a.ts - a.p).to_numpy(), (b.ts - b.p).to_numpy()
        print(f'  clip {cl:4d}: n test {len(a):2d} sim {len(b):3d} | test {da.mean():+.4f} sim {db.mean():+.4f} | diff {da.mean() - db.mean():+.4f} '
              f'(z {(da.mean() - db.mean()) / np.hypot(da.std() / np.sqrt(len(da)), db.std() / np.sqrt(len(db))):+.1f})')
