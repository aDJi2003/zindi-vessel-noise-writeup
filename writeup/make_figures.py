"""Figures and numbers for the research write-up.

Evaluation uses REAL South African background windows from held-out 3-day periods (VAL split 'seen') with
simulated, known VTUAD additions, the final sim18 models, a simple received-energy baseline, block-bootstrap
uncertainty over background periods, occlusion-based interpretability, and failure-mode / control analyses.
Outputs: writeup/figs/*.png and writeup/numbers.json.
"""
import os, json, sys
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim17+sim18", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8, "FF": 1280, "AUX_D": 0.5})
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.environ.get('VESSEL_NOTEBOOK', os.path.join(ROOT, '..', 'notebook', 'vessel_noise_kaggle.py'))
W16 = os.environ.get('W16', os.path.join(ROOT, '..', 'weights', 'model_seed48_sim18.zip'))
W20 = os.environ.get('W20', os.path.join(ROOT, '..', 'weights', 'model_seed49_sim18.zip'))
FIG = os.path.join(ROOT, 'figs'); os.makedirs(FIG, exist_ok=True)
src = open(NB_PATH, encoding='utf-8').read()
A0 = "        L = length[c].float()\n"
A2 = "        Bdb = self.G[self.starts[k][:, None] + self.ar]  # (n,15,25)\n"
src = src.replace(A0, "        if which == 'v' and hard_ok:\n            self._vclip = c.clone()\n" + A0)
src = src.replace(A2, A2 + "        self._bk = k.clone()\n")
exec(compile(src.split('# %% [markdown]\n# ## 5.')[0], 'nb', 'exec'))
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(8)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9})


def load(path, layers):
    CFG['LAYERS'] = layers; CFG['AUX_D'] = 0.5
    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location='cpu')); n_.eval(); return n_


NETS = [load(W16, 16), load(W20, 20)]


def run(X, nets=NETS, occl=None, bs=500):
    P, F, FD = [], [], []
    for i in range(0, len(X), bs):
        x, m, w = featurize(X[i:i + bs])
        if occl is not None:
            x = x.clone(); x[:, :, occl] = 0.0
        with torch.no_grad():
            r = [n_(x, m, aux=True) for n_ in nets]
            f = torch.stack([torch.sigmoid(q[0]) for q in r]).mean(0); fd = torch.stack([torch.sigmoid(q[2]) for q in r]).mean(0)
        P.append((f * w).sum((1, 2))); F.append(f * w); FD.append(fd * w)
    return torch.cat(P).numpy(), torch.cat(F).numpy(), torch.cat(FD).numpy()


def excess_share(X):
    """Received-energy baseline: energy above each band's quiet floor (median of the 8 quietest minutes) / total."""
    X = X.numpy().astype(np.float64); out = np.zeros(len(X))
    for i, A in enumerate(X):
        obs = np.isfinite(A).all(1); L = np.where(obs[:, None], 10 ** (np.nan_to_num(A) / 10), np.nan)
        tot = np.nansum(L); q = np.argsort(np.where(obs, np.nansum(L, 1), np.inf))[:8]
        out[i] = np.nansum(np.clip(L - np.median(L[q], 0)[None, :], 0, None)) / tot
    return out


def boot_rmse(e, cl, nb=500, seed=0):
    """Block bootstrap over background periods (clusters) -> 90% interval of the RMSE."""
    rs = np.random.default_rng(seed); u, inv = np.unique(cl, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(u))]
    out = [np.sqrt(np.mean(e[np.concatenate([idx[k] for k in rs.integers(0, len(u), len(u))])] ** 2)) for _ in range(nb)]
    return np.quantile(out, [0.05, 0.95])


NUM = {}
# ---------------------------------------------------------------- held-out periods: model vs baseline
sim_val = Simulator('seen', DEV); sim_val.hard = False
g = torch.Generator(); g.manual_seed(31000)
Xv, yv, fracv = sim_val.batch(12000, g); yv = yv.numpy()
gidv = sim_val.gid_s[sim_val._bk].numpy(); startv = sim_val.starts[sim_val._bk].numpy()
cluster = gidv * 10 ** 7 + startv // (3 * 1440)          # recorder x ~3-day background block
pv, fv, fdv = run(Xv)
sim_tr = Simulator('bgtrain', DEV); sim_tr.hard = False
g2 = torch.Generator(); g2.manual_seed(31001)
Xt_, yt_, _ = sim_tr.batch(8000, g2); yt_ = yt_.numpy()
bt = excess_share(Xt_); bv = excess_share(Xv)
edges = np.quantile(bt, np.linspace(0, 1, 41)); edges[0], edges[-1] = -1, 2       # baseline calibrated on TRAINING periods
cal = np.array([yt_[(bt >= edges[i]) & (bt < edges[i + 1])].mean() for i in range(40)])
bcal = cal[np.clip(np.searchsorted(edges, bv, side='right') - 1, 0, 39)]
em, eb = pv - yv, bcal - yv
NUM['heldout_n'] = int(len(yv)); NUM['heldout_clusters'] = int(len(np.unique(cluster)))
NUM['model_rmse'] = float(np.sqrt(np.mean(em ** 2))); NUM['model_rmse_ci90'] = boot_rmse(em, cluster).tolist()
NUM['baseline_rmse'] = float(np.sqrt(np.mean(eb ** 2))); NUM['baseline_rmse_ci90'] = boot_rmse(eb, cluster).tolist()
NUM['zero_rmse'] = float(np.sqrt(np.mean(yv ** 2)))
bins = [(-1, 0), (0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.9)]
NUM['by_share'] = []
for lo, hi in bins:
    m = (yv > lo) & (yv <= hi)
    NUM['by_share'].append(dict(bin=f'({lo},{hi}]', n=int(m.sum()), model=float(np.sqrt(np.mean(em[m] ** 2))), baseline=float(np.sqrt(np.mean(eb[m] ** 2))),
                                bias=float(em[m].mean())))
# recorder groups = (site, recorder) pairs sorted as in build_grid (see data/recorders.csv)
names = {0: 'Richards Bay 2017-19', 1: 'Richards Bay 2020-21', 2: 'Richards Bay 2022-24', 3: 'Durban 2025', 4: 'Cape Recife 2024',
         5: 'Bird Island 2022', 6: 'Bird Island 2024', 7: 'St Croix 2023-24 (a)', 8: 'St Croix 2022-24 (b)', 9: 'St Croix 2024-25 (c)',
         10: 'Riy Banks 2024', 11: 'St Francis 2015-18', 12: 'Fish Hoek 2016-18', 13: 'Fish Hoek 2021', 14: 'Sea Point 2018',
         15: 'Saldanha Bay 2022', 16: 'Saldanha Bay 2023'}
NUM['by_recorder'] = []
for q in sorted(set(gidv)):
    m = gidv == q
    if m.sum() >= 150:
        ci = boot_rmse(em[m], cluster[m], nb=300)
        NUM['by_recorder'].append(dict(group=int(q), name=names.get(int(q), str(q)), n=int(m.sum()), model=float(np.sqrt(np.mean(em[m] ** 2))),
                                       ci90=ci.tolist(), baseline=float(np.sqrt(np.mean(eb[m] ** 2)))))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
lab = [b['bin'] for b in NUM['by_share']]; xx = np.arange(len(lab))
ax[0].bar(xx - 0.2, [b['baseline'] for b in NUM['by_share']], 0.4, label='received-energy baseline', color='#bbbbbb')
ax[0].bar(xx + 0.2, [b['model'] for b in NUM['by_share']], 0.4, label='model (sim18)', color='#3b6ea5')
ax[0].set_yscale('log'); ax[0].set_xticks(xx); ax[0].set_xticklabels(lab, rotation=30); ax[0].set_xlabel('true added-vessel share')
ax[0].set_ylabel('RMSE of share'); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title('(a) error by true share (validation periods)')
R = NUM['by_recorder']; yy = np.arange(len(R))
ax[1].errorbar([r['model'] for r in R], yy, xerr=np.abs(np.array([r['ci90'] for r in R]).T - np.array([r['model'] for r in R])), fmt='o', color='#3b6ea5', ms=3)
ax[1].set_yticks(yy); ax[1].set_yticklabels([f"{r['name']} (n={r['n']})" for r in R], fontsize=7); ax[1].set_xlabel('RMSE of share (90% block-bootstrap)')
ax[1].set_title('(b) model error by recorder')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig2_heldout.png'), dpi=200); plt.close()

# ---------------------------------------------------------------- examples: observed grid vs inferred maps
Xn = Xv.numpy(); M = np.where(np.isfinite(Xn), 10 ** (np.nan_to_num(Xn) / 10), 0)
Vtrue = fracv.numpy() * M / np.maximum(M.sum((1, 2), keepdims=True), 1e-30)
Dtrue = sim_val.last_frac_d.numpy() * M / np.maximum(M.sum((1, 2), keepdims=True), 1e-30)
ovl = np.array([(Vtrue[i].sum(1) * (Dtrue[i].sum(1) > Vtrue[i].sum(1))).sum() / max(Vtrue[i].sum(), 1e-12) for i in range(len(yv))])
cands = [np.where((yv > 0.25) & (yv < 0.5) & (Dtrue.sum((1, 2)) < 0.01))[0][0],
         np.where((yv > 0.03) & (yv < 0.12) & (Dtrue.sum((1, 2)) > 0.15) & (ovl < 0.05))[0][0],
         np.where((yv > 0.05) & (ovl > 0.5) & (np.abs(em) > 0.02))[0][0]]
titles = ['strong vessel, no ambient', 'weak vessel + separate ambient', 'failure: vessel under ambient']
fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
for r_, i in enumerate(cands):
    ext = [0.5, 15.5, 0, 25]
    im = ax[r_, 0].imshow(np.nan_to_num(Xn[i].T, nan=np.nanmin(Xn[i])), origin='lower', aspect='auto', extent=ext, cmap='viridis')
    ax[r_, 0].set_title(f'observed level (dB, export units)', fontsize=7); plt.colorbar(im, ax=ax[r_, 0], fraction=0.046)
    vmax = max(Vtrue[i].max(), fv[i].max(), 1e-6)
    for c_, (Z, tt) in enumerate(((Vtrue[i], 'true vessel energy share'), (fv[i], 'inferred vessel share'), (fdv[i], 'inferred ambient share'))):
        im = ax[r_, c_ + 1].imshow(Z.T, origin='lower', aspect='auto', extent=ext, cmap='magma', vmin=0, vmax=vmax if c_ < 2 else max(Z.max(), vmax))
        ax[r_, c_ + 1].set_title(tt, fontsize=7); plt.colorbar(im, ax=ax[r_, c_ + 1], fraction=0.046)
    ax[r_, 0].set_ylabel(f'{titles[r_]}\ny={yv[i]:.3f}, pred={pv[i]:.3f}\nband index', fontsize=7)
for a in ax[-1]:
    a.set_xlabel('minute')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig3_examples.png'), dpi=200); plt.close()
NUM['examples'] = [dict(true=float(yv[i]), pred=float(pv[i])) for i in cands]

# ---------------------------------------------------------------- interpretability: occlusion
base_mse = np.mean(em ** 2)
sub = np.arange(4000)
pb, _, _ = run(Xv[sub], nets=NETS[:1]); b0 = np.mean((pb - yv[sub]) ** 2)
groups = {'level vs band median': list(range(0, 25)), 'band median vs window median': list(range(25, 50)), 'level vs band minimum': list(range(50, 75)),
          'linear excess over median': list(range(75, 100)), 'level vs window median': list(range(100, 125)), 'minute total level': [125], 'absolute level': [126]}
NUM['occlusion_features'] = {}
for k_, cols in groups.items():
    po, _, _ = run(Xv[sub], nets=NETS[:1], occl=cols)
    NUM['occlusion_features'][k_] = float(np.sqrt(np.mean((po - yv[sub]) ** 2)) - np.sqrt(b0))
band_imp = []
for b in range(25):
    po, _, _ = run(Xv[sub], nets=NETS[:1], occl=[b, 25 + b, 50 + b, 75 + b, 100 + b])
    band_imp.append(float(np.sqrt(np.mean((po - yv[sub]) ** 2)) - np.sqrt(b0)))
NUM['occlusion_bands'] = band_imp
vessel_e = (fracv.numpy() * M).sum((0, 1)); vessel_e = vessel_e / vessel_e.sum()
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
cen = 10 ** (1.5 + 0.1 * np.arange(25))
ax[0].bar(np.arange(25), band_imp, color='#3b6ea5'); ax2 = ax[0].twinx(); ax2.plot(np.arange(25), vessel_e, 'k--', lw=1)
ax2.set_ylabel('share of added vessel energy', fontsize=7)
ax[0].set_xticks(np.arange(0, 25, 5)); ax[0].set_xticklabels(['32', '100', '316', '1k', '3.2k']); ax[0].set_xlabel('band centre (Hz)')
ax[0].set_ylabel('RMSE increase when occluded'); ax[0].set_title('(a) band occlusion')
kk = list(NUM['occlusion_features']); ax[1].barh(np.arange(len(kk)), [NUM['occlusion_features'][k_] for k_ in kk], color='#3b6ea5')
ax[1].set_yticks(np.arange(len(kk))); ax[1].set_yticklabels(kk, fontsize=7); ax[1].set_xlabel('RMSE increase when occluded'); ax[1].set_title('(b) feature-group occlusion')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig4_interpret.png'), dpi=200); plt.close()

# ---------------------------------------------------------------- failure modes and controls
NUM['failure_overlap'] = []
for lo, hi, lab_ in ((-1, 0.01, 'no overlap'), (0.01, 0.2, '1-20%'), (0.2, 0.5, '20-50%'), (0.5, 1.01, '>50%')):
    m = (yv > 0) & (ovl > lo) & (ovl <= hi)
    NUM['failure_overlap'].append(dict(overlap=lab_, n=int(m.sum()), rmse=float(np.sqrt(np.mean(em[m] ** 2))), bias=float(em[m].mean()),
                                       share_of_mse=float(np.sum(em[m] ** 2) / np.sum(em ** 2))))
# real backgrounds without any addition (control): distribution of predicted share
SIM['p_zero'] = 1.0; SIM['p_distract'] = 0.0; SIM['p_d_neg'] = 0.0; SIM['p_d2_neg'] = 0.0
sim_c = Simulator('seen', DEV); sim_c.hard = False
g3 = torch.Generator(); g3.manual_seed(31002)
Xc, yc, _ = sim_c.batch(6000, g3); gidc = sim_c.gid_s[sim_c._bk].numpy()
pc, _, _ = run(Xc)
NUM['control_real_background'] = dict(n=int(len(pc)), median=float(np.median(pc)), q90=float(np.quantile(pc, 0.9)), q99=float(np.quantile(pc, 0.99)),
                                      frac_gt_0p01=float(np.mean(pc > 0.01)),
                                      by_recorder={names.get(int(q), str(q)): float(np.mean(pc[gidc == q] > 0.01)) for q in sorted(set(gidc)) if np.sum(gidc == q) >= 100})
# time-reversed backgrounds (memorisation control)
SIM.update(dict(p_zero=1 / 3, p_distract=0.75, p_d_neg=1.0, p_d2_neg=0.75, bg_rev_p=1.0))
sim_r = Simulator('seen', DEV); sim_r.hard = False
g4 = torch.Generator(); g4.manual_seed(31000)
Xr, yr, _ = sim_r.batch(12000, g4); yr = yr.numpy()
pr, _, _ = run(Xr)
NUM['control_reversed_backgrounds_rmse'] = float(np.sqrt(np.mean((pr - yr) ** 2)))
SIM['bg_rev_p'] = 0.0
# transfer limit: vessels outside the 23-clip reference pool
SIM.update(dict(p_pool=0.0, clip_boost=None))
sim_o = Simulator('seen', DEV); sim_o.hard = False
g5 = torch.Generator(); g5.manual_seed(31003)
Xo, yo, _ = sim_o.batch(6000, g5); yo = yo.numpy()
inpool = np.isin(np.array(CLIP_NUM)[sim_o._vclip.numpy()], sum(SIM['ref_pool'], []))
po, _, _ = run(Xo)
NUM['transfer_unseen_clips'] = dict(rmse_pool=float(np.sqrt(np.mean((po - yo)[(yo > 0) & inpool] ** 2))),
                                    rmse_other=float(np.sqrt(np.mean((po - yo)[(yo > 0) & ~inpool] ** 2))),
                                    mean_pred_over_true_other=float(np.mean(po[(yo > 0.1) & ~inpool]) / np.mean(yo[(yo > 0.1) & ~inpool])))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
fo = NUM['failure_overlap']
ax[0].bar(np.arange(len(fo)), [f['rmse'] for f in fo], color='#3b6ea5'); ax[0].set_xticks(np.arange(len(fo))); ax[0].set_xticklabels([f['overlap'] for f in fo], fontsize=7)
ax[0].set_xlabel('vessel energy under stronger ambient'); ax[0].set_ylabel('RMSE of share'); ax[0].set_title('(a) overlap with ambient')
ax[1].hist(np.clip(pc, 1e-5, None), bins=np.logspace(-5, 0, 40), color='#888888'); ax[1].set_xscale('log'); ax[1].set_xlabel('predicted share (no addition)')
ax[1].set_ylabel('windows'); ax[1].set_title('(b) real backgrounds, no addition')
ax[2].scatter(yo[(yo > 0) & ~inpool], po[(yo > 0) & ~inpool], s=3, color='#c0504d', label='unseen VTUAD clips')
ax[2].scatter(yo[(yo > 0) & inpool], po[(yo > 0) & inpool], s=3, color='#3b6ea5', label='reference-pool clips')
ax[2].plot([0, 0.9], [0, 0.9], 'k:', lw=0.8); ax[2].set_xlabel('true share'); ax[2].set_ylabel('predicted'); ax[2].legend(frameon=False, fontsize=6)
ax[2].set_title('(c) transfer to unseen vessels')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig5_failures.png'), dpi=200); plt.close()

# ---------------------------------------------------------------- development history (public leaderboard, 30% of test)
hist = [('all-zero', 0.753), ('naive vessel mix', 0.6598), ('+ambient additions', 0.9223), ('+2-min excerpts', 0.9534),
        ('+spectral fine structure', 0.9624), ('+channel tilt, roughness', 0.9693), ('+vessel strength prior', 0.9748),
        ('+wider smooth channel', 0.9822), ('+vessel reference pool', 0.9877), ('+site balance', 0.9885), ('+22-vessel matched pool', 0.9903),
        ('+1/3 empty, SNR prior', 0.9905), ('+exact minute integration', 0.9916), ('+edge gaps, vessel channel', 0.9920),
        ('+heavy-tailed channel', 0.9919), ('+1-2 additions, hard cases', 0.9923), ('+recorder mix, gap rates', 0.9924)]
NUM['history'] = hist
fig, ax = plt.subplots(figsize=(7.0, 2.4))
ax.plot(np.arange(len(hist)), [1 - h[1] for h in hist], 'o-', color='#3b6ea5', ms=3); ax.set_yscale('log')
ax.set_xticks(np.arange(len(hist))); ax.set_xticklabels([h[0] for h in hist], rotation=60, ha='right', fontsize=6.5)
ax.set_ylabel('public RMSE (1 - score)'); ax.set_title('Simulator components and public-leaderboard error (each step = one model/run)')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig1_history.png'), dpi=200); plt.close()
json.dump(NUM, open(os.path.join(ROOT, 'numbers.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in NUM.items() if k not in ('occlusion_bands', 'history')}, indent=1))
