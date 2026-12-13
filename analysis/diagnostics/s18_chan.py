# Fingerprint test of NARROWER channels (paired windows: only the channel widths change, RNG stream identical):
# a world closer to the truth should reproduce the relative public scores of the 8 submissions better.
exec(open('D:/Zindi/work/s17_null.py', encoding='utf-8').read().split("SIM.clear(); SIM.update(_SIM_BASE)\nfor nm_ in ('sim13', 'sim15')")[0])
M['sim17'] = [ld(f'{Sd}/model_seed46_sim17_L16.zip', [(16, 0.5)]), ld(f'{Sd}/model_seed47_sim17_L20.zip', [(20, 0.5)])]
PUB['sim17'] = 0.99226346
K_ = list(PUB); pub = np.array([(1 - PUB[k]) ** 2 for k in K_])
tg = np.load('D:/Zindi/work/s11_test_site_proba.npy').argmax(1); tf = np.array([np.mean(tg == g) for g in range(17)])
V = {'vessel smooth channel x0.5': dict(ch_v=dict(slope=0.45, curv=0.45, hi=(0.55, 0.55, 0.15, 0.175))),
     'vessel smooth channel x0': dict(ch_v=dict(slope=0.0, curv=0.0, hi=(0.0, 0.0, 0.0, 0.0))),
     'ambient smooth channel x0.6': dict(ch_slope=1.2, ch_curv=1.32, ch_hi=(0.96, 0.54, 0.18, 0.21)),
     'roughness 0.03-0.3 dB': dict(rough_db=(0.03, 0.3))}
for lab, upd in V.items():
    SIM.clear(); SIM.update(_SIM_BASE)
    for nm_ in ('sim13', 'sim15'): SIM.update(SIM_PRESETS[nm_])
    SIM.update(upd)
    sim = Simulator('all', DEV); g = torch.Generator(); g.manual_seed(13100)
    X, y, _ = sim.batch(16000, g); y = y.numpy()
    gid = GID_np[np.searchsorted(S_np, sim.starts[sim._bk].numpy())]
    wf = np.array([np.mean(gid == q) for q in range(17)]); wt = np.where(wf[gid] > 0, tf[gid] / np.maximum(wf[gid], 1e-9), 0); wt /= wt.mean()
    E2 = {k: (pred(v, X) - y) ** 2 for k, v in M.items()}
    for wl, ww in (('world mix', np.ones_like(y)), ('test mix', wt)):
        W = np.array([np.sum(ww * E2[k]) / ww.sum() for k in K_])
        a, b = np.polyfit(W, pub, 1); res = np.sqrt(np.mean((np.sqrt(np.clip(a * W + b, 0, None)) - np.sqrt(pub)) ** 2))
        print(f'{lab:28s} [{wl}]: public = {a:.2f} x world + {b:.2e} | residual {res:.5f} | world RMSE ' + ' '.join(f'{k} {np.sqrt(w):.5f}' for k, w in zip(K_, W)), flush=True)
