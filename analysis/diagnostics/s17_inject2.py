# Injection-recovery with MATCHED selection: host windows = vessel-free windows the models call clean (pred < 0.002),
# for test (predicted vessel-free) and for simulated negatives alike; per recorder; bootstrap over host windows.
exec(open('D:/Zindi/work/s17_inject.py', encoding='utf-8').read().split("neg_t = np.where")[0])
r = lambda e: np.sqrt(np.mean(e ** 2))
def sim_gid(g_, n, seed):
    SIM.clear(); SIM.update(_SIM_BASE)
    for nm_ in ('sim13', 'sim16'): SIM.update(SIM_PRESETS[nm_])
    SIM.update({'p_zero': 1.0})
    s_ = Simulator('all', DEV)
    full = np.concatenate([[0], np.cumsum(np.isfinite(G_np[:, 0]))]); okw = (full[S_np + NM] - full[S_np]) == NM
    m = GID_np[okw] == g_
    s_.cdf = torch.tensor(np.cumsum(m / m.sum()), dtype=torch.float64)
    gg = torch.Generator(); gg.manual_seed(seed)
    X, _, _ = s_.batch(n, gg)
    SIM.update({'p_zero': None}); SIM.clear(); SIM.update(_SIM_BASE)
    for nm_ in ('sim13', 'sim16'): SIM.update(SIM_PRESETS[nm_])
    return X
def run(Xh, seed, rep):
    idx = np.tile(np.arange(len(Xh)), rep)
    Xi, yi = inject(Xh[idx], seed)
    return fw(Xi, NETS)[0] - yi, yi, idx
def boot(e, idx, nb=400, seed=0):
    rs = np.random.default_rng(seed); u = np.unique(idx); out = []
    pos = {k: np.where(idx == k)[0] for k in u}
    for _ in range(nb):
        pick = rs.choice(u, len(u)); out.append(r(e[np.concatenate([pos[k] for k in pick])]))
    return np.quantile(out, [0.05, 0.95])
neg_t = np.where(p16 < 0.002)[0]
res = {}
for g_ in (11, 0, 2, -1):
    mt = neg_t[gi[neg_t] == g_] if g_ >= 0 else neg_t[~np.isin(gi[neg_t], (11, 0, 2))]
    et, yt, it = run(Xt[mt], 8100 + g_, 6)
    if g_ >= 0:
        Xs = sim_gid(g_, 2400, 8200 + g_)
    else:
        Xs, _, _ = world({'p_zero': 1.0}, n=4000, seed=8300, split='all', preset='sim13+sim16')
        SIM.clear(); SIM.update(_SIM_BASE)
        for nm_ in ('sim13', 'sim16'): SIM.update(SIM_PRESETS[nm_])
    ps0 = fw(Xs, NETS)[0]; keep = ps0 < 0.002
    if g_ < 0:  # 'other recorders' sim: drop the three recorders handled separately is not possible here -> all recorders
        pass
    es, ys, is_ = run(Xs[np.where(keep)[0]], 8400 + g_, 2)
    ct, cs = boot(et, it), boot(es, is_, seed=1)
    lab = {11: 'St Francis (11)', 0: 'gid 0', 2: 'gid 2', -1: 'other test recorders vs all-recorder sim'}[g_]
    print(f'{lab}: hosts test {len(mt)} / sim {keep.sum()} of {len(Xs)} clean ({keep.mean() * 100:.0f}%) | injected RMSE test {r(et):.5f} '
          f'[{ct[0]:.5f}-{ct[1]:.5f}]  sim {r(es):.5f} [{cs[0]:.5f}-{cs[1]:.5f}]  ratio {r(et) / r(es):.2f} | bias test {et.mean():+.5f} sim {es.mean():+.5f}', flush=True)
    res[g_] = (et, yt, es, ys)
np.save('D:/Zindi/work/s17_inject2.npy', np.array([res], dtype=object), allow_pickle=True)
# clean-host rate on test per recorder (share of windows predicted < 0.002 among those predicted < 0.03)
for g_ in (11, 0, 2):
    m = gi == g_
    print(f'gid {g_}: test windows with pred < 0.002: {np.mean(p16[m] < 0.002) * 100:.0f}% | 0.002-0.03: {np.mean((p16[m] >= 0.002) & (p16[m] < 0.03)) * 100:.0f}%')
