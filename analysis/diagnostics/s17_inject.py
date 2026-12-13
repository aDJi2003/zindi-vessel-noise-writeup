# Injection-recovery test (diagnostic only, nothing is trained): inject simulated pool vessels (sim16 channel + SNR
# prior, level relative to the whole window) into (a) test windows predicted vessel-free and (b) simulated vessel-free
# windows (sim16 world), with the identical procedure; compare the sim16 models' share error.  If (a) >> (b), the test
# backgrounds / ambient additions are harder than our simulated ones; if (a) ~ (b), the gap is in the vessel part.
exec(open('D:/Zindi/work/s15_lib.py', encoding='utf-8').read())
N16b = load('D:/Zindi/submissions/model_seed44_sim16_L16.zip', 16)
N20b = load('D:/Zindi/submissions/model_seed45_sim16_L20.zip', 20)
NETS = [N16b, N20b]
p16 = pd.read_csv('D:/Zindi/submissions/submission_sim16.csv', dtype={'ID': str}).set_index('ID')['share_added_vessel'].loc[t.ID].to_numpy()
P = np.load('D:/Zindi/work/s11_test_site_proba.npy'); gi = P.argmax(1)
SIM.clear(); SIM.update(_SIM_BASE)
for nm_ in ('sim13', 'sim16'): SIM.update(SIM_PRESETS[nm_])
sim = Simulator('all', DEV)
def inject(X, seed):
    g = torch.Generator(); g.manual_seed(seed)
    X = X.clone(); n = len(X)
    obs = torch.isfinite(X)
    M0 = torch.where(obs, 10 ** (torch.nan_to_num(X) / 10), torch.zeros_like(X))
    base = M0.sum((1, 2))
    s = sim.shares(n, g, p_zero=0.0)
    C = sim.components(n, g, 'v') * obs
    V = C * (s / (1 - s) * base / C.sum((1, 2)).clamp(min=1e-30))[:, None, None]
    M = M0 + V
    Mdb = torch.round(10 * torch.log10(M.clamp(min=1e-30)) * 10) / 10
    Mdb = torch.where(obs, Mdb, torch.full_like(Mdb, float('nan')))
    return Mdb, (V.sum((1, 2)) / M.sum((1, 2))).numpy()
neg_t = np.where(p16 < 0.002)[0]
print('test windows predicted vessel-free:', len(neg_t))
REP = 4
Xa = Xt[np.tile(neg_t, REP)]; ga = np.tile(gi[neg_t], REP)
Xa, ya = inject(Xa, 7100)
pa = fw(Xa, NETS)[0]; ea = pa - ya
# simulated vessel-free windows of the same world (ambient + 2nd ambient w.p. 0.75)
Xs, ys0, _ = world({'p_zero': 1.0}, n=len(neg_t) * REP, seed=7200, split='all', preset='sim13+sim16')
Xb, yb = inject(Xs, 7300)
pb = fw(Xb, NETS)[0]; eb = pb - yb
# recorder-specific simulated sets for St Francis and gid 0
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
r = lambda e: np.sqrt(np.mean(e ** 2))
print(f'ALL   injected test negatives: RMSE {r(ea):.5f}  bias {ea.mean():+.5f}  | injected sim negatives: RMSE {r(eb):.5f}  bias {eb.mean():+.5f}  | ratio {r(ea) / r(eb):.2f}')
print(f'      un-injected (FP level): test {r(p16[neg_t]):.5f}  sim {r(fw(Xs, NETS)[0]):.5f}')
for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1)):
    ma, mb = (ya >= lo) & (ya < hi), (yb >= lo) & (yb < hi)
    print(f'   true share {lo:.2f}-{hi:.2f}: test {r(ea[ma]):.5f} (n {ma.sum()}, bias {ea[ma].mean():+.4f})  sim {r(eb[mb]):.5f} (n {mb.sum()}, bias {eb[mb].mean():+.4f})')
for g_ in (11, 0, 2):
    m = ga == g_
    Xg = sim_gid(g_, 1200, 7400 + g_)
    Xg, yg = inject(Xg, 7500 + g_)
    eg = fw(Xg, NETS)[0] - yg
    print(f'gid {g_:2d}: injected test negatives RMSE {r(ea[m]):.5f} (n {m.sum()}, bias {ea[m].mean():+.5f}) | same-recorder sim {r(eg):.5f} (bias {eg.mean():+.5f}) | ratio {r(ea[m]) / r(eg):.2f}', flush=True)
m = ~np.isin(ga, (11, 0, 2))
print(f'other recorders: injected test negatives RMSE {r(ea[m]):.5f} (n {m.sum()})')
np.savez('D:/Zindi/work/s17_inject.npz', ea=ea, ya=ya, ga=ga, eb=eb, yb=yb, idx=np.tile(neg_t, REP))
