# Small false positives: windows with a small vessel prediction whose predicted vessel energy is NOT block-like (a real
# vessel addition is a 2-minute excerpt -> >= ~90% of its energy inside 3 consecutive minutes).  In the sim17 world:
# how often are such windows real vessels, and what is the optimal scale there?  How much more frequent are they in test?
exec(open('D:/Zindi/work/s21_failmode.py', encoding='utf-8').read().split("def proxies(")[0])
def conc(v):
    tot = np.maximum(v.sum(1), 1e-12)
    c3 = np.max(np.stack([v[:, i:i + 3].sum(1) for i in range(13)], 1), 1) / tot
    return c3
sim = Simulator('all', DEV); sim.hard = False
g = torch.Generator(); g.manual_seed(20100)
X, y, _ = sim.batch(30000, g); y = y.numpy(); gs = sim.gid_s[sim._bk].numpy()
p, v, d = feats(X); c3 = conc(v)
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Xt = torch.tensor(t.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 15, 25)); gt = np.load('D:/Zindi/work/s11_test_site_proba.npy').argmax(1)
pt, vt, dt = feats(Xt); c3t = conc(vt)
for lo, hi in ((0.003, 0.03), (0.03, 0.1)):
    for lab, ms, mt in (('non-block-like (top-3-minute share < 0.8)', c3 < 0.8, c3t < 0.8), ('block-like', c3 >= 0.8, c3t >= 0.8)):
        s_ = (p >= lo) & (p < hi) & ms; t_ = (pt >= lo) & (pt < hi) & mt
        a = np.sum(p[s_] * y[s_]) / max(np.sum(p[s_] ** 2), 1e-12)
        print(f'pred {lo}-{hi} {lab:42s}: sim {s_.mean() * 100:5.2f}% of windows (real vessels {np.mean(y[s_] > 0) * 100:4.0f}%, optimal scale {a:.2f}) | '
              f'test {t_.mean() * 100:5.2f}% of windows | St Francis share: sim {np.mean(gs[s_] == 11) * 100:.0f}% test {np.mean(gt[t_] == 11) * 100:.0f}%')
np.savez('D:/Zindi/work/s22_fp_test.npz', pt=pt, c3t=c3t)
