# Failure-mode analysis: in the sim17 natural world, which configurations make the sim17 ensemble UNDER-predict
# strong vessels (p > 0.4, y - p > 0.02)?  Then: does the test contain more of those configurations (observable proxies)?
exec(open('D:/Zindi/work/s20_tshare.py', encoding='utf-8').read().split("VNUM = [")[0])
def feats(X):
    P, V, D = [], [], []
    for i in range(0, len(X), 500):
        x, m, w = featurize(X[i:i + 500])
        with torch.no_grad():
            r = [n_(x, m, aux=True) for n_ in NETS]
            f = torch.stack([torch.sigmoid(q[0]) for q in r]).mean(0); fd = torch.stack([torch.sigmoid(q[2]) for q in r]).mean(0)
        P.append((f * w).sum((1, 2))); V.append((f * w).sum(2)); D.append((fd * w).sum(2))
    return torch.cat(P).numpy(), torch.cat(V).numpy(), torch.cat(D).numpy()
def proxies(Xn, v, d):
    obs = np.isfinite(Xn[:, :, 0]); k = v.argmax(1); n = len(k)
    inb = np.zeros_like(v, bool)
    for i, kk in enumerate(k): inb[i, max(0, kk - 1):kk + 2] = True
    din = (d * inb).sum(1); dout = (d * ~inb).sum(1)
    edge = (k <= 1) | (k >= 13)
    nanadj = np.array([(~obs[i, max(0, k[i] - 2):k[i] + 3]).any() for i in range(n)])
    # quiet-minute variability of the input
    var = np.array([np.mean(np.std(Xn[i][np.argsort(np.where(obs[i], np.nansum(10 ** (np.nan_to_num(Xn[i]) / 10), 1), np.inf))[:8]], 0)) for i in range(n)])
    return dict(din=din, dout=dout, edge=edge, nanadj=nanadj, var=var, k=k)
sim = Simulator('all', DEV); sim.hard = False
g = torch.Generator(); g.manual_seed(18100)
X, y, frac = sim.batch(30000, g); y = y.numpy()
gs = sim.gid_s[sim._bk].numpy(); clip = np.array(CLIP_NUM)[sim._vclip.numpy()]
Xn = X.numpy().astype(np.float64)
p, v, d = feats(X); Pr = proxies(Xn, v, d)
Ml = np.where(np.isfinite(Xn), 10 ** (np.nan_to_num(Xn) / 10), 0)
Vt = (frac.numpy() * Ml).sum(2); Dt = (sim.last_frac_d.numpy() * Ml).sum(2)
ov_true = np.where(Vt.sum(1) > 0, (Vt * (Dt > 0.3 * Vt)).sum(1) / np.maximum(Vt.sum(1), 1e-30), 0)
r = y - p; strong = p > 0.4; fail = strong & (r > 0.02); over = strong & (r < -0.02)
print(f'sim17 world: strong windows {strong.sum()}, under-predicted by > 0.02: {fail.sum()} ({fail.sum() / strong.sum() * 100:.1f}%), '
      f'over-predicted by > 0.02: {over.sum()} ({over.sum() / strong.sum() * 100:.1f}%)')
print(f'   share of the strong-window bias sum p*(y-p) from the under-predicted ones: {np.sum(p[fail] * r[fail]) / np.sum(p[strong] * np.abs(r[strong])):.2f} of |bias| mass')
def rate(m):
    return f'{np.sum(fail & m) / max(np.sum(strong & m), 1) * 100:5.1f}% of {np.sum(strong & m):4d}'
print('under-prediction rate among strong windows, by configuration:')
for lab, m in (('true overlap > 20% of vessel energy', ov_true > 0.2), ('true overlap 1-20%', (ov_true > 0.01) & (ov_true <= 0.2)), ('no overlap', ov_true <= 0.01),
               ('model in-block ambient > 0.01', Pr['din'] > 0.01), ('vessel block at the window edge', Pr['edge']), ('missing minute next to the block', Pr['nanadj']),
               ('St Francis', gs == 11), ('non-SF', gs != 11), ('noisy background (var > 2.5 dB)', Pr['var'] > 2.5), ('calm background (var < 1.8 dB)', Pr['var'] < 1.8)):
    print(f'   {lab:38s}: {rate(m)}')
print('   by clip (highest rates):', sorted([(int(c), round(np.sum(fail & (clip == c)) / max(np.sum(strong & (clip == c)), 1) * 100, 1)) for c in np.unique(clip[strong])], key=lambda t: -t[1])[:6])
# test: same observable proxies among strong windows
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Xt = torch.tensor(t.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 15, 25)); gt = np.load('D:/Zindi/work/s11_test_site_proba.npy').argmax(1)
pt, vt, dt = feats(Xt); Pt = proxies(Xt.numpy().astype(np.float64), vt, dt)
st = pt > 0.4
print('frequency of configurations among strong windows: test vs sim')
for lab, a, b in (('model in-block ambient > 0.01', Pt['din'] > 0.01, Pr['din'] > 0.01), ('vessel block at the window edge', Pt['edge'], Pr['edge']),
                  ('missing minute next to the block', Pt['nanadj'], Pr['nanadj']), ('noisy background (var > 2.5 dB)', Pt['var'] > 2.5, Pr['var'] > 2.5),
                  ('calm background (var < 1.8 dB)', Pt['var'] < 1.8, Pr['var'] < 1.8)):
    print(f'   {lab:38s}: test {np.mean(a[st]) * 100:5.1f}% (n {st.sum()}) | sim {np.mean(b[strong]) * 100:5.1f}%')
for G, mt, ms in (('non-SF', gt != 11, gs != 11), ('St Francis', gt == 11, gs == 11)):
    print(f'   [{G}] edge {np.mean(Pt["edge"][st & mt]) * 100:.1f}% vs {np.mean(Pr["edge"][strong & ms]) * 100:.1f}% | nan-adjacent {np.mean(Pt["nanadj"][st & mt]) * 100:.1f}% vs '
          f'{np.mean(Pr["nanadj"][strong & ms]) * 100:.1f}% | in-block ambient {np.mean(Pt["din"][st & mt] > 0.01) * 100:.1f}% vs {np.mean(Pr["din"][strong & ms] > 0.01) * 100:.1f}%')
np.savez('D:/Zindi/work/s21_failmode.npz', p=p, y=y, gs=gs, clip=clip, ov_true=ov_true, **{f'pr_{k_}': v_ for k_, v_ in Pr.items()})
