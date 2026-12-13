# Time reversal ('time trajectories were varied')?  For strong single blocks, compare the best FORWARD template fit
# with the best REVERSED template fit (pool vessel clips and the 9 ambient recordings).  Calibrate the
# 'reversed fits better' rate on sim17-natural worlds with p_rev = 0 / 0.25 / 0.5, then measure it on the test.
import os, json
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim17"})
import torch
import sys
sys.path.insert(0, 'D:/Zindi/work')
exec(open('D:/Zindi/work/s13_chan_lib.py', encoding='utf-8').read())
src = open('D:/Zindi/kaggle_pack/vessel_noise_kaggle.py', encoding='utf-8').read()
exec(compile(src.split('# %% [markdown]\n# ## 4.')[0], 'nb', 'exec'))
torch.set_num_threads(4)
VBr = Bank([(n_, P[::-1].copy()) for n_, P in vclips]); DBr = Bank([(n_, P[::-1].copy()) for n_, P in bgc])
def scan(X):
    out = []
    for A in X:
        A = A.astype(np.float64)
        rs = [ident_ch(A, b, min_peak=10.0) for b in (VB, VBr, DB, DBr)]
        if any(r is None for r in rs):
            continue
        vf, vr, df, dr = [r['res'] for r in rs]
        out.append((vf, vr, df, dr))
    return np.array(out)
def summary(R, lab):
    vf, vr, df, dr = R.T
    best = np.minimum.reduce([vf, vr, df, dr]); ok = best < 1.5
    isv = ok & (np.minimum(vf, vr) < np.minimum(df, dr) - 0.3); isd = ok & (np.minimum(df, dr) < np.minimum(vf, vr) - 0.3)
    rv = np.mean(vr[isv] < vf[isv] - 0.05); rd = np.mean(dr[isd] < df[isd] - 0.05)
    mv = np.median(vr[isv] - vf[isv]); md = np.median(dr[isd] - df[isd])
    print(f'{lab:22s}: vessel blocks {isv.sum():4d} reversed fits better {rv:.3f} (median res diff {mv:+.3f}) | ambient blocks {isd.sum():4d} '
          f'reversed better {rd:.3f} (median {md:+.3f})', flush=True)
    return rv, rd
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Xt = t.iloc[:, 1:].to_numpy(np.float64).reshape(-1, 15, 25)
res = {'test': summary(scan(Xt), 'TEST')}
for prev in (0.0, 0.25, 0.5):
    SIM['p_rev'] = prev
    sim = Simulator('all', DEV); sim.hard = False
    g = torch.Generator(); g.manual_seed(21100)
    X, y, _ = sim.batch(4500, g)
    res[prev] = summary(scan(X.numpy()), f'SIM p_rev {prev}')
(a0, b0), (a1, b1), (a2, b2) = res[0.0], res[0.25], res[0.5]
ta, tb = res['test']
est = lambda t_, z0, z5: 0.5 * (t_ - z0) / max(z5 - z0, 1e-9)
print(f'implied reversal probability (linear in the rate): vessels {est(ta, a0, a2):.2f}, ambient {est(tb, b0, b2):.2f}')
