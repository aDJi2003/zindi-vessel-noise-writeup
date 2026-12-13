# Playback-speed change ('time trajectories were varied')?  A speed factor s shifts the spectrum by log10(s)*10 bands
# and stretches the excerpt.  For strong identified vessel blocks, re-fit the identified clip excerpt with its band
# spectra shifted by -0.5..+0.5 band (interpolation along the band axis) and record the best shift; compare test with
# the sim17 natural world (no shifts in the simulator).
import os, json
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim17"})
import torch
import sys
sys.path.insert(0, 'D:/Zindi/work')
exec(open('D:/Zindi/work/s13_chan_lib.py', encoding='utf-8').read())
src = open('D:/Zindi/kaggle_pack/vessel_noise_kaggle.py', encoding='utf-8').read()
exec(compile(src.split('# %% [markdown]\n# ## 4.')[0], 'nb', 'exec'))
torch.set_num_threads(4)
SHIFTS = np.round(np.arange(-0.5, 0.51, 0.1), 2)
xb = np.arange(25.0)
def shift_spec(S, s):     # S (3, 25) linear power; shift by s bands (positive = towards higher bands)
    L = np.log(np.maximum(S, 1e-30))
    out = np.stack([np.interp(xb - s, xb, l, left=l[0], right=l[-1]) for l in L])
    return np.exp(out)
def best_shift(A):
    r = ident_ch(A, VB, min_peak=12.0)
    if r is None or r['res'] > 1.3:
        return None
    k, ci, a0, f = r['k'], r['clip'], r['a'], r['f']; am = a0 + 30 * (1 - f)
    T = np.stack([VB.seg(ci, a0, am), VB.seg(ci, am, am + 30), VB.seg(ci, am + 30, a0 + 60)])
    obs = np.isfinite(A).all(1); L = np.where(obs[:, None], 10 ** (np.nan_to_num(A) / 10), np.nan)
    Bm = np.nanmedian(L[obs], 0)
    V = L[k - 1:k + 2] - Bm[None, :]
    W = np.clip(V / Bm, 0, None); W = W / (1 + W)
    Dt = 10 * np.log10(np.maximum(V, 1e-6 * Bm))
    res = []
    for s in SHIFTS:
        Ts = 10 * np.log10(np.maximum(shift_spec(T, s), 1e-30))
        R = Dt - Ts
        G = LO.T @ (LO * W.sum(0)[:, None])
        c = ((R * W).sum(0) @ LO) @ np.linalg.inv(G).T             # common smooth channel over the 3 minutes
        rr = ((R - (LO @ c)[None, :]) ** 2 * W).sum() / W.sum()
        res.append(rr)
    res = np.array(res)
    return SHIFTS[np.argmin(res)], res[SHIFTS == 0][0] - res.min()
def run(X):
    out = [best_shift(A.astype(np.float64)) for A in X]
    return np.array([o for o in out if o is not None])
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Rt = run(t.iloc[:, 1:].to_numpy(np.float64).reshape(-1, 15, 25))
sim = Simulator('all', DEV); sim.hard = False
g = torch.Generator(); g.manual_seed(22100)
X, y, _ = sim.batch(6000, g)
Rs = run(X.numpy())
for lab, R in (('TEST', Rt), ('SIM (no shifts)', Rs)):
    bs, gain = R[:, 0], R[:, 1]
    hist = {float(s): int(np.sum(bs == s)) for s in SHIFTS}
    print(f'{lab:16s}: blocks {len(R):3d} | best shift |s| >= 0.2: {np.mean(np.abs(bs) >= 0.2):.3f}, mean |s| {np.mean(np.abs(bs)):.3f}, '
          f'median residual gain vs s=0 {np.median(gain):.4f} dB^2 | histogram {hist}', flush=True)
