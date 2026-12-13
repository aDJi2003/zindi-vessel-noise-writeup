# Two-block identification with channel estimates: which source (vessel pool clip / ambient recording) and which
# smooth channel (Legendre coefficients) does each added block carry?
import sys
sys.path.insert(0, 'D:/Zindi/work')
import numpy as np, pandas as pd
from exc_lib import *
POOL = [52, 303, 487, 335, 241, 270, 109, 192, 492, 57, 378, 97, 302, 297, 9, 503, 50, 101, 433, 313, 371, 66, 497]
DPOOL = [2, 3, 4, 6, 7, 8, 9, 14, 15]
allv = load_bank(kind='vessel')
vclips = [c for c in allv if int(c[0].split('__')[0].split('_')[1]) in POOL]
bgc = [c for c in load_bank(kind='bg') if int(c[0].split('__')[0].split('_')[1]) in DPOOL]
VB, DB = Bank(vclips), Bank(bgc)

def ident_ch(A, bank, topk=5, fgrid=np.arange(0.05, 0.96, 0.05), min_peak=7.0, min_bands=12):
    """identify2 variant: also returns the weighted Legendre (0-4) coefficients of the fitted channel."""
    r = block_minutes(A, min_peak)
    if r is None:
        return None
    k, V, Bm = r
    W = np.clip(V / Bm, 0, None); W = W / (1 + W)
    w1 = W[1]
    if (w1 > 0.5).sum() < min_bands:
        return None
    Dt = 10 * np.log10(np.maximum(V, 1e-6 * Bm))
    R = Dt[1][None, :] - bank.C1
    G = LO.T @ (LO * w1[:, None])
    coef = ((R * w1) @ LO) @ np.linalg.inv(G).T
    res1 = (((R - coef @ LO.T) ** 2) * w1).sum(1) / w1.sum()
    order = np.argsort(res1)
    cands, seen = [], set()
    for j in order[:600]:
        ci = int(bank.meta[j, 0])
        if ci in seen: continue
        seen.add(ci); cands.append(int(j))
        if len(cands) >= topk: break
    best = None
    for j in cands:
        ci, a1 = int(bank.meta[j, 0]), float(bank.meta[j, 1])
        Lc = len(bank.clips[ci][1])
        for da in (-1.0, 0.0, 1.0):
            for f in fgrid:
                a0 = a1 + da - 30 * (1 - f)
                if a0 < -0.5 or a0 + 60 > Lc + 0.5: continue
                am = a1 + da
                pred = np.stack([bank.seg(ci, a0, am) / 30, bank.seg(ci, am, am + 30) / 30, bank.seg(ci, am + 30, a0 + 60) / 30])
                if (pred <= 0).any(): continue
                Rr = Dt - 10 * np.log10(pred)
                wg = W.sum(0)
                if (wg <= 0).any(): continue
                g = (Rr * W).sum(0) / wg
                Gg = LO.T @ (LO * wg[:, None])
                c = np.linalg.solve(Gg, LO.T @ (g * wg))
                res = np.sqrt(((Rr - LO @ c) ** 2 * W).sum() / W.sum())
                if best is None or res < best[0]:
                    best = (res, ci, a0, f, c)
    if best is None:
        return None
    return dict(res=best[0], clip=best[1], a=best[2], f=best[3], c=best[4], k=k)

def two_blocks(A):
    """Identify up to two separated blocks; each is matched to both banks and labelled by the better residual."""
    out = []
    X = A.copy()
    for _ in range(2):
        rv = ident_ch(X, VB); rd = ident_ch(X, DB)
        cand = [(r['res'], kind, r) for kind, r in (('V', rv), ('D', rd)) if r is not None]
        if not cand: break
        res, kind, r = min(cand, key=lambda t: t[0])
        other = [t[0] for t in cand if t[1] != kind]
        out.append(dict(kind=kind, res=res, margin=(other[0] - res) if other else np.nan, k=r['k'], c=r['c'], clip=r['clip']))
        X[max(0, r['k'] - 1):r['k'] + 2] = np.nan          # remove this block, look for the next one
    return out
