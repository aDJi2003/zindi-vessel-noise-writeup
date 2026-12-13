"""Excerpt identification: which clip and which 2-minute excerpt (start frame a, sub-minute fraction f) does an
added block come from?  Matching is done on spectral detail that a smooth channel (polynomial orders 0-4 along the
band axis) cannot change, jointly over the three window minutes the excerpt touches."""
import glob
import os
import numpy as np
from numpy.polynomial import legendre

NB = 25
_u = np.linspace(-1, 1, NB)
_Q, _ = np.linalg.qr(np.stack([legendre.legval(_u, [0] * k + [1]) for k in range(NB)], 1))
LO = _Q[:, :5]                               # smooth channel subspace (orders 0..4)
PJ = np.eye(NB) - LO @ LO.T                  # removes it


def load_bank(band_dir='D:/Zindi/kaggle_pack/vtuad_bands', kind='vessel'):
    clips = []
    for f in sorted(glob.glob(os.path.join(band_dir, '*.npy'))):
        base = os.path.basename(f)[:-4]
        label = base.split('__')[-1]
        is_long_bg = base.startswith('bgclip')
        if kind == 'vessel' and (label == 'background'):
            continue
        if kind == 'bg' and not is_long_bg:
            continue
        P = np.load(f).astype(np.float64)
        if len(P) < 60 or (P <= 0).any():
            continue
        clips.append((base, P / P.sum(1).mean()))
    return clips


class Bank:
    def __init__(self, clips):
        self.clips = clips
        self.cum = [np.vstack([np.zeros(NB), np.cumsum(P, 0)]) for _, P in clips]
        C, meta = [], []
        for ci, (_, P) in enumerate(clips):
            c = self.cum[ci]
            n = len(P) - 30 + 1
            C.append(10 * np.log10((c[30:30 + n] - c[:n]) / 30))
            meta += [(ci, o) for o in range(n)]
        self.C1 = np.concatenate(C)          # 1-minute mean spectra (dB) at every frame offset
        self.C1P = self.C1 @ PJ.T
        self.meta = np.array(meta)

    def seg(self, ci, a, b):
        """Sum of power over fractional frame interval [a, b) of clip ci (linear interpolation of the cumulative sum)."""
        c = self.cum[ci]
        def at(x):
            x = min(max(x, 0.0), len(c) - 1.0)
            i = int(np.floor(x)); w = x - i
            return c[i] if w == 0 else c[i] * (1 - w) + c[min(i + 1, len(c) - 1)] * w
        return at(b) - at(a)


def block_minutes(A, min_peak=9.0):
    """Returns (k, V) for a clean 3-minute block with its peak in the middle minute k; V = added power (3, 25)."""
    obs = np.isfinite(A); rows = obs.any(1)
    L = np.where(obs, 10 ** (np.nan_to_num(A) / 10), np.nan)
    Bm = np.nanmedian(L[rows], 0)
    dev = np.nan_to_num(np.nanmean(A - 10 * np.log10(Bm), 1), nan=-99)
    k = int(np.argmax(dev))
    if dev[k] < min_peak or k < 1 or k > 13 or not (rows[k - 1] and rows[k + 1]):
        return None
    if (k >= 2 and dev[k - 2] > 2.5) or (k <= 12 and dev[k + 2] > 2.5):
        return None
    V = L[k - 1:k + 2] - Bm
    return k, V, Bm


def identify(A, bank, topk=6, fgrid=np.arange(0.05, 0.96, 0.05), min_peak=9.0):
    r = block_minutes(A, min_peak)
    if r is None:
        return None
    k, V, Bm = r
    if (V[1] <= 1.5 * Bm).any():              # middle minute must dominate every band
        return None
    dm = PJ @ (10 * np.log10(V[1]))
    r1 = ((bank.C1P - dm) ** 2).mean(1)
    order = np.argsort(r1)
    cands, seen = [], set()
    for j in order[:400]:                      # best offset per clip, top clips
        ci = int(bank.meta[j, 0])
        if ci in seen:
            continue
        seen.add(ci); cands.append(int(j))
        if len(cands) >= topk:
            break
    Dt = 10 * np.log10(np.maximum(V, 1e-6 * Bm))
    W = np.clip(V / Bm, 0, None); W = W / (1 + W)   # reliability of each cell
    best = None
    for j in cands:
        ci, a1 = int(bank.meta[j, 0]), float(bank.meta[j, 1])
        Lc = len(bank.clips[ci][1])
        for da in (-1.0, 0.0, 1.0):
            for f in fgrid:
                a0 = a1 + da - 30 * (1 - f)        # excerpt start
                if a0 < -0.5 or a0 + 60 > Lc + 0.5:
                    continue
                am = a1 + da
                pred = np.stack([bank.seg(ci, a0, am) / 30, bank.seg(ci, am, am + 30) / 30, bank.seg(ci, am + 30, a0 + 60) / 30])
                if (pred <= 0).any():
                    continue
                R = Dt - 10 * np.log10(pred)
                w = W
                g = (R * w).sum(0) / w.sum(0)       # common per-band difference
                g_s = LO @ (LO.T @ g)               # its smooth part = channel
                res = np.sqrt(((R - g_s) ** 2 * w).sum() / w.sum())
                if best is None or res < best[0]:
                    best = (res, ci, a0, f, Lc)
    if best is None:
        return None
    second = np.sqrt(r1[order[0]])
    return dict(res=best[0], clip=best[1], a=best[2], f=best[3], L=best[4], k=k, r1=second)


def identify2(A, bank, topk=5, fgrid=np.arange(0.05, 0.96, 0.05), min_peak=7.0, min_bands=12):
    """Like identify() but with reliability weights in the first stage, so weaker blocks can be analysed too."""
    r = block_minutes(A, min_peak)
    if r is None:
        return None
    k, V, Bm = r
    W = np.clip(V / Bm, 0, None); W = W / (1 + W)
    w1 = W[1]
    if (w1 > 0.5).sum() < min_bands:
        return None
    Dt = 10 * np.log10(np.maximum(V, 1e-6 * Bm))
    R = Dt[1][None, :] - bank.C1                                   # (N, 25)
    G = LO.T @ (LO * w1[:, None])                                   # 5x5
    coef = np.linalg.solve(G, (R * w1) @ LO).T if False else ((R * w1) @ LO) @ np.linalg.inv(G).T
    res1 = (((R - coef @ LO.T) ** 2) * w1).sum(1) / w1.sum()
    order = np.argsort(res1)
    cands, seen = [], set()
    for j in order[:600]:
        ci = int(bank.meta[j, 0])
        if ci in seen:
            continue
        seen.add(ci); cands.append(int(j))
        if len(cands) >= topk:
            break
    best, per_clip = None, {}
    for j in cands:
        ci, a1 = int(bank.meta[j, 0]), float(bank.meta[j, 1])
        Lc = len(bank.clips[ci][1])
        for da in (-1.0, 0.0, 1.0):
            for f in fgrid:
                a0 = a1 + da - 30 * (1 - f)
                if a0 < -0.5 or a0 + 60 > Lc + 0.5:
                    continue
                am = a1 + da
                pred = np.stack([bank.seg(ci, a0, am) / 30, bank.seg(ci, am, am + 30) / 30, bank.seg(ci, am + 30, a0 + 60) / 30])
                if (pred <= 0).any():
                    continue
                Rr = Dt - 10 * np.log10(pred)
                g = (Rr * W).sum(0) / W.sum(0)
                wg = W.sum(0)
                Gg = LO.T @ (LO * wg[:, None])
                g_s = LO @ np.linalg.solve(Gg, LO.T @ (g * wg))
                res = np.sqrt(((Rr - g_s) ** 2 * W).sum() / W.sum())
                if ci not in per_clip or res < per_clip[ci]:
                    per_clip[ci] = res
                if best is None or res < best[0]:
                    best = (res, ci, a0, f, Lc)
    if best is None:
        return None
    others = sorted(v for c, v in per_clip.items() if c != best[1])
    return dict(res=best[0], clip=best[1], a=best[2], f=best[3], L=best[4], k=k, second=others[0] if others else np.nan,
                nrel=int((w1 > 0.5).sum()))
