"""Convert the 16 VTUAD v1.3.2 strict background recordings to 2-second band power (the ambient additions).

The notebook converts the vessel archive itself, but reads the background recordings from pre-computed files
`vtuad_bands/bgclip_<n>__<hull>__background.npy`. This script produces exactly those files with the same conversion
as the notebook and the organisers' starter notebook: non-overlapping 2-s segments, mean removed, Hann one-sided
periodogram (density), power summed over each deci-decade band (centres 10**(1.5 + 0.1 k) Hz, edges x10**-+0.05),
first channel, no calibration.

Download first (public, CC BY 4.0, Zenodo record 23037895):
  curl -L -o vtuad_strict_wav_background.zip https://zenodo.org/api/records/23037895/files/vtuad_strict_wav_background.zip/content
  curl -L -o registry_anonymized.csv https://zenodo.org/api/records/23037895/files/registry_anonymized.csv/content

usage: python tools/vtuad_background_bands.py --zip vtuad_strict_wav_background.zip --registry registry_anonymized.csv --out vtuad_bands
Then put the folder `vtuad_bands/` (with the vessel files the notebook builds, or let the notebook build those) in the
notebook's input folder.
"""
import argparse, io, os, re, wave, zipfile
import numpy as np
import pandas as pd
from scipy.signal import periodogram

NB = 25
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(NB))


def band_power_2s(x, fs):
    seg = int(2 * fs)
    nseg = x.size // seg
    fr, psd = periodogram(x[:nseg * seg].reshape(nseg, seg), fs=fs, window='hann', detrend='constant',
                          return_onesided=True, scaling='density', axis=1)
    df = fr[1] - fr[0]
    P = np.full((nseg, NB), np.nan)
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
        sel = (fr >= lo) & (fr < hi)
        if hi <= fs / 2 and sel.any():
            P[:, b] = psd[:, sel].sum(1) * df
    return P


def wav_to_float(raw):
    with wave.open(io.BytesIO(raw)) as w:
        fs, nch, sw, nfr = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        fr = w.readframes(nfr)
    if sw == 3:
        a = np.frombuffer(fr, np.uint8).reshape(-1, 3)
        x = (a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8) | (a[:, 2].astype(np.int32) << 16))
        x = np.where(x >= 2 ** 23, x - 2 ** 24, x).astype(np.float64)
    else:
        x = np.frombuffer(fr, {1: np.uint8, 2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    if nch > 1:
        x = x.reshape(-1, nch)[:, 0]
    return x / float(2 ** (8 * sw - 1)), fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True, help='vtuad_strict_wav_background.zip')
    ap.add_argument('--registry', required=True, help='registry_anonymized.csv from the same Zenodo record')
    ap.add_argument('--out', default='vtuad_bands')
    ap.add_argument('--only', type=int, default=None, help='convert only this background number (for checking)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reg = pd.read_csv(a.registry)
    reg = reg[reg['path'].str.contains('/background/')]
    hull = {int(n): h for n, h in zip(reg['path'].str.extract(r'background/(\d+)\.wav')[0], reg['hull_id'])}
    with zipfile.ZipFile(a.zip) as z:
        for name in sorted(n for n in z.namelist() if '/background/' in n and n.endswith('.wav')):
            n = int(re.search(r'(\d+)\.wav$', name).group(1))
            if a.only is not None and n != a.only:
                continue
            x, fs = wav_to_float(z.read(name))
            P = band_power_2s(x, fs)
            h = hull.get(n)
            h = h if isinstance(h, str) and h else f'B{n}'   # background recordings have no hull id: named B<n>
            out = os.path.join(a.out, f'bgclip_{n}__{h}__background.npy')
            np.save(out, P.astype(np.float32))
            print(name, fs, P.shape, '->', out, flush=True)


if __name__ == '__main__':
    main()
