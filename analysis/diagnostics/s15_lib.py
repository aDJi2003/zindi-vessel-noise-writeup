import os, sys, json, glob
os.environ['VESSEL_CFG'] = json.dumps({"SIM_PRESET": "sim13+sim15", "D_MODEL": 320, "LAYERS": 16, "HEADS": 8, "FF": 1280, "AUX_D": 0.5})
import torch, numpy as np, pandas as pd
src = open('D:/Zindi/kaggle_pack/vessel_noise_kaggle.py', encoding='utf-8').read()
exec(compile(src.split('# %% [markdown]\n# ## 5.')[0], 'nb', 'exec'))
torch.set_num_threads(8)
def load(path, layers, aux=0.5):
    CFG['LAYERS'] = layers; CFG['AUX_D'] = aux
    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location='cpu')); n_.eval()
    return n_
N16 = load('D:/Zindi/submissions/model_seed42_sim15_L16.zip', 16)
N20 = load('D:/Zindi/submissions/model_seed43_sim15_L20.zip', 20)
N13 = load('D:/Zindi/submissions/model_seed42_sim13.zip', 12)
def fw(X, nets, bs=500, aux=False):
    out = []
    for i in range(0, len(X), bs):
        x, m, w = featurize(X[i:i + bs])
        with torch.no_grad():
            r = [n_(x, m, aux=True) for n_ in nets]
            f = torch.stack([torch.sigmoid(q[0]) for q in r]).mean(0)
            fd = torch.stack([torch.sigmoid(q[2]) for q in r]).mean(0) if aux else torch.zeros_like(f)
        out.append(((f * w).sum((1, 2)), f, w, fd))
    return tuple(torch.cat([o[k] for o in out]).numpy() for k in range(4))
t = pd.read_csv('D:/Zindi/Test.csv', dtype={'ID': str})
Xt = torch.tensor(t.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 15, 25))
BASE = dict(SIM)
def world(upd, n=3000, seed=77, split='seen', preset=None):
    SIM.clear(); SIM.update(_SIM_BASE)
    if preset:
        for nm_ in preset.split('+'): SIM.update(SIM_PRESETS[nm_])
    else:
        SIM.update(BASE)
    SIM.update(upd)
    sim = Simulator(split, DEV); g = torch.Generator(); g.manual_seed(seed)
    X, y, _ = sim.batch(n, g)
    out = (X, y.numpy(), sim.last_frac_d)
    SIM.clear(); SIM.update(BASE)
    return out
