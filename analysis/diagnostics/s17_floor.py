# Fingerprint test: public MSE of each past submission vs its MSE on a simulated world (same windows for all models).
# If public = a * MSE_world + K with a ~ 1, the test behaves like that world plus a constant extra error K shared by
# every model.
exec(open('D:/Zindi/work/s15_lib.py', encoding='utf-8').read())
def ld(path, opts):
    for L_, a_ in opts:
        try:
            return load(path, L_, a_)
        except Exception:
            pass
    raise RuntimeError(path)
Sd = 'D:/Zindi/submissions'
M = {'sim9': [ld(f'{Sd}/model_seed42_sim9.zip', [(8, 0.0)])],
     'sim10': [ld(f'{Sd}/model_seed42_sim10.zip', [(8, 0.0), (8, 0.5)])],
     'sim11': [ld(f'{Sd}/model_seed42_sim11.zip', [(8, 0.0), (8, 0.5)]), ld(f'{Sd}/model_seed43_sim11.zip', [(8, 0.0), (8, 0.5)])],
     'sim12': [ld(f'{Sd}/model_seed42_sim12.zip', [(8, 0.0), (8, 0.5)]), ld(f'{Sd}/model_seed43_sim12.zip', [(8, 0.0), (8, 0.5)])],
     'sim13': [N13], 'sim15': [N16, N20],
     'sim16': [ld(f'{Sd}/model_seed44_sim16_L16.zip', [(16, 0.5)]), ld(f'{Sd}/model_seed45_sim16_L20.zip', [(20, 0.5)])]}
PUB = {'sim9': 0.9877, 'sim10': 0.9885, 'sim11': 0.9903, 'sim12': 0.99048, 'sim13': 0.9916, 'sim15': 0.99202, 'sim16': 0.9919}
def pred(nets, X):
    out = []
    for n_ in nets:
        CFG['AUX_D'] = 0.5 if getattr(n_, 'cell_d', None) is not None else 0.0
        out.append(fw(X, [n_])[0])
    return np.mean(out, 0)
for wname in ('sim13+sim15', 'sim13+sim16', 'sim13+sim14'):
    X, y, _ = world({}, n=12000, seed=9500, split='all', preset=wname)
    mw = {k: np.mean((np.clip(pred(v, X), 0, 1) - y) ** 2) for k, v in M.items()}
    K_ = list(PUB); a_, b_ = np.polyfit([mw[k] for k in K_], [(1 - PUB[k]) ** 2 for k in K_], 1)
    print(f'world {wname}: fit public MSE = {a_:.2f} x world MSE + {b_:.2e}  (K as RMSE {np.sqrt(max(b_, 0)):.4f})')
    for k in K_:
        pm = (1 - PUB[k]) ** 2
        print(f'   {k:6s} world RMSE {np.sqrt(mw[k]):.5f} | public RMSE {np.sqrt(pm):.5f} | fitted {np.sqrt(a_ * mw[k] + b_):.5f} | public - world MSE {pm - mw[k]:+.2e}', flush=True)
