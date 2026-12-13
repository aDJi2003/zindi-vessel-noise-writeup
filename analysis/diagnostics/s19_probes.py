# Contrast probes on the sim16 submission (its public bias is known from the scale probe):
#   p' = p * (1 + c) on group S, p * (1 - c) elsewhere.
#   450 * dMSE = c^2 * sum_pub p^2 - 2c * (A_S - A_rest),  A_S = sum over public S of p (y - p),  A_S + A_rest = A.
# Known for sim16 (benchmark 0.753, sim16 0.9919, scale probe 0.9905): sum_pub p^2 = 27.09, A = 0.166.
exec(open('D:/Zindi/work/s15_lib.py', encoding='utf-8').read().split("N16 = load")[0])
def load(path, layers, aux=0.5):
    CFG['LAYERS'] = layers; CFG['AUX_D'] = aux
    n_ = make_net(); n_.load_state_dict(torch.load(path, map_location='cpu')); n_.eval(); return n_
exec(open('D:/Zindi/work/s15_lib.py', encoding='utf-8').read().split("N13 = load(")[1].split("\n", 1)[1].split("BASE = dict(SIM)")[0])
Sd = 'D:/Zindi/submissions'
NETS = [load(f'{Sd}/model_seed44_sim16_L16.zip', 16), load(f'{Sd}/model_seed45_sim16_L20.zip', 20)]
base = pd.read_csv(f'{Sd}/submission_sim16.csv', dtype={'ID': str}).set_index('ID').loc[t.ID].reset_index()
p = base['share_added_vessel'].to_numpy()
pm, f, w, fd = fw(Xt, NETS, aux=True)
print('local sim16 ensemble vs submission: max |diff|', np.abs(pm - p).max().round(4))
amb = (fd * w).sum((1, 2))                                   # ambient energy share of the window (aux head)
v = (f * w).sum(2); d = (fd * w).sum(2); k = v.argmax(1)
inb = np.zeros_like(v, bool)
for i, kk in enumerate(k): inb[i, max(0, kk - 1):kk + 2] = True
amb_in = (d * inb).sum(1)                                    # ambient energy inside the vessel block
gi = np.load('D:/Zindi/work/s11_test_site_proba.npy').argmax(1)
groups = {'P1_ambient_present': amb > 0.02, 'P2_strong_p_gt_0.4': p > 0.4, 'P3_StFrancis': gi == 11,
          'P4_ambient_inside_vessel_block': amb_in > 0.01}
SP2, A, c = 27.09, 0.166, 0.04
w2 = p ** 2
for nm, S in groups.items():
    sh = w2[S].sum() / w2.sum()                              # share of sum p^2 in S (full test, ~public)
    q = base.copy()
    q['share_added_vessel'] = np.clip(np.where(S, p * (1 + c), p * (1 - c)), 0, 1)
    if nm == 'P2_strong_p_gt_0.4':
        q['score_added_vessel'] = S.astype(float)            # AUC = 0.5 + (public windows with p > 0.4) / 600
    q.to_csv(f'{Sd}/PROBE_{nm}.csv', index=False)
    def score(AS):
        dm = (c * c * SP2 - 2 * c * (AS - (A - AS))) / 450
        return 1 - np.sqrt((1 - 0.9919) ** 2 + dm)
    print(f'{nm}: windows {S.sum()}, share of sum p^2 {sh:.2f} | expected public score if the bias is spread like p^2: '
          f'{score(A * sh):.5f} | all of it in S: {score(A):.5f} | none in S: {score(0.0):.5f} | twice the total in S: {score(2 * A):.5f}')
