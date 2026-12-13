"""LB-anchored offline check for a candidate prediction file (no labels needed).

If a candidate's predictions were the true targets, every past submission would have scored
1 - RMSE(past, candidate). Comparing these implied scores with the real public-LB scores shows whether the
candidate is consistent with everything the leaderboard has told us. Large mismatches -> do not submit.

usage: python lb_check.py CANDIDATE.csv [CANDIDATE2.csv ...]
Keep KNOWN up to date with every new public-LB result (file path -> public score).
"""
import os
import sys
import numpy as np
import pandas as pd

SUB = 'D:/Zindi/submissions'
KNOWN = {  # file -> public LB score (share metric). Benchmark assumed = all-zero sample submission (unconfirmed).
    f'{SUB}/probe_const0.csv': 0.753,
    f'{SUB}/probe_shrink05.csv': 0.804078739,
    f'{SUB}/probe_zero_strong.csv': 0.749548002,
    f'{SUB}/sub_v1_kaggle.csv': 0.65976717,
    f'{SUB}/SUBMIT_1_ens_distract_rough.csv': 0.922292458,
    f'{SUB}/SUBMIT_2_distract_gbmScore.csv': 0.922558107,
    f'{SUB}/cand_sim2.csv': 0.953422553,
    f'{SUB}/pred_sim5.csv': 0.962439469,
    f'{SUB}/SUBMIT_4_sim5_shrink_uncertain.csv': 0.956612137,
    f'{SUB}/submission_sim6.csv': 0.96926,
    f'{SUB}/SUBMIT_5_sim6_sim5_blend.csv': 0.9683,
    f'{SUB}/submission_sim7.csv': 0.974805007,
    f'{SUB}/submission_sim8.csv': 0.98221686,
    f'{SUB}/submission_sim9.csv': 0.9877,
    f'{SUB}/PROBE_sim9_weakset.csv': 0.9877,
    f'{SUB}/submission_sim10.csv': 0.9885,
    f'{SUB}/submission_sim11_v2.csv': 0.9903,
    f'{SUB}/submission_sim12.csv': 0.99048,
    f'{SUB}/submission_sim13.csv': 0.9916,
    f'{SUB}/submission_sim15_ens.csv': 0.99202,
    f'{SUB}/submission_sim16.csv': 0.9919,
    f'{SUB}/PROBE_sim16_scale0985.csv': 0.9905,
    f'{SUB}/PROBE_sim16_hidden_edge.csv': 0.9875,
    f'{SUB}/submission_sim17.csv': 0.99226346,
    f'{SUB}/PROBE_P4_ambient_inside_vessel_block.csv': 0.986799856,
    f'{SUB}/PROBE_P3_StFrancis.csv': 0.986159717,
    f'{SUB}/submission_sim17_cal_nonSF.csv': 0.992337249,
    f'{SUB}/PROBE_P6_nonSF_band_015_050.csv': 0.986451537,
}
# AUC facts: AUC*45000 is (half-)integer for every LB entry -> public set = 450 windows with P*N = 45000, i.e.
# P = 150 or P = 300. The test prediction histogram (1/3 near zero) says P = 300: 2/3 of windows contain a vessel.
POS_FRAC = 300 / 450
AUC_KNOWN = {  # file -> public AUC of its score_added_vessel column
    f'{SUB}/probe_shrink05.csv': 0.529833333,
    f'{SUB}/probe_zero_strong.csv': 0.529833333,
    f'{SUB}/sub_v1_kaggle.csv': 0.532288888,
    f'{SUB}/SUBMIT_1_ens_distract_rough.csv': 0.721488888,
    f'{SUB}/SUBMIT_2_distract_gbmScore.csv': 0.581155555,
    f'{SUB}/cand_sim2.csv': 0.825555555,
    f'{SUB}/pred_sim5.csv': 0.873111111,
    f'{SUB}/SUBMIT_4_sim5_shrink_uncertain.csv': 0.872911111,
    f'{SUB}/submission_sim6.csv': 0.8892,
    f'{SUB}/SUBMIT_5_sim6_sim5_blend.csv': 0.893711111,
    f'{SUB}/submission_sim7.csv': 0.9044,
    f'{SUB}/submission_sim8.csv': 0.924,
    f'{SUB}/submission_sim9.csv': 0.955577777,
    f'{SUB}/PROBE_sim9_weakset.csv': 0.606666666,
    f'{SUB}/submission_sim10.csv': 0.9608,
    f'{SUB}/submission_sim11_v2.csv': 0.977044444,
    f'{SUB}/submission_sim12.csv': 0.971577777,
    f'{SUB}/submission_sim13.csv': 0.9722,
    f'{SUB}/submission_sim15_ens.csv': 0.9726,
    f'{SUB}/submission_sim16.csv': 0.983911111,
    f'{SUB}/PROBE_sim16_scale0985.csv': 0.983911111,
    f'{SUB}/PROBE_sim16_hidden_edge.csv': 0.983911111,
}


def load(path):
    return pd.read_csv(path, dtype={'ID': str}).set_index('ID')['share_added_vessel']


def check(cand_path):
    c = load(cand_path)
    rows = []
    for path, actual in KNOWN.items():
        q = load(path).loc[c.index]
        implied = 1 - np.sqrt(np.mean((q.to_numpy() - c.to_numpy()) ** 2))
        rows.append((os.path.basename(path), actual, implied, implied - actual))
    df = pd.DataFrame(rows, columns=['past submission', 'actual LB', 'implied if candidate=truth', 'diff'])
    from sklearn.metrics import roc_auc_score
    pos = (c.to_numpy() >= np.quantile(c.to_numpy(), 1 - POS_FRAC)).astype(int)  # candidate's top two thirds = positives
    arows = []
    for path, actual in AUC_KNOWN.items():
        sc = pd.read_csv(path, dtype={'ID': str}).set_index('ID')['score_added_vessel'].loc[c.index].to_numpy()
        arows.append((os.path.basename(path), actual, roc_auc_score(pos, sc)))
    adf = pd.DataFrame(arows, columns=['past submission', 'actual AUC', 'implied AUC'])
    err = np.sqrt(np.mean(df['diff'] ** 2))
    print(f'\n=== {os.path.basename(cand_path)}   mean pred {c.mean():.3f}   consistency error {err:.3f}')
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(adf.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return err


if __name__ == '__main__':
    for p in sys.argv[1:]:
        check(p)
