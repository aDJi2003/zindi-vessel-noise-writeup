"""Builds writeup/writeup.pdf (A4, one column, ~3 cm margins, 10.5 pt serif) from numbers.json and figs/*.png."""
import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether

ROOT = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(ROOT, 'numbers.json')))
FIG = os.path.join(ROOT, 'figs')
body = ParagraphStyle('b', fontName='Times-Roman', fontSize=10.5, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=4)
small = ParagraphStyle('s', parent=body, fontSize=8.8, leading=10.4, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle('h1', fontName='Times-Bold', fontSize=12.5, leading=15, spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle('h2', fontName='Times-Bold', fontSize=10.8, leading=13, spaceBefore=5, spaceAfter=2)
title = ParagraphStyle('t', fontName='Times-Bold', fontSize=15, leading=18, alignment=TA_CENTER, spaceAfter=4)
sub = ParagraphStyle('st', fontName='Times-Roman', fontSize=10, leading=12, alignment=TA_CENTER, spaceAfter=8)
f = lambda x, d=4: f'{x:.{d}f}'
E = []
P = lambda t, s=body: E.append(Paragraph(t, s))


def fig(name, width_cm, caption):
    from PIL import Image as PI
    im = PI.open(os.path.join(FIG, name)); w, h = im.size
    E.append(KeepTogether([Image(os.path.join(FIG, name), width=width_cm * cm, height=width_cm * cm * h / w), Paragraph(caption, small)]))


def table(rows, widths, caption):
    t = Table(rows, colWidths=[w * cm for w in widths])
    t.setStyle(TableStyle([('FONT', (0, 0), (-1, -1), 'Times-Roman', 8.8), ('FONT', (0, 0), (-1, 0), 'Times-Bold', 8.8),
                           ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black), ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
                           ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black), ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
                           ('TOPPADDING', (0, 0), (-1, -1), 1.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5)]))
    E.append(KeepTogether([t, Spacer(1, 3), Paragraph(caption, small)]))


C = N['control_real_background']; T = N['transfer_unseen_clips']
HO = json.load(open(os.path.join(ROOT, 'holdout.json'))) if os.path.exists(os.path.join(ROOT, 'holdout.json')) else None
REPO = 'https://github.com/aDJi2003/zindi-vessel-noise-writeup'
# leaderboard fingerprint: RMSE of eight successive models on one fixed simulated world (sim15 configuration, 16,000 windows;
# analysis/diagnostics/s17_null.py) versus their public scores (450 public windows)
FP = [('sim9', 0.0105, 0.9877), ('sim10', 0.0091, 0.9885), ('sim11', 0.0071, 0.9903), ('sim12', 0.0069, 0.99048), ('sim13', 0.0061, 0.9916),
      ('sim15', 0.0054, 0.99202), ('sim16', 0.0054, 0.9919), ('sim17', 0.0052, 0.99226)]
CAL = dict(a=1.121, K=3.28e-5, resid=0.0003, K_frac=0.55)
NB = len(N['occlusion_bands']); cen = [10 ** (1.5 + 0.1 * k) for k in range(NB)]
ob = N['occlusion_bands']; bmin = min(range(NB), key=lambda k: ob[k])
hz = lambda v: f'{v:.0f} Hz' if v < 1000 else f'{v / 1000:.1f} kHz'
OF = N['occlusion_features']; R = N['by_recorder']
rmin = min(R, key=lambda r: r['model']); rmax = max(R, key=lambda r: r['model'])
fo = N['failure_overlap']; npos = sum(x['n'] for x in fo)

P('Synthetic supervision for controlled vessel additions on real South African backgrounds: '
  'what transfers, what fails, and how to tell', title)
P(f'Underwater Vessel Noise Challenge (Zindi), research write-up &middot; Zindi user ygpentingkeisi &middot; code: {REPO}', sub)

P('Summary', h1)
ho_txt = ''
if HO:
    h11 = HO['sim10 (trained on training periods only)']
    ho_txt = (f' An earlier model that never saw the validation periods scores {f(h11["rmse_unseen_periods"])} on them versus '
              f'{f(h11["rmse_seen_periods"])} on its training periods, a difference that is not significant and also appears for models that saw both.')
P(f'We estimate the energy share of a controlled vessel-passage addition in 15-minute, 25-band windows with a minute-token '
  f'transformer trained only on synthetic mixtures: released South African (SA) background windows plus VTUAD v1.3.2 vessel '
  f'and ambient excerpts, converted exactly as in the organisers\' starter notebook. On {N["heldout_n"]:,} windows built from '
  f'real SA background periods reserved for validation, with known simulated additions, the final models reach RMSE '
  f'{f(N["model_rmse"])} (90% block-bootstrap interval {f(N["model_rmse_ci90"][0])}&ndash;{f(N["model_rmse_ci90"][1])}); a calibrated '
  f'received-energy baseline reaches {f(N["baseline_rmse"])} and predicting zero {f(N["zero_rmse"])}.{ho_txt} The best public-leaderboard '
  f'score was 0.99242 (RMSE 0.0076). Each prediction is an energy-weighted sum of per-cell fractions, so it comes with a '
  f'minute&times;band attribution map. We report three failures that matter for monitoring: passages hidden under stronger '
  f'ambient sound; vessels outside the 22 reference vessels used in training, which the model largely misses (RMSE '
  f'{f(T["rmse_other"], 3)} versus {f(T["rmse_pool"])}); and a simulation-to-test gap that a leaderboard fingerprint of eight models '
  f'puts at about {100 * CAL["K_frac"]:.0f}% of the remaining public error. All outputs are relative energy shares; no calibrated '
  f'pressure, vessel count or vessel size is claimed.')

P('1. Problem, data and target', h1)
P('Each test window holds 15 minute positions &times; 25 deci-decade bands (centres 31.6 Hz&ndash;7.94 kHz) of a real SA '
  'background to which a controlled passage reference may have been added. The target is the added passage-reference energy '
  'divided by the total mixture energy over the observed minute-band cells, in linear units. The training release contains '
  'about 1.7 million unlabelled minute records from 17 recorder deployments at ten sites; no labelled windows exist, so '
  'supervision must be synthetic. External data (listed in the submission form): VTUAD v1.3.2 strict-interval clips '
  '(487 vessel clips) and its 16 strict background recordings (Zenodo, doi:10.5281/zenodo.23037895, CC BY 4.0; upstream data '
  'Ocean Networks Canada).')

P('2. Method', h1)
P('2.1 Simulator.', h2)
P('A training window is a released SA background window (15 consecutive minutes) plus simulated additions, generated on the GPU '
  'afresh at every step: in two thirds of windows a vessel excerpt (the share-bearing component), and in most windows one or two '
  'ambient excerpts from the VTUAD background recordings (energy that is present but not counted). Each excerpt is 2 minutes '
  'long, cut from a random point of its clip and placed at a random sub-minute offset. VTUAD audio was converted once into 2-s '
  'Hann-periodogram band powers (mean removed, starter-notebook method), and minute values are obtained by exact integration of '
  'the 2-s powers over each window minute. Each addition passes through a random relative channel: a smooth curve along the band '
  'axis (tilt, curvature and Legendre P3&ndash;P6 terms in dB, narrower for vessels than for ambient) plus independent per-band '
  'roughness with a log-uniform scale of 0.03&ndash;0.6 dB. Levels are drawn relative to the background energy (uniform '
  '&minus;25 to +6 dB for vessels). Missing minutes are imposed mainly at the window edges, at recorder-specific rates. Labels '
  'follow the challenge definition exactly (observed cells only). Broad randomisation of nuisance factors follows the '
  'domain-randomisation idea [1].')
P('2.2 Model.', h2)
P('Each minute is a token with 128 features: for every band, the level relative to the window\'s band median, the band median '
  'relative to the window median, the level relative to the band minimum, the linear excess over the band median, and the level '
  'relative to the window median; plus the minute\'s total level relative to the window, the window\'s absolute level and a '
  'missing-minute flag. A pre-LN transformer (width 320, 8 heads, 16 or 20 layers; 20.0 M and 24.9 M parameters) outputs for '
  'every minute-band cell the fraction of its energy attributed to the added vessel; the share is the energy-weighted sum of '
  'these fractions, consistent with the target definition by construction. A second cell head predicts the ambient fraction. '
  'Loss: share MSE + 0.5 &times; cell-fraction MSE + 0.01 &times; presence BCE + 0.5 &times; ambient-fraction MSE; AdamW, cosine '
  'schedule, EMA 0.999, 1,024 fresh windows per step. The submission averages the 16- and 20-layer models.')
P('2.3 Disclosure of test-informed design choices.', h2)
P('Several simulator settings were chosen by analysing the unlabelled <i>Test.csv</i> inputs and the public leaderboard, not '
  'training data alone: the restriction of vessel clips to 22 vessels (23 clips) whose spectra matched strong test blocks, and of '
  'ambient clips to 9 matched recordings; the widths of the channel model, the strength prior and the one-or-two-additions '
  'structure; the recorder mix and gap rates of the last stage; and leaderboard probes used for global or group-level rescaling '
  'of some submissions. The participant raised these choices with the organisers. Figure 1 shows their effect on the public '
  'score; Section 5 shows the price of the vessel restriction.')
fig('fig1_history.png', 14.0, '<b>Figure 1.</b> Public-leaderboard error (log scale) after each simulator change, one trained model '
    'or ensemble per step. The largest gains came from uncounted ambient additions, the 2-minute excerpt structure, smooth '
    'channels, the vessel reference set and exact minute integration.')

P('3. Evaluation on real backgrounds with known additions', h1)
P(f'Backgrounds are split into deterministic 3-day blocks per recorder; 12% of the blocks are validation periods. We drew '
  f'{N["heldout_n"]:,} windows from these periods only ({N["heldout_clusters"]} recorder&times;period clusters) and added simulated '
  f'passages with known shares. Uncertainty comes from a block bootstrap over clusters, which accounts for many windows sharing '
  f'one background period. The baseline is the energy above each band\'s quiet floor (median of the 8 quietest minutes) divided '
  f'by total energy, mapped to the share by binning on <i>training</i> periods.')
rows = [['estimator', 'RMSE', '90% interval'], ['predict zero', f(N['zero_rmse']), ''],
        ['received-energy baseline (calibrated)', f(N['baseline_rmse']), f'{f(N["baseline_rmse_ci90"][0])}-{f(N["baseline_rmse_ci90"][1])}'],
        ['minute-token transformer (final, sim18)', f(N['model_rmse']), f'{f(N["model_rmse_ci90"][0])}-{f(N["model_rmse_ci90"][1])}']]
table(rows, [7.2, 2.0, 3.0], '<b>Table 1.</b> Validation-period evaluation (synthetic additions on real SA backgrounds).')
if HO:
    P('<b>Is this a true hold-out?</b> The final-stage models were trained on all periods, so the validation periods are not '
      'unseen for them. An earlier model (sim10, 8 layers) was trained on training periods only, as confirmed in the run logs '
      'of sim10 and of its warm start sim9 (earlier stages used the same setting according to our notes, but their logs were not '
      'kept). Scoring each model in its own simulated world on new windows from training and from validation periods gives:')
    rows = [['models', 'training periods', 'validation periods', 'difference (90%)']]
    for k_, v in HO.items():
        rows.append([k_, f(v['rmse_seen_periods']), f(v['rmse_unseen_periods']), f'{v["diff_ci90"][0]:+.4f} to {v["diff_ci90"][1]:+.4f}'])
    table(rows, [6.4, 2.5, 2.7, 3.0], '<b>Table 2.</b> Period hold-out check (RMSE; difference = validation minus training, block bootstrap).')
    h10 = HO['sim10 (trained on training periods only)']; h18 = HO['sim18 (final, trained on all periods)']
    r10 = h10['rmse_unseen_periods'] / h10['rmse_seen_periods'] - 1; r18 = h18['rmse_unseen_periods'] / h18['rmse_seen_periods'] - 1
    P(f'For sim10 the unseen validation periods are {100 * r10:.0f}% harder, with an interval that includes zero. The final models, '
      f'for which both kinds of period are seen, show a similar {100 * r18:.0f}% difference, so the gap reflects the composition of '
      f'the validation periods rather than memorisation of training backgrounds. We therefore expect the final-model figures in Table 1 '
      f'to transfer to unseen periods of the same recorders.')
P(f'The baseline barely improves on predicting zero: received excess energy is dominated by uncounted ambient additions and natural '
  f'events. Model errors grow with the share up to about 0.1 and then stay near 0.007 (' +
  ', '.join(f'{b["bin"]}: {f(b["model"])}' for b in N['by_share']) + '); the mean bias is below 0.001 in magnitude in every bin. '
  f'Across recorders (Figure 2b) RMSE ranges from {f(rmin["model"])} ({rmin["name"]}) to {f(rmax["model"])} ({rmax["name"]}).')
fig('fig2_heldout.png', 15.0, '<b>Figure 2.</b> (a) RMSE by true share for the model and the received-energy baseline (log scale). '
    '(b) Model RMSE per recorder deployment with 90% block-bootstrap intervals over background periods.')

P('4. Acoustic evidence and interpretability', h1)
P('Because the model predicts a fraction for every minute-band cell, each prediction comes with an attribution map: the share of '
  'each cell\'s energy assigned to the added passage (a relative proxy, not calibrated pressure). Figure 3 aligns the observed '
  'band levels with the true and inferred maps for a clear passage, a weak passage next to a separate ambient event, and a '
  'failure in which the passage lies under a stronger ambient excerpt and is assigned to the ambient head.')
P(f'Occlusion (Figure 4; inputs set to zero, which is out of distribution, so magnitudes are upper bounds) shows that the model reads '
  f'<i>relative spectral contrasts within the window</i>: removing the level relative to the band median (+{OF["level vs band median"]:.3f} RMSE), '
  f'relative to the band minimum (+{OF["level vs band minimum"]:.3f}) or the band-median spectrum shape (+{OF["band median vs window median"]:.3f}) '
  f'destroys performance, while the linear excess (+{OF["linear excess over median"]:.4f}), the minute total level and the absolute level '
  f'(+{OF["absolute level"]:.1e}) are nearly unused. The model is therefore level-invariant, as intended for uncalibrated exports. No single '
  f'band carries the decision: occluding any band costs {min(ob):.2f}&ndash;{max(ob):.2f} RMSE, least for the lowest ({hz(cen[bmin])}) band even '
  f'though it carries a large part of the added energy (dashed line); the model uses the whole passage spectrum rather than one band.')
fig('fig3_examples.png', 15.0, '<b>Figure 3.</b> Observed levels and per-cell maps (true vessel share, inferred vessel share, inferred '
    'ambient share) for three validation-period windows; y = true share, pred = prediction. Bottom: a passage under stronger ambient sound.')
fig('fig4_interpret.png', 15.0, '<b>Figure 4.</b> Occlusion on 4,000 validation-period windows (16-layer model). (a) RMSE increase when one '
    'band\'s features are zeroed, with the band distribution of added vessel energy (dashed). (b) RMSE increase per feature group.')

P('5. Controls and failures', h1)
P(f'<b>Overlap with ambient.</b> When more than half of the passage energy lies under a stronger ambient excerpt, the RMSE rises to '
  f'{f(fo[-1]["rmse"])} (versus {f(fo[0]["rmse"])} without overlap) and the mean bias becomes negative ({fo[-1]["bias"]:+.4f}): the '
  f'model assigns part of the passage to the ambient. Windows with more than 20% overlap are {100 * (fo[2]["n"] + fo[3]["n"]) / npos:.0f}% '
  f'of positive windows but carry {100 * (fo[2]["share_of_mse"] + fo[3]["share_of_mse"]):.0f}% of the squared error.')
P(f'<b>Real backgrounds without additions.</b> On {C["n"]:,} validation-period windows with nothing added, the median predicted share '
  f'is {C["median"]:.4f}, the 99th percentile {C["q99"]:.4f}, and {100 * C["frac_gt_0p01"]:.1f}% exceed 0.01 (most at Richards Bay, '
  f'the busiest port). Real backgrounds contain natural ships, biology and weather, so these are not confirmed negatives; the numbers '
  f'bound how much natural activity is mistaken for a controlled addition.')
P(f'<b>Background order.</b> Time-reversing every background leaves the RMSE at {f(N["control_reversed_backgrounds_rmse"])} '
  f'(original {f(N["model_rmse"])}): results do not depend on memorised background sequences.')
P(f'<b>Transfer to unseen vessels.</b> When vessels are drawn from all 487 VTUAD clips, the model misses most passages from clips '
  f'outside its reference set (RMSE {f(T["rmse_other"], 3)}; mean prediction {100 * T["mean_pred_over_true_other"]:.0f}% of the true share) '
  f'but stays accurate on reference clips ({f(T["rmse_pool"])}). The vessel restriction bought leaderboard accuracy at the cost of '
  f'generality: it is not a general vessel detector, and claims about real, unseen ships would need training on broad vessel data.')
fig('fig5_failures.png', 15.0, '<b>Figure 5.</b> (a) RMSE versus the fraction of passage energy under stronger ambient sound. (b) Predicted '
    'share on validation-period windows with no addition. (c) Predicted versus true share for reference-set and unseen VTUAD vessels.')
P(f'<b>Simulation-to-test gap.</b> We scored eight successive models (8 to 20 layers) on one fixed simulated world and compared with '
  f'their public scores (Table 3). A linear fit gives public MSE &asymp; {CAL["a"]:.2f} &times; simulated MSE + '
  f'{CAL["K"] * 1e5:.1f}&times;10<super>-5</super>, with residuals below {CAL["resid"]} in score units. The constant is shared by all '
  f'models, so it is not a capacity limit, and for the best model it is about {100 * CAL["K_frac"]:.0f}% of the public MSE. Tested and '
  f'rejected as causes: time reversal and frequency shifts of the additions, wider or heavy-tailed channels, recorder mix and gap '
  f'rates, two simultaneous additions, and hidden energy in missing edge minutes. Group-level leaderboard probes located a small '
  f'under-prediction in strong, non-St-Francis windows with overlapping ambient, but the source of the constant remains unexplained, '
  f'a typical symptom of simulator misspecification [2]. Note that the public set has only 450 windows: with heavy-tailed errors, '
  f'a single public RMSE has a wide sampling interval, while paired differences between models are far more precise.')
rows = [['model', 'simulated RMSE', 'public RMSE']] + [[m, f(s_), f(1 - p_)] for m, s_, p_ in FP]
table(rows, [3.0, 3.0, 3.0], '<b>Table 3.</b> Leaderboard fingerprint: RMSE on one fixed simulated world versus public RMSE.')

P('6. Limitations', h1)
P('(i) All accuracy statements concern controlled additions; they do not show reliable monitoring of natural vessel noise. That '
  'would need real passages with independent ground truth (AIS-matched, with distance), evaluated on held-out stations. '
  '(ii) No station-level hold-out was trained; the period hold-out (Table 2) uses an earlier, weaker model generation. (iii) Levels are '
  'export units without calibration, so outputs are relative energy shares and attribution maps, not pressure. (iv) No vessel '
  'counts or sizes are estimated. (v) The test-informed choices (Section 2.3) make the model narrower than a general detector '
  '(Figure 5c).')
P('7. Reproducibility and efficiency', h1)
P(f'The repository ({REPO}) contains the training and inference notebook (including the VTUAD download and conversion), the '
  f'two-GPU launcher, the scripts that produce every figure and table of this write-up, the diagnostics, dependency versions and '
  f'instructions; the trained weights are attached to its release v1.0. SA data must be obtained from the challenge under its terms. '
  f'Seeds are fixed; GPU kernels are not bit-deterministic. Training takes about 10 h per stage on two NVIDIA T4 GPUs, with stages '
  f'warm-started (extra layers identity-initialised). Inference on the 1,500 test windows takes seconds on a CPU; the figures '
  f'are reproduced on a CPU in about 20 minutes.')
P('References', h1)
P('[1] Tobin J. et al. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. '
  'arXiv:1703.06907. [2] Cannon P., Ward D., Schmon S. M. (2022). Investigating the impact of model misspecification in neural '
  'simulation-based inference. arXiv:2209.01845. Data: VTUAD v1.3.2, Zenodo, doi:10.5281/zenodo.23037895 (CC BY 4.0; upstream '
  'Ocean Networks Canada). SA backgrounds: challenge data release, used under the challenge terms.', small)

doc = SimpleDocTemplate(os.path.join(ROOT, 'writeup.pdf'), pagesize=A4, leftMargin=2.6 * cm, rightMargin=2.6 * cm, topMargin=2.3 * cm,
                        bottomMargin=2.3 * cm, title='Synthetic supervision for controlled vessel additions', author='ygpentingkeisi')
doc.build(E)
print('built', os.path.join(ROOT, 'writeup.pdf'))
