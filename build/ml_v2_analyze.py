# Work host paths are used as written; set them for your machine (images, repo root, weights). Written for this analysis; see evidence/11_ai_detection_matched_real_devices.md.
import json, sys, numpy as np
sys.path.insert(0, '/tmp/clipdet/main')
from image_authenticity.workbench.catalog import STAGE_BY_ID
S = json.load(open('/tmp/clipdet/v2/scores_v2.json')); OLD = {v: json.load(open(f'/tmp/clipdet/main/wb_data/ml_v1/scores_{v}.json')) for v in ('orig', 'social', 'norm')}
oi = json.load(open('/tmp/clipdet/main/wb_data/ml_v1/items.json')); old_y = np.array([i['label'] for i in oi]); old_g = np.array([i['group'] for i in oi])
y = np.array(S['label']); g = np.array(S['group']); rng = np.random.default_rng(0)
def auc(s, y):
    p, n = s[y == 1], s[y == 0]; return float(((p[:, None] > n[None, :]).sum() + .5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))
def boot(s, y, B=1000):
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]; v = []
    for _ in range(B):
        idx = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]; v.append(auc(s[idx], y[idx]))
    return np.percentile(v, [2.5, 97.5])
amber = {k: v[0] for k, v in STAGE_BY_ID['s3']['params']['thresholds'].items()}; amber.update({k: v[0] for k, v in STAGE_BY_ID['s4']['params']['thresholds'].items()})
NAME = {'clip': 'CLIP detector (in the app, advisory)', 'ela': 'ELA', 'jpeg_ghost': 'JPEG ghost', 'noise': 'Noise residual', 'copy_move_orb': 'Copy-move ORB',
        'copy_move_sift': 'Copy-move SIFT', 'spectral_fft': 'Spectral FFT', 'spectral_dct': 'Spectral DCT', 'ela_uniformity': 'ELA uniformity',
        'upscale': 'Upscale', 'recapture': 'Recapture', 'aspect_probe': 'PROBE: aspect ratio only', 'bytes_per_pixel_probe': 'PROBE: bytes per pixel only'}
sets = {'ALL 52 AI vs 53 real devices': (y == 0) | (y == 1), 'GEMINI 30 AI vs 53 real devices': (y == 0) | np.isin(g, ['gemini_3_pro', 'gemini_3_1_flash', 'gemini_3_1_flash_lite']),
        'WEB-GENERATOR 22 AI vs 53 real devices': (y == 0) | (np.char.startswith(g.astype(str), 'web:'))}
out = {}; md = []
for sname, m in sets.items():
    md.append(f'\n### {sname}\n'); md.append('| Check | Original files | Forwarded and re-saved | Centre-cropped | Default threshold, original files: AI caught / real flagged |\n|---|---|---|---|---|')
    ym = y[m]
    for k, nm in NAME.items():
        cells = []; 
        for v in ('orig', 'social', 'norm'):
            s = np.array(S[v][k])[m]; a = auc(s, ym); lo, hi = boot(s, ym); cells.append(f'{a:.2f} [{lo:.2f}-{hi:.2f}]'); out[(sname, k, v)] = a
        s = np.array(S['orig'][k])[m]
        if k == 'clip': pred = s > 0
        elif k in amber: pred = s >= amber[k]
        else: pred = None
        op = f"{int(pred[ym == 1].sum())} of {int((ym == 1).sum())} / {int(pred[ym == 0].sum())} of {int((ym == 0).sum())}" if pred is not None else 'n/a'
        md.append(f'| {nm} | ' + ' | '.join(cells) + f' | {op} |')
# contrast with the old scenery-based negatives (same 52 AI images)
md.append('\n### For contrast: the same 52 AI images against the OLD 32 real photos (mostly scenery)\n'); md.append('| Check | Original files | Forwarded and re-saved | Centre-cropped |\n|---|---|---|---|')
oldmap = {'clip': 'clipdet_latent10k_plus'}
for k, nm in NAME.items():
    ok = oldmap.get(k, k); cells = []
    for v in ('orig', 'social', 'norm'):
        sc = np.array(OLD[v][ok]); cells.append(f'{auc(sc, old_y):.2f}'); out[('OLD', k, v)] = auc(sc, old_y)
    md.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
# CLIP by generator at LLR>0, original files
md.append('\n### CLIP detector, share of AI images flagged by generator (original files, LLR above 0)\n'); md.append('| Generator | Flagged |\n|---|---|')
s = np.array(S['orig']['clip'])
for grp in sorted(set(g[y == 1])): mm = (g == grp); md.append(f'| {grp} ({int(mm.sum())}) | {int((s[mm] > 0).sum())} of {int(mm.sum())} |')
md.append(f"| REAL devices ({int((y == 0).sum())}) | {int((s[y == 0] > 0).sum())} flagged |")
open('/tmp/clipdet/v2/results_v2.md', 'w').write('\n'.join(md)); print('\n'.join(md))
