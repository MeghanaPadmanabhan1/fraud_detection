# Work host paths are used as written; set them for your machine (images, repo root, weights). Written for this analysis; see evidence/11_ai_detection_matched_real_devices.md.
import os, sys, json, time, shutil
import numpy as np, torch
from PIL import Image
ROOT = '/tmp/clipdet/main'; sys.path.insert(0, ROOT); sys.path.insert(0, '/tmp/clipdet')
from image_authenticity import detectors  # noqa
from image_authenticity.core import build
from image_authenticity.detectors import _util
from image_authenticity.workbench import checks
import clipdet_port as P
from safetensors.torch import load_file
V2 = '/tmp/clipdet/v2'; shutil.rmtree(V2, ignore_errors=True)
for v in ('orig', 'social', 'norm'): os.makedirs(f'{V2}/{v}')
EXCL = {0, 8, 1, 2, 6, 9, 12, 24, 27, 7, 16, 20, 25, 45, 51, 53, 56, 57, 65}
dev = json.load(open('/tmp/clipdet/real_dev/index.json'))
items = [i for i in json.load(open(f'{ROOT}/wb_data/ml_v1/items.json')) if i['label'] == 1]       # the 52 AI images, unchanged
for n, r in enumerate(dev):
    if n in EXCL: continue
    items.append(dict(id='dev_%03d' % n, label=0, group='real_device:' + r['category'], origin=r['page'], licence=r['licence'], src='/tmp/clipdet/real_dev/' + r['file']))
def save_jpeg(im, path, q): im.save(path, 'JPEG', quality=q)
paths = {'orig': [], 'social': [], 'norm': []}
for it in items:
    if it['label'] == 1:
        for v in paths: paths[v].append(f"{ROOT}/wb_data/ml_v1/{v}/" + os.path.basename(it[v]))      # AI views already built the same way
    else:
        dst = f"{V2}/orig/{it['id']}.jpg"; shutil.copy(it['src'], dst); im = Image.open(it['src']).convert('RGB'); paths['orig'].append(dst)
        s = im.copy()
        if max(s.size) > 1024:
            f = 1024 / max(s.size); s = s.resize((round(s.width * f), round(s.height * f)), Image.LANCZOS)
        d = f"{V2}/social/{it['id']}.jpg"; save_jpeg(s, d, 70); paths['social'].append(d)
        side = min(im.size); l, t = (im.width - side) // 2, (im.height - side) // 2
        n_ = im.crop((l, t, l + side, t + side)).resize((768, 768), Image.LANCZOS)
        d = f"{V2}/norm/{it['id']}.jpg"; save_jpeg(n_, d, 75); paths['norm'].append(d)
print(len(items), 'items;', sum(i['label'] for i in items), 'AI,', sum(1 - i['label'] for i in items), 'real devices', flush=True)
torch.set_num_threads(4)
vis = load_file('/tmp/clipdet/backbone.safetensors'); vis = {k[7:]: v for k, v in vis.items() if k.startswith('visual.')}
head = torch.load('/tmp/clipdet/head_state.pt'); visual, fc = P.build(vis, head)
DET = {"ela": ("ela_local", "ela_heatmap_v1"), "jpeg_ghost": ("jpeg_ghost", "jpeg_ghost_v1"), "noise": ("noise", "noise_residual_v1"),
       "copy_move_orb": ("copy_move", "orb_v1"), "copy_move_sift": ("copy_move", "sift_v1"), "spectral_fft": ("spectral", "fft_radial_v1"),
       "spectral_dct": ("spectral", "dct_stats_v1"), "ela_uniformity": ("ela_global", "ela_uniformity_v1")}
dets = {k: build(*v) for k, v in DET.items()}
out = {'ids': [i['id'] for i in items], 'label': [i['label'] for i in items], 'group': [i['group'] for i in items]}
for variant, ps in paths.items():
    t0 = time.time(); R = {k: [] for k in ['clip'] + list(DET) + ['upscale', 'recapture', 'aspect_probe', 'bytes_per_pixel_probe']}
    for k in range(0, len(ps), 8): R['clip'] += [float(x) for x in P.score(visual, fc, [Image.open(p) for p in ps[k:k + 8]])]
    for p in ps:
        raw = open(p, 'rb').read(); img = _util.decode_bgr(raw)
        for k, d in dets.items():
            s = d.analyze(img, raw, {}).score; R[k].append(float(s) if s is not None else 0.0)
        meta = checks.read_metadata(raw); R['upscale'].append(checks.upscale_check(img)['score']); R['recapture'].append(checks.recapture_check(img, meta)['score'])
        h, w = img.shape[:2]; R['aspect_probe'].append(abs(float(np.log(w / h)))); R['bytes_per_pixel_probe'].append(len(raw) / (w * h))
    out[variant] = R; print(variant, 'scored in', round(time.time() - t0), 's', flush=True)
json.dump(out, open('/tmp/clipdet/v2/scores_v2.json', 'w'))
