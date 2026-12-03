"""Port of the CLIP-based synthetic image detector (Cozzolino et al., CVPRW 2024, 'clipdet_latent10k_plus').

Backbone: OpenCLIP ViT-L/14 (LAION CommonPool, MIT) with the final projection removed, features L2-normalised.
Head: one linear layer (1024 -> 1). Output is a log-likelihood ratio: above 0 means "synthetic".
Preprocessing: resize short side to 224 (bicubic), centre crop 224, CLIP mean/std. Same as the authors' main.py.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def build(visual_state: dict, head_state: dict):
    import open_clip
    m = open_clip.create_model("ViT-L-14", pretrained=None)
    visual = m.visual
    visual.load_state_dict(visual_state, strict=True)
    visual.proj = None                                   # "next to last" features, as in the authors' code
    fc = torch.nn.Linear(1024, 1)
    fc.load_state_dict({"weight": head_state["fc.weight"], "bias": head_state["fc.bias"]})
    return visual.eval(), fc.eval()


def preprocess(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB")
    w, h = img.size                                       # torchvision Resize(224): short side -> 224, long side truncated
    if (w <= h and w == 224) or (h <= w and h == 224):
        pass
    elif w < h:
        img = img.resize((224, int(224 * h / w)), Image.BICUBIC)
    else:
        img = img.resize((int(224 * w / h), 224), Image.BICUBIC)
    w, h = img.size
    left, top = int(round((w - 224) / 2.0)), int(round((h - 224) / 2.0))
    img = img.crop((left, top, left + 224, top + 224))
    a = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (a - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)


@torch.no_grad()
def score(visual, fc, imgs):
    x = torch.stack([preprocess(i) for i in imgs])
    f = F.normalize(visual(x), dim=-1)
    return fc(f)[:, 0].numpy()
