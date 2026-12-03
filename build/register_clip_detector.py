"""Register the CLIP-based synthetic-image detector as a Unity Catalog model, ready for Model Serving.

Detector: Cozzolino et al., "Raising the Bar of AI-generated Image Detection with CLIP" (CVPRW 2024), model
`clipdet_latent10k_plus` from https://github.com/grip-unina/ClipBased-SyntheticImageDetection (Apache-2.0).
Backbone: OpenCLIP ViT-L/14, LAION CommonPool weights (MIT), final projection removed. Head: one linear layer.

Inputs (made once with build/clipdet_port.py):
  visual_fp16.pt   the ViT-L/14 *visual* tower state dict, stored in 16-bit (cast back to 32-bit on load)
  head_state.pt    {"fc.weight", "fc.bias"} from the authors' weights/clipdet_latent10k_plus/weights.pth

Usage: python build/register_clip_detector.py <dir with visual_fp16.pt and head_state.pt> <experiment path>
Then create the endpoint with scale-to-zero OFF (a cold ViT-L/14 is slow to load).
"""
import os
import sys

import mlflow
import mlflow.pyfunc
from mlflow.models.signature import ModelSignature
from mlflow.types import ColSpec, Schema

SRC, EXPERIMENT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))


class ClipDet(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import sys as _sys
        import torch
        torch.set_num_threads(4)
        _sys.path.insert(0, os.path.dirname(context.artifacts["port"]))
        import clipdet_port as P
        vis = torch.load(context.artifacts["visual"], map_location="cpu")
        vis = {k: (v.float() if v.is_floating_point() else v) for k, v in vis.items()}
        head = torch.load(context.artifacts["head"], map_location="cpu")
        self.P = P
        self.visual, self.fc = P.build(vis, head)

    def predict(self, context, model_input, params=None):
        import base64
        import io
        from PIL import Image
        imgs = [Image.open(io.BytesIO(base64.b64decode(b))) for b in model_input["image_b64"]]
        return [float(x) for x in self.P.score(self.visual, self.fc, imgs)]


mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
sig = ModelSignature(Schema([ColSpec("string", "image_b64")]), Schema([ColSpec("double", "llr")]))
with mlflow.start_run():
    info = mlflow.pyfunc.log_model(
        "clipdet", python_model=ClipDet(),
        artifacts={"visual": os.path.join(SRC, "visual_fp16.pt"), "head": os.path.join(SRC, "head_state.pt"),
                   "port": os.path.join(HERE, "clipdet_port.py")},
        pip_requirements=["mlflow==3.16.0", "torch", "torchvision", "open_clip_torch", "pillow", "numpy<2"],
        signature=sig, registered_model_name="image_authenticity.workbench.clip_detector")
    print("REGISTERED", info.registered_model_version)
