import os
import torch
import torch4ms
from ultralytics import YOLO
from ultralytics.utils import torch_utils as tu
from experiments.yolo_ultralytics_smoke.run_yolo_ultralytics_smoke import _patch_ultralytics_collate

orig_update = tu.ModelEMA.update

def debug_update(self, model):
    bad = []
    for name, mod in self.ema.named_modules():
        for bname, bval in getattr(mod, '_buffers', {}).items():
            if bval is not None and not isinstance(bval, torch.Tensor):
                bad.append((f"{name}.{bname}".strip('.'), type(bval).__name__, repr(bval)[:120]))
    if bad:
        print('BAD_BUFFERS_BEFORE_UPDATE', len(bad), flush=True)
        for x in bad[:80]:
            print(x, flush=True)
        raise RuntimeError('found non-tensor buffer before ema.update')
    return orig_update(self, model)

tu.ModelEMA.update = debug_update

prev_cat_scalar = os.environ.get('TORCH4MS_ALLOW_CAT_SCALAR')
os.environ['TORCH4MS_ALLOW_CAT_SCALAR'] = '1'
patched_mod, patched_original = _patch_ultralytics_collate()

env = torch4ms.default_env()
model = YOLO('yolov8n.yaml')
kwargs = dict(
    data='artifacts/fakedata_yolo/data.yaml',
    epochs=1,
    imgsz=96,
    batch=2,
    device='cpu',
    workers=0,
    project='artifacts/yolo_runs',
    name='yolo_debug_buf2',
    exist_ok=True,
    pretrained=False,
    save=False,
    plots=False,
    verbose=False,
)
try:
    with env:
        model.train(**kwargs)
except Exception as e:
    print('EXC', type(e).__name__, e, flush=True)
finally:
    tu.ModelEMA.update = orig_update
    if patched_mod is not None and patched_original is not None:
        patched_mod.YOLODataset.collate_fn = patched_original
    if prev_cat_scalar is None:
        os.environ.pop('TORCH4MS_ALLOW_CAT_SCALAR', None)
    else:
        os.environ['TORCH4MS_ALLOW_CAT_SCALAR'] = prev_cat_scalar
