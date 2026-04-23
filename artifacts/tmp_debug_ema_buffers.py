import torch
import torch4ms
from ultralytics import YOLO
from ultralytics.utils import torch_utils as tu

orig_update = tu.ModelEMA.update

def debug_update(self, model):
    bad = []
    for name, mod in self.ema.named_modules():
        for bname, bval in getattr(mod, '_buffers', {}).items():
            if bval is not None and not isinstance(bval, torch.Tensor):
                bad.append((f"{name}.{bname}".strip('.'), type(bval).__name__, repr(bval)[:120]))
    if bad:
        print('BAD_BUFFERS_BEFORE_UPDATE', len(bad), flush=True)
        for x in bad[:50]:
            print(x, flush=True)
        raise RuntimeError('found non-tensor buffer before ema.update')
    return orig_update(self, model)

tu.ModelEMA.update = debug_update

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
    name='yolo_debug_buf',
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
