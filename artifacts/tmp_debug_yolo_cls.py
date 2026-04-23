import os
from pathlib import Path
import numpy as np
import torch4ms
from ultralytics import YOLO
from ultralytics.models.yolo.detect import val as detect_val
from experiments.yolo_ultralytics_smoke.run_yolo_ultralytics_smoke import make_fake_yolo_dataset, set_seed

orig = detect_val.DetectionValidator.update_metrics

def patched(self, preds, batch):
    for si, pred in enumerate(preds):
        pbatch = self._prepare_batch(si, batch)
        cls = pbatch['cls']
        arr = cls.detach().cpu().numpy()
        if arr.size and (np.isnan(arr).any() or (arr < 0).any()):
            print('[DEBUG bad cls]', 'si=', si, 'arr=', arr)
    return orig(self, preds, batch)

detect_val.DetectionValidator.update_metrics = patched

set_seed(42)
data_yaml = make_fake_yolo_dataset(Path('artifacts/fakedata_yolo_dbg').resolve(), 8, 4, 96, 3)
model = YOLO('yolov8n.yaml')
train_kwargs = dict(data=str(data_yaml), epochs=1, imgsz=96, batch=2, device='cpu', workers=0,
                    project=str(Path('artifacts/yolo_runs').resolve()), name='yolo_dbg_t4ms',
                    exist_ok=True, pretrained=False, save=False, plots=False, verbose=False)

env = torch4ms.default_env()
try:
    with env:
        model.train(**train_kwargs)
    print('DONE OK')
except Exception as e:
    import traceback
    print('FAILED', type(e).__name__, e)
    print('\n'.join(traceback.format_exc().splitlines()[-15:]))
