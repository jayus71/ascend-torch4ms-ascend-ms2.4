import torch4ms
from ultralytics import YOLO
from ultralytics.utils import tal
from pathlib import Path
from experiments.yolo_ultralytics_smoke.run_yolo_ultralytics_smoke import make_fake_yolo_dataset

data_yaml = make_fake_yolo_dataset(Path('artifacts/fakedata_yolo_dbg2').resolve(), 8, 4, 96, 3)
orig = tal.TaskAlignedAssigner.select_highest_overlaps

def patched(self, mask_pos, overlaps, n_max_boxes, align_metric):
    fg_mask = mask_pos.sum(-2)
    m = fg_mask.max()
    print('DBG fg_mask type=', type(fg_mask), 'shape=', getattr(fg_mask, 'shape', None), 'max type=', type(m), 'max=', m)
    return orig(self, mask_pos, overlaps, n_max_boxes, align_metric)

tal.TaskAlignedAssigner.select_highest_overlaps = patched
model = YOLO('yolov8n.yaml')
train_kwargs = dict(
    data=str(data_yaml),
    epochs=1,
    imgsz=96,
    batch=2,
    device='cpu',
    workers=0,
    project=str(Path('artifacts/yolo_runs').resolve()),
    name='yolo_dbg_max_type',
    exist_ok=True,
    pretrained=False,
    save=False,
    plots=False,
    verbose=False,
)

env = torch4ms.default_env()
with env:
    model.train(**train_kwargs)
