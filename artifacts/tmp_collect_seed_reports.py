import json,glob,os
paths=sorted(glob.glob('artifacts/yolo_ultralytics_smoke_report_*_seed*.json'))
for p in paths:
    d=json.load(open(p,'r',encoding='utf-8'))
    r=list(d['results'].values())[0]
    m=r.get('metrics_last_epoch',{})
    print(os.path.basename(p), 'status=', r.get('status'), 'err=', r.get('error_type'), 'box=', m.get('train/box_loss'), 'cls=', m.get('train/cls_loss'), 'dfl=', m.get('train/dfl_loss'))
