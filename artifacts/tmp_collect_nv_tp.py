import json,glob,os
for p in sorted(glob.glob('artifacts/yolo_ultralytics_smoke_report_*_nv_tp.json')):
 d=json.load(open(p,'r',encoding='utf-8'))
 r=list(d['results'].values())[0]
 m=r.get('metrics_last_epoch',{})
 print(os.path.basename(p), r.get('status'), r.get('error_type'), m.get('train/box_loss'), m.get('train/cls_loss'), m.get('train/dfl_loss'))
 if r.get('status')!='ok':
  print('  err=',r.get('error'))
  print('  tail=', r.get('traceback_tail',[])[:2], '...')
