import json
sel={
 'torch':{
 41:'artifacts/yolo_ultralytics_smoke_report_torch_seed41_nv_iso.json',
 42:'artifacts/yolo_ultralytics_smoke_report_torch_seed42_nv.json',
 43:'artifacts/yolo_ultralytics_smoke_report_torch_seed43_nv_iso.json',
 },
 'torch4ms':{
 41:'artifacts/yolo_ultralytics_smoke_report_t4ms_seed41_nv_iso.json',
 42:'artifacts/yolo_ultralytics_smoke_report_t4ms_seed42_nv.json',
 43:'artifacts/yolo_ultralytics_smoke_report_t4ms_seed43_nv_iso.json',
 }
}
import statistics
for mode in ['torch','torch4ms']:
 vals={'box':[],'cls':[],'dfl':[]}
 print('\n',mode)
 for seed,path in sel[mode].items():
  d=json.load(open(path,'r',encoding='utf-8'))
  r=list(d['results'].values())[0]
  m=r['metrics_last_epoch']
  print(seed,m['train/box_loss'],m['train/cls_loss'],m['train/dfl_loss'])
  vals['box'].append(m['train/box_loss']);vals['cls'].append(m['train/cls_loss']);vals['dfl'].append(m['train/dfl_loss'])
 for k in ['box','cls','dfl']:
  print(k,'mean',sum(vals[k])/3,'std',statistics.pstdev(vals[k]))

# pairwise diff torch4ms - torch
print('\nDiff torch4ms - torch by seed')
for seed in [41,42,43]:
 t=json.load(open(sel['torch'][seed],'r',encoding='utf-8'))
 m1=list(t['results'].values())[0]['metrics_last_epoch']
 m=json.load(open(sel['torch4ms'][seed],'r',encoding='utf-8'))
 m2=list(m['results'].values())[0]['metrics_last_epoch']
 print(seed, 'box', m2['train/box_loss']-m1['train/box_loss'], 'cls', m2['train/cls_loss']-m1['train/cls_loss'], 'dfl', m2['train/dfl_loss']-m1['train/dfl_loss'])
