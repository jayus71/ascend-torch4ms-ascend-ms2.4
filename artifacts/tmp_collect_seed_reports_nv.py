import json,glob,os,statistics
paths=sorted(glob.glob('artifacts/yolo_ultralytics_smoke_report_*_seed*_nv.json'))
rows=[]
for p in paths:
    d=json.load(open(p,'r',encoding='utf-8'))
    mode='torch4ms' if 't4ms' in os.path.basename(p) else 'torch'
    r=list(d['results'].values())[0]
    m=r.get('metrics_last_epoch',{})
    seed=int(os.path.basename(p).split('seed')[1].split('_')[0])
    rows.append((mode,seed,r.get('status'),r.get('error_type'),m.get('train/box_loss'),m.get('train/cls_loss'),m.get('train/dfl_loss')))
for row in rows:
    print(row)

for mode in ('torch','torch4ms'):
    ok=[r for r in rows if r[0]==mode and r[2]=='ok']
    if not ok:
        print(mode,'NO_OK')
        continue
    for i,name in [(4,'box'),(5,'cls'),(6,'dfl')]:
        vals=[r[i] for r in ok if r[i] is not None]
        print(mode,name,'n',len(vals),'mean',sum(vals)/len(vals),'std',statistics.pstdev(vals) if len(vals)>1 else 0.0)
