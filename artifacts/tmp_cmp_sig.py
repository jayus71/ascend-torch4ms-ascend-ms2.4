import json
A=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed52_both_trace2_torch_seed52.jsonl',encoding='utf-8') if x.strip()]
B=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed52_both_trace2_torch4ms_seed52.jsonl',encoding='utf-8') if x.strip()]
print('len',len(A),len(B))
for i,(a,b) in enumerate(zip(A,B)):
 print(i,'torch sig',(a['num_targets'],a['cls_sum'],a['bbox_sum'],a['batch_idx_sum']),'t4ms sig',(b['num_targets'],b['cls_sum'],b['bbox_sum'],b['batch_idx_sum']))
