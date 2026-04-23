import json
A=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed52_both_trace3_torch_seed52.jsonl',encoding='utf-8') if x.strip()]
B=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed52_both_trace3_torch4ms_seed52.jsonl',encoding='utf-8') if x.strip()]
print('lens',len(A),len(B))
for i,(a,b) in enumerate(zip(A,B)):
 print(i,(a['num_targets'],a['cls_sum'],round(a['bbox_sum'],6),a['batch_idx_sum']),(b['num_targets'],b['cls_sum'],round(b['bbox_sum'],6),b['batch_idx_sum']))
