import json
A=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed60_detcmp_torch_seed60.jsonl',encoding='utf-8') if x.strip()]
B=[json.loads(x) for x in open('artifacts/yolo_step_trace/yolo_seed60_detcmp_torch4ms_seed60.jsonl',encoding='utf-8') if x.strip()]
print('lens',len(A),len(B))
for i,(a,b) in enumerate(zip(A,B)):
 print(i,(a['num_targets'],a['cls_sum'],round(a['bbox_sum'],6),a['batch_idx_sum']),(b['num_targets'],b['cls_sum'],round(b['bbox_sum'],6),b['batch_idx_sum']))
 print('  loss',round(a['loss_total'],6),round(b['loss_total'],6),'box',round(a['box_loss'],6),round(b['box_loss'],6),'cls',round(a['cls_loss'],6),round(b['cls_loss'],6),'dfl',round(a['dfl_loss'],6),round(b['dfl_loss'],6))
