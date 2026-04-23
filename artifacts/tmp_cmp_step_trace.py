import json
from pathlib import Path
p1=Path('artifacts/yolo_step_trace/yolo_seed52_both_trace_torch_seed52.jsonl')
p2=Path('artifacts/yolo_step_trace/yolo_seed52_both_trace_torch4ms_seed52.jsonl')
a=[json.loads(x) for x in p1.read_text(encoding='utf-8').splitlines() if x.strip()]
b=[json.loads(x) for x in p2.read_text(encoding='utf-8').splitlines() if x.strip()]
n=min(len(a),len(b))
for i in range(n):
 t=a[i]; m=b[i]
 print(i,'total_diff', (m['loss_total'] or 0)-(t['loss_total'] or 0), 'box_diff', (m['box_loss'] or 0)-(t['box_loss'] or 0), 'cls_diff', (m['cls_loss'] or 0)-(t['cls_loss'] or 0), 'dfl_diff', (m['dfl_loss'] or 0)-(t['dfl_loss'] or 0))
