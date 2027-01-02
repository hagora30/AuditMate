import collections
import json
import re
from pathlib import Path

old=Path('data/gate_b_synthetic_dev_v1')
new=Path(r'D:\AuditMate-GateB-Synthetic\gate_b_synthetic_dev_v1_rebuild_20261228')
rows=json.loads(Path('.tmp/gate_b_diagnosis_20261231/details.json').read_text(encoding='utf-8'))
counts=collections.Counter()
examples=[]
for r in rows:
    if r['type']!='pdf':
        continue
    a,b=[(root/r['path']).read_bytes() for root in (old,new)]
    pattern=rb'/((?:Creation|Mod)Date)\s*\(([^)]*)\)|/ID\s*\[([^\]]*)\]'
    ma,mb=[re.findall(pattern,x) for x in (a,b)]
    counts['pdfs']+=1
    counts['different_metadata_tokens']+=ma!=mb
    if ma!=mb and len(examples)<2:
        examples.append([r['path'],str(ma)[:400],str(mb)[:400]])
print(json.dumps({'counts':counts,'examples':examples},indent=2))
