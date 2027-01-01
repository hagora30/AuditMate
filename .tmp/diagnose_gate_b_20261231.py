import collections
import difflib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
import pypdfium2 as pdfium

old = Path('data/gate_b_synthetic_dev_v1')
new = Path(r'D:\AuditMate-GateB-Synthetic\gate_b_synthetic_dev_v1_rebuild_20261228')
report = json.loads(Path('data/gate_b_synthetic_dev_v1_partial_comparison_20261228.json').read_text())
out = Path('.tmp/gate_b_diagnosis_20261231')
out.mkdir(exist_ok=False)

def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            yield from differences(a.get(k), b.get(k), f'{path}/{k}')
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f'{path}/{i}')
    elif a != b:
        yield {'path': path, 'old': a, 'new': b}

def pixels(a, b):
    a, b = a.convert('RGB'), b.convert('RGB')
    if a.size != b.size:
        return {'equal': False, 'old_size': a.size, 'new_size': b.size}
    diff = ImageChops.difference(a, b)
    ar = np.asarray(diff)
    return {'equal': diff.getbbox() is None, 'size': a.size, 'bbox': diff.getbbox(),
            'different_pixels': int(np.any(ar != 0, axis=2).sum())}

results = []
for item in report['mismatches']:
    rel = item['path']; a, b = old / rel, new / rel
    kind = Path(rel).parts[0]; stem = Path(rel).stem
    doc = stem.split('_p')[0]
    txn = 'txn_' + doc.split('_')[1][:7]
    record = {'path': rel, 'transaction': txn, 'document': doc, 'type': kind}
    if kind in ('annotations', 'degradation'):
        record['differences'] = list(differences(json.loads(a.read_text(encoding='utf-8')), json.loads(b.read_text(encoding='utf-8'))))
    elif kind == 'html':
        record['diff'] = list(difflib.unified_diff(a.read_text(encoding='utf-8').splitlines(), b.read_text(encoding='utf-8').splitlines(), lineterm=''))
    elif kind == 'images':
        with Image.open(a) as x, Image.open(b) as y:
            record['pixels'] = pixels(x, y)
    elif kind == 'pdf':
        x, y = pdfium.PdfDocument(str(a)), pdfium.PdfDocument(str(b))
        record['page_counts'] = [len(x), len(y)]; record['pages'] = []
        for i in range(min(len(x), len(y))):
            p, q = x[i], y[i]
            tx, ty = p.get_textpage(), q.get_textpage()
            sx, sy = tx.get_text_range(), ty.get_text_range()
            bx, by = p.render(scale=1), q.render(scale=1)
            record['pages'].append({'text_equal': sx == sy, 'text_diff': [] if sx == sy else list(difflib.unified_diff(sx.splitlines(), sy.splitlines(), lineterm='')), 'pixels': pixels(bx.to_pil(), by.to_pil())})
            bx.close(); by.close(); tx.close(); ty.close(); p.close(); q.close()
        x.close(); y.close()
    results.append(record)
(out / 'details.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
counts = collections.Counter((x['transaction'], x['document'], x['type']) for x in results)
summary = {'count': len(results), 'groups': [{'transaction': t, 'document': d, 'type': k, 'count': n} for (t,d,k),n in sorted(counts.items())],
           'pdf_pages': sum(len(x.get('pages', [])) for x in results),
           'pdf_text_different_pages': sum(not p['text_equal'] for x in results for p in x.get('pages', [])),
           'pdf_pixel_different_pages': sum(not p['pixels']['equal'] for x in results for p in x.get('pages', [])),
           'image_pixel_differences': sum(not x['pixels']['equal'] for x in results if x['type']=='images')}
(out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k != 'groups'}, indent=2))
