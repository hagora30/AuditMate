import collections
import json
import re
from pathlib import Path

old = Path('data/gate_b_synthetic_dev_v1')
new = Path(r'D:\AuditMate-GateB-Synthetic\gate_b_synthetic_dev_v1_rebuild_20261228')
out = Path('.tmp/gate_b_diagnosis_20261231')
details = json.loads((out / 'details.json').read_text(encoding='utf-8'))
span = re.compile(r'(<span class="w" data-id="([^"]+)">)(.*?)(</span>)')
html_summary = []
for row in details:
    if row['type'] != 'html':
        continue
    rel = row['path']
    a, b = [(root / rel).read_text(encoding='utf-8') for root in (old, new)]
    ma = {m[2]: m[3] for m in span.finditer(a)}
    mb = {m[2]: m[3] for m in span.finditer(b)}
    changes = {k: [ma.get(k), mb.get(k)] for k in sorted(ma.keys() | mb.keys()) if ma.get(k) != mb.get(k)}
    html_summary.append({'path': rel, 'word_changes': changes,
                         'identical_after_masking_word_text': span.sub(lambda m: m[1]+m[4], a) == span.sub(lambda m: m[1]+m[4], b)})
sidecars = [{'path': x['path'], 'differences': x['differences']} for x in details if x['type'] == 'degradation']
pdfs = [{'path': x['path'], 'page_counts': x['page_counts'],
         'text_different_pages': [i for i,p in enumerate(x['pages']) if not p['text_equal']],
         'pixel_different_pages': [i for i,p in enumerate(x['pages']) if not p['pixels']['equal']]}
        for x in details if x['type'] == 'pdf']
summary = {'html': html_summary, 'sidecars': sidecars, 'pdfs': pdfs,
           'transaction_counts': dict(collections.Counter(x['transaction'] for x in details)),
           'non_pdf_counts': dict(collections.Counter(x['type'] for x in details if x['type'] != 'pdf'))}
(out / 'focused_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'html':html_summary,'sidecars':sidecars[:1],
                  'pdf_page_count_changes': [p for p in pdfs if p['page_counts'][0] != p['page_counts'][1]],
                  'pdf_changed': [p for p in pdfs if p['text_different_pages'] or p['pixel_different_pages']]},
                 ensure_ascii=False, indent=2))
