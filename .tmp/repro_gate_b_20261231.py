import hashlib
import json
import os
from pathlib import Path
from dataclasses import replace

from auditmate.gate_b_synthetic_generator import apply_supplier_date_format
from auditmate.generator.dataset import assign_document_templates
from auditmate.generator.html_render import build_document_html
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.generator.render import Renderer

root = Path('.tmp/gate_b_seed_repro_20261231') / os.environ['PYTHONHASHSEED']
root.mkdir(parents=True, exist_ok=False)
pools = load_pools('dev')
sample = sample_transaction(1, SamplerConfig(master_seed=20261229, long_document_probability=0.15), pools)
templates = assign_document_templates(sample, 20261230)
results = {}
with Renderer() as renderer:
    for doc, content in sample.documents.items():
        if content.doc_type != 'invoice':
            continue
        plan = build_document_html(content.model_copy(update={'date_format': 'dmy'}), templates[doc], Path('assets/fonts').resolve().as_uri(), 20261230)
        plan = apply_supplier_date_format(plan, 'mdy', 20261230)
        rendered = renderer.render(plan, root)
        results[doc] = {'dates': {k: v.surface for k,v in plan.fields.items() if 'date' in k},
                        'html_sha256': hashlib.sha256(rendered.html_path.read_bytes()).hexdigest(),
                        'page_sha256': [hashlib.sha256(p.read_bytes()).hexdigest() for p in rendered.image_paths]}
(root / 'result.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
