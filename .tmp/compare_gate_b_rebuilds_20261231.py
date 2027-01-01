import collections
import hashlib
import json
from pathlib import Path

import pypdfium2 as pdfium

base = Path(r"D:\AuditMate-GateB-Synthetic")
a = base / "gate_b_synthetic_dev_v1_seed1_20261231"
b = base / "gate_b_synthetic_dev_v1_seed2_20261231"
out = Path(".tmp/gate_b_rebuild_comparison_20261231")
out.mkdir(exist_ok=False)

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

files_a = {p.relative_to(a).as_posix(): p for p in a.rglob("*") if p.is_file()}
files_b = {p.relative_to(b).as_posix(): p for p in b.rglob("*") if p.is_file()}
errors = []
hashes = []
counts = collections.Counter()
for rel in sorted(files_a.keys() | files_b.keys()):
    if rel not in files_a or rel not in files_b:
        errors.append({"path": rel, "reason": "missing"})
        continue
    x, y = files_a[rel], files_b[rel]
    hx, hy = sha(x), sha(y)
    hashes.append({"path": rel, "seed1": hx, "seed2": hy})
    if x.suffix.lower() != ".pdf":
        counts["non_pdf"] += 1
        if hx != hy:
            errors.append({"path": rel, "reason": "non_pdf_hash"})
        continue
    counts["pdf"] += 1
    counts["pdf_raw_hash_different"] += hx != hy
    with pdfium.PdfDocument(str(x)) as dx, pdfium.PdfDocument(str(y)) as dy:
        if len(dx) != len(dy):
            errors.append({"path": rel, "reason": "page_count"})
            continue
        for i in range(len(dx)):
            counts["pdf_pages"] += 1
            px, py = dx[i], dy[i]
            tx, ty = px.get_textpage(), py.get_textpage()
            if tx.get_text_range() != ty.get_text_range():
                errors.append({"path": rel, "page": i, "reason": "pdf_text"})
            bx, by = px.render(scale=1), py.render(scale=1)
            ix, iy = bx.to_pil().convert("RGB"), by.to_pil().convert("RGB")
            if ix.size != iy.size or ix.tobytes() != iy.tobytes():
                errors.append({"path": rel, "page": i, "reason": "pdf_pixels"})
            bx.close(); by.close(); tx.close(); ty.close(); px.close(); py.close()
report = {"passed": not errors, "counts": counts, "resolution": "PDFium scale=1 (72 dpi)",
          "errors": errors}
(out / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
raise SystemExit(bool(errors))
