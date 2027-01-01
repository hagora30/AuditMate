import collections
import json
import math
import os
import platform
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from auditmate.entity_reference import Registry, LinkManifest
from auditmate.gate_b_reference_policy import TrustedContext
from auditmate.gate_b_synthetic import NameObservation, name_review_reasons
from auditmate.gate_b_synthetic_generator import _correct, _iter_inference_fields
from auditmate.ocr_engines import SuryaLineRecognizer
from auditmate.ocr_metrics import normalize_whitespace
from auditmate.synth_ocr_eval import load_splits

root = Path(r"D:\AuditMate-GateB-Synthetic\gate_b_synthetic_dev_v1_seed1_20261231")
old = root / "evaluation_v1"
out = root / "evaluation_v2"
saved_path = out / "decisions.jsonl"
if (out / "report.json").exists():
    raise FileExistsError(out / "report.json")
rows = [json.loads(s) for s in (old / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(rows) == len({r["key"] for r in rows})
assert all(r["kind"] == "name" for r in rows if r["model_error"])
registry = Registry.model_validate_json((root / "registry.json").read_text(encoding="utf-8"))
links = LinkManifest.model_validate_json((root / "links.json").read_text(encoding="utf-8"))
splits = load_splits(root)
by_key = {r["key"]: r for r in rows}
saved = [json.loads(s) for s in saved_path.read_text(encoding="utf-8").splitlines()] if saved_path.exists() else []
for row in saved:
    by_key[row["key"]].update(row)
saved_keys = {r["key"] for r in saved}
if len(saved_keys) != len(saved):
    raise ValueError("duplicate saved keys")
cache = Path.home() / ".cache/huggingface/hub/models--datalab-to--surya-ocr-2.5-gguf"
models = list(cache.glob("snapshots/*/surya-2.5.gguf"))
if len(models) != 1 or not models[0].with_name("surya-2.5-mmproj.gguf").is_file():
    raise RuntimeError("expected exactly one cached Surya model and vision file")
if os.environ.get("SURYA_INFERENCE_URL"):
    raise RuntimeError("unexpected existing Surya endpoint")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 18083))
out.mkdir(exist_ok=True)
server = None
surya = SuryaLineRecognizer()
start = time.perf_counter()
name_count = 0
try:
    with (out / "server.log").open("a", encoding="utf-8") as log:
        server = subprocess.Popen(
            ["C:/tools/llama-server.exe", "-m", str(models[0]), "--mmproj",
             str(models[0].with_name("surya-2.5-mmproj.gguf")), "-ngl", "0",
             "--host", "127.0.0.1", "--port", "18083", "--parallel", "1",
             "--ctx-size", "4096", "--alias", "datalab-to/surya-ocr-2.5",
             "--jinja", "--special"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError("llama-server exited; inspect server.log")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18083/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("llama-server startup")
        os.environ["SURYA_INFERENCE_URL"] = "http://127.0.0.1:18083"
        init_seconds = time.perf_counter() - start
        with saved_path.open("a", encoding="utf-8") as f:
            for crop in _iter_inference_fields(root, sorted(splits), splits):
                if crop.key in saved_keys:
                    continue
                row = by_key[crop.key]
                if row["kind"] == "name" and row["model_error"]:
                    tick = time.perf_counter()
                    try:
                        pred = surya.recognize(crop.image)
                        score = surya.last_confidence
                        error = ""
                    except RuntimeError as exc:
                        pred, score, error = "", 0.0, f"{type(exc).__name__}: {exc}"
                    row.update(prediction=normalize_whitespace(pred),
                               confidence=float(score) if score is not None else 0.0,
                               model_error=error)
                    link = links.documents.get(crop.doc_id)
                    ctx = TrustedContext(supplier_id=link.supplier_id if link else None,
                                         customer_id=link.customer_id if link else None,
                                         transaction_reference=link.transaction_reference if link else None)
                    reasons = name_review_reasons(NameObservation.from_mapping(row), {}, registry, ctx)
                    if link is None:
                        reasons.append("missing_verified_link")
                    row["reasons"] = sorted(set(reasons))
                    row["decision"] = "review" if row["reasons"] else "accept"
                    row["name_retry_seconds"] = time.perf_counter() - tick
                    name_count += 1
                    if name_count % 100 == 0:
                        print(f"Saved {name_count} Surya names", flush=True)
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
finally:
    surya.close()
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    os.environ.pop("SURYA_INFERENCE_URL", None)

truth = {r["key"]: r for r in (json.loads(s) for s in
         (root / "evaluator/field_truth.jsonl").read_text(encoding="utf-8").splitlines())}
assert set(truth) == set(by_key)
fields = collections.defaultdict(collections.Counter)
causes = collections.Counter()
causes_by_field = collections.defaultdict(collections.Counter)
for row in rows:
    expected = truth[row["key"]]
    resolved = None
    if row["kind"] == "name":
        resolved = registry.match(row["prediction"], "supplier" if row["field"] == "vendor_name" else "customer")
    correct = _correct(expected, row["prediction"], resolved)
    f = fields[row["field"]]
    f["fields"] += 1
    if row["decision"] == "accept":
        f["accepted"] += 1
        f["wrong_accepts"] += int(not correct)
    else:
        f["reviewed"] += 1
        f["false_rejections"] += int(correct)
        if row["doc_id"] not in links.documents and row["kind"] == "name":
            cause = "missing links"
        elif row["kind"] == "name" and expected["scenario"] in {
            "outdated_registry_entry", "unknown_entity", "unapproved_lookalike", "document_master_disagreement"
        }:
            cause = "forced challenge cases"
        elif row["kind"] == "date":
            cause = "dates"
        elif row["kind"] == "id" and "id_format" in row["reasons"]:
            cause = "IDs"
        elif "low_or_invalid_confidence" in row["reasons"] or "empty" in row["reasons"] or row["model_error"]:
            cause = "OCR disagreement/confidence"
        else:
            cause = "other"
        causes[cause] += 1
        causes_by_field[row["field"]][cause] += 1
total = len(rows)
reviewed = sum(f["reviewed"] for f in fields.values())
accepted = total - reviewed
wrong = sum(f["wrong_accepts"] for f in fields.values())
prior = json.loads((old / "report.json").read_text(encoding="utf-8"))
scenario = json.loads((root / "evaluator/scenario_counts.json").read_text(encoding="utf-8"))
times = sorted(r["name_retry_seconds"] for r in rows if "name_retry_seconds" in r)
report = {
    "corpus": "gate_b_synthetic_dev_v1", "status": "development baseline; no acceptance claim",
    "source": "evaluation_v1 saved Paddle predictions plus Surya name retry using local llama-server",
    "critical_fields": total, "reviewed_fields": reviewed, "review_rate": reviewed / total,
    "auto_accepted_fields": accepted, "wrong_auto_accepts": wrong, "silent_error_rate": wrong / accepted if accepted else None,
    "false_rejections": sum(f["false_rejections"] for f in fields.values()),
    "field_breakdown": fields, "review_causes_primary": causes, "review_causes_by_field": causes_by_field,
    "wrong_auto_accepts_by_field": {k: v["wrong_accepts"] for k,v in fields.items()},
    "realized_scenarios": scenario["scenario_counts_realized"],
    "realized_document_link_counts": scenario["link_counts_realized"],
    "date_metadata_counts": scenario["supplier_date_metadata_counts"],
    "date_convention_counts": scenario["supplier_convention_counts"],
    "ocr_errors": sum(bool(r["model_error"]) for r in rows),
    "latency": {"surya_initialization_seconds": init_seconds, "surya_name_mean_ms": sum(times)*1000/len(times),
                "surya_name_p95_ms": times[math.ceil(.95*len(times))-1]*1000,
                "previous_run_invalid_for_hybrid_latency": True,
                "previous_paddle_and_failed_surya_wall_seconds": prior["latency"]["complete_field_pass_wall_seconds"],
                "note": "Two passes with reused Paddle predictions; no valid single-pass end-to-end latency."},
    "policy_changes": [], "labels_used_by_policy": False,
}
(out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k:report[k] for k in ("critical_fields","reviewed_fields","review_rate","wrong_auto_accepts",
                                       "silent_error_rate","ocr_errors","latency")}, indent=2))
