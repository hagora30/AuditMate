"""One controlled CPU hybrid pass on whole train/dev transactions only."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from auditmate.gate_b_bidi import LogicalPaddleRecognizer, comparison_output
from auditmate.gate_b_candidate import load_dev, quality_features
from auditmate.gate_b_hybrid_review import evidence_for
from auditmate.gate_b_reference_policy import decide
from auditmate.gate_b_review import consistency
from auditmate.ocr_engines import SuryaLineRecognizer


def run(root: Path, model: Path, out: Path) -> dict:
    from PIL import Image

    entries = load_dev(root)
    # Select whole transactions by ID, without inspecting labels or predictions.
    transactions = sorted({e["transaction_id"] for e in entries})[:3]
    entries = [e for e in entries if e["transaction_id"] in transactions]
    if not entries or not any(e["kind"] == "name" for e in entries):
        raise ValueError("sample lacks names")
    if os.environ.get("SURYA_INFERENCE_URL"):
        raise RuntimeError("existing Surya server configured; cannot measure initialization")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 18083))  # Do not attach to another process.
    cache = Path.home() / ".cache/huggingface/hub/models--datalab-to--surya-ocr-2.5-gguf"
    models = list(cache.glob("snapshots/*/surya-2.5.gguf"))
    if len(models) != 1 or not models[0].with_name("surya-2.5-mmproj.gguf").is_file():
        raise RuntimeError("expected exactly one cached Surya model and vision file")
    out.mkdir(exist_ok=False)
    server = None
    start = time.perf_counter()
    rows, times = [], []
    with (out / "server.log").open("x", encoding="utf-8") as log:
        try:
            server = subprocess.Popen(
                [
                    "C:/tools/llama-server.exe",
                    "-m",
                    str(models[0]),
                    "--mmproj",
                    str(models[0].with_name("surya-2.5-mmproj.gguf")),
                    "-ngl",
                    "0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "18083",
                    "--parallel",
                    "1",
                    "--ctx-size",
                    "4096",
                    "--alias",
                    "datalab-to/surya-ocr-2.5",
                    "--jinja",
                    "--special",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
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
            full, base, surya = (
                LogicalPaddleRecognizer(model),
                LogicalPaddleRecognizer(),
                SuryaLineRecognizer(),
            )
            init_ms = (time.perf_counter() - start) * 1000
            for e in entries:
                tick = time.perf_counter()
                with Image.open(root / e["path"]) as image:
                    kind = e["kind"]
                    if kind == "name":
                        prediction = surya.recognize(image.convert("L").convert("RGB"))
                        score = surya.last_confidence
                    else:
                        name = "pretrained" if kind == "id" else "full"
                        rec = base if name == "pretrained" else full
                        raw, public, score = rec.recognize_scored(image)
                        prediction = (
                            comparison_output(model=name, decoder=raw, public=public)
                            if kind == "currency"
                            else public
                        )
                    quality = quality_features(image)
                rows.append({k: e[k] for k in ("key", "transaction_id", "field", "kind")})
                rows[-1].update(
                    prediction=prediction,
                    confidence=score if score is not None else float("nan"),
                    flags="",
                    detail=quality["detail"],
                )
                times.append(time.perf_counter() - tick)
            # Include cross-document evidence and review decisions in total time.
            review_start = time.perf_counter()
            evidence = evidence_for(rows)
            checks = consistency(rows)
            for r in rows:
                r["flags"] = "|".join(checks[r["key"]])
                decide(r, evidence[r["key"]])
            review_ms = (time.perf_counter() - review_start) * 1000
        finally:
            if server is not None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            os.environ.pop("SURYA_INFERENCE_URL", None)
    ordered = sorted(times)
    result = {
        "scope": "single CPU pass; first three sorted train/dev transactions; serial fields",
        "transactions": transactions,
        "fields": len(rows),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "initialization_ms": init_ms,
        "review_batch_ms": review_ms,
        "mean_ms_per_field": (sum(times) * 1000 + review_ms) / len(rows),
        "p95_field_ms_before_batch_review": ordered[(95 * len(rows) + 99) // 100 - 1] * 1000,
        "limitations": (
            "First inference may include lazy initialization; batch review amortized in mean only. "
            "No trusted registry or production links."
        ),
    }
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.model, args.out), indent=2))


if __name__ == "__main__":
    main()
