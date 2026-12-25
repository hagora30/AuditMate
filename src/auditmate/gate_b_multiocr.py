"""Compare name recognizers on the exact train-derived Gate B development crops."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from auditmate.gate_b_candidate import load_dev
from auditmate.gate_b_routing import read_predictions
from auditmate.ocr_metrics import fold_text


def run(
    root: Path, candidate: Path, out: Path, limit: int | None = None, reuse_easy: Path | None = None
) -> dict:
    """Run only name crops. Resume successful rows from this experiment's CSV."""
    from PIL import Image

    from auditmate.ocr_engines import EasyOCRLineRecognizer, SuryaLineRecognizer

    entries = [e for e in load_dev(root) if e["kind"] == "name"]
    saved = read_predictions(candidate)
    if any(e["key"] not in saved or saved[e["key"]]["label"] != e["label"] for e in entries):
        raise ValueError("candidate labels do not match development crops")
    out.mkdir(exist_ok=True)
    path = out / "names.csv"
    done = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done[(r["key"], r["engine"])] = r
    existing = set(done)
    if reuse_easy:
        with reuse_easy.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["key"], r["engine"])
                if r["engine"] == "easyocr" and key not in done:
                    done[key] = r
    os.environ["PATH"] = str(Path("C:/tools")) + os.pathsep + os.environ.get("PATH", "")
    server = None
    log = None
    if not os.environ.get("SURYA_INFERENCE_URL"):
        # Surya's Windows spawn health check uses POSIX waitpid. Attach to a
        # server owned by this run instead, and terminate only that process.
        cache = Path.home() / ".cache/huggingface/hub/models--datalab-to--surya-ocr-2.5-gguf"
        model = next(cache.glob("snapshots/*/surya-2.5.gguf"))
        vision = model.with_name("surya-2.5-mmproj.gguf")
        log = (out / "server.log").open("ab")
        server = subprocess.Popen(
            [
                "C:/tools/llama-server.exe",
                "-m",
                str(model),
                "--mmproj",
                str(vision),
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
        try:
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited; inspect server.log")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18083/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server startup timed out")
        except BaseException:
            server.terminate()
            log.close()
            raise
        os.environ["SURYA_INFERENCE_URL"] = "http://127.0.0.1:18083"
    engines = {
        "easyocr": EasyOCRLineRecognizer(download_enabled=False),
        "surya": SuryaLineRecognizer(),
    }
    fields = ["key", "engine", "label", "prediction", "confidence", "seconds"]
    count = 0
    try:
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if f.tell() == 0:
                writer.writeheader()
            # EasyOCR already receives grayscale in its recognizer. Reuse those
            # rows when changing Surya's input to the same grayscale pixels.
            if reuse_easy:
                for e in entries:
                    key = (e["key"], "easyocr")
                    if key in done and key not in existing:
                        row = done[key]
                        if row["label"] != e["label"]:
                            raise ValueError("reused label mismatch")
                        writer.writerow({k: row[k] for k in fields})
                f.flush()
            for e in entries:
                for name, engine in engines.items():
                    key = (e["key"], name)
                    if key in done:
                        if done[key]["label"] != e["label"]:
                            raise ValueError("resumed label mismatch")
                        continue
                    with Image.open(root / e["path"]) as image:
                        start = time.perf_counter()
                        prediction = engine.recognize(image.convert("L").convert("RGB"))
                        seconds = time.perf_counter() - start
                    confidence = getattr(engine, "last_confidence", None)
                    row = {
                        "key": e["key"],
                        "engine": name,
                        "label": e["label"],
                        "prediction": prediction,
                        "confidence": confidence,
                        "seconds": seconds,
                    }
                    writer.writerow(row)
                    f.flush()
                    done[key] = row
                count += 1
                if limit and count >= limit:
                    break
                if count % 25 == 0:
                    print(f"Processed {count} names", flush=True)
    finally:
        engines["surya"].close()
        if server is not None:
            server.terminate()
            server.wait(timeout=15)
            log.close()
            os.environ.pop("SURYA_INFERENCE_URL", None)
    metrics = {}
    for name in engines:
        rows = [done[(e["key"], name)] for e in entries if (e["key"], name) in done]
        seconds = sorted(float(r["seconds"]) for r in rows)
        metrics[name] = {
            "n": len(rows),
            "correct": sum(fold_text(r["prediction"]) == fold_text(r["label"]) for r in rows),
            "mean_ms": 1000 * sum(seconds) / len(seconds) if seconds else None,
            "p95_ms": 1000 * seconds[(95 * len(seconds) + 99) // 100 - 1] if seconds else None,
        }
    return {"expected_names": len(entries), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse-easy", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(run(args.root, args.candidate, args.out, args.limit, args.reuse_easy), indent=2)
    )


if __name__ == "__main__":
    main()
