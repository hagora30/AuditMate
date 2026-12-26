import csv
import json
import shutil
import subprocess

import pytest

from auditmate import gate_a

COLUMNS = [
    "hardware",
    "key",
    "engine",
    "doc_id",
    "kind",
    "level",
    "split",
    "seconds",
    "error",
    "hypothesis",
    "canonical_exact_pp",
]
A, B = "slow_good", "fast_ok"
PATHS = ("src/a.py", "tests/test_a.py")  # the files a test freeze binds to


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def _rows(split="validation", docs=40, a_acc=0.5, b_acc=0.5, b_amount=0.9, a_sec=0.6, b_sec=0.05):
    """Two engines on documents with an amount, an id and a name field each."""
    out = []
    for d in range(docs):
        level = "severe" if d % 4 == 0 else "clean"
        for kind in ("amount", "id", "name"):
            key = f"d{d}#{kind}"
            for engine, sec, acc in ((A, a_sec, a_acc), (B, b_sec, b_acc)):
                if engine == B and kind == "amount":
                    acc = b_amount
                ok = int((d * 7 + len(kind)) % 10 < acc * 10)
                out.append(
                    {
                        "key": key,
                        "engine": engine,
                        "doc_id": f"d{d}",
                        "kind": kind,
                        "level": level,
                        "split": split,
                        "seconds": sec,
                        "error": "",
                        "hypothesis": "x" if ok else "y",
                        "canonical_exact_pp": ok,
                    }
                )
    return out


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src" / "a.py").write_text("x = 1\n")
    (root / "tests" / "test_a.py").write_text("def test_a(): pass\n")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _grid(accs, secs, docs=40, split="validation", hardware=None):
    """Rows where engine e is right on exactly acc[e][kind] of the documents."""
    out = []
    for engine, by_kind in accs.items():
        for kind, acc in by_kind.items():
            right = round(acc * docs)
            for d in range(docs):
                ok = int(d < right)
                row = {
                    "key": f"d{d}#{kind}",
                    "engine": engine,
                    "doc_id": f"d{d}",
                    "kind": kind,
                    "level": "clean",
                    "split": split,
                    "seconds": secs[engine],
                    "error": "",
                    "hypothesis": "x" if ok else "y",
                    "canonical_exact_pp": ok,
                }
                if hardware:
                    row["hardware"] = hardware
                out.append(row)
    return out


def _runs(tmp_path, accs, secs, **kw):
    path = _write(tmp_path / "grid.csv", _grid(accs, secs, **kw))
    return gate_a.load_rows([path], "canonical_exact_pp")


SLOW_FAST = {"A": 0.6, "B": 0.05}


def test_search_router_tests_every_combination_and_respects_the_budget(tmp_path):
    accs = {
        "A": {"amount": 0.9, "id": 0.9, "name": 0.9},
        "B": {"amount": 0.5, "id": 0.5, "name": 0.5},
    }
    runs = _runs(tmp_path, accs, SLOW_FAST)
    result = gate_a.search_router(runs, gate_a.Criteria())
    assert result["combinations_tested"] == 8  # 2 engines ** 3 kinds
    # slow A on every kind costs 600 ms (infeasible); A on at most two kinds fits
    assert result["feasible"] == 7
    assert result["router"] == {"amount": "A", "id": "A", "name": "B"}
    assert result["top"][0]["mean_ms"] == pytest.approx((600 + 600 + 50) / 3)
    assert result["budget_ms"] == 500.0 and result["hardware"] == "cpu"


def test_search_router_counts_engines_to_the_power_of_kinds(tmp_path):
    accs = {e: {"amount": 0.5, "id": 0.5, "name": 0.5} for e in ("A", "B", "C")}
    runs = _runs(tmp_path, accs, {"A": 0.01, "B": 0.02, "C": 0.03})
    assert gate_a.search_router(runs, gate_a.Criteria())["combinations_tested"] == 27


def test_tie_margin_lets_the_secondary_kind_decide(tmp_path):
    accs = {
        "A": {"amount": 0.9, "id": 0.9, "name": 0.9},
        "B": {"amount": 0.5, "id": 0.875, "name": 0.5},  # 35 of 40 documents
    }
    runs = _runs(tmp_path, accs, SLOW_FAST)
    strict = gate_a.search_router(runs, gate_a.Criteria(primary_tie_margin=0.0))
    assert strict["router"] == {"amount": "A", "id": "A", "name": "B"}
    tied = gate_a.search_router(runs, gate_a.Criteria(primary_tie_margin=0.02))
    assert tied["router"] == {"amount": "A", "id": "B", "name": "A"}  # names win the tie
    assert tied["tied_on_primary"] > strict["tied_on_primary"]


def test_search_router_infeasible_budget_and_other_hardware(tmp_path):
    accs = {
        "A": {"amount": 0.9, "id": 0.9, "name": 0.9},
        "B": {"amount": 0.5, "id": 0.5, "name": 0.5},
    }
    runs = _runs(tmp_path, accs, SLOW_FAST)
    with pytest.raises(ValueError, match="no engine combination meets"):
        gate_a.search_router(runs, gate_a.Criteria(max_mean_latency_ms=10.0))
    gpu = gate_a.search_router(runs, gate_a.Criteria(), hardware="gpu-test")
    assert gpu["router"] == {"amount": "A", "id": "A", "name": "A"}  # budget not applied
    assert gpu["budget_ms"] is None and gpu["feasible"] == 8


def test_search_router_is_deterministic_for_identical_engines(tmp_path):
    accs = {e: {"amount": 0.5, "id": 0.5, "name": 0.5} for e in ("A", "B")}
    runs = _runs(tmp_path, accs, {"A": 0.01, "B": 0.01})
    first = gate_a.search_router(runs, gate_a.Criteria())
    assert first == gate_a.search_router(runs, gate_a.Criteria())
    assert set(first["router"].values()) == {"A"}  # ties resolve to the sorted assignment


def test_hardware_label_rules(tmp_path):
    cpu = _runs(tmp_path, {"A": {"amount": 0.5}}, {"A": 0.01})
    assert gate_a.hardware_label(cpu) == "cpu"  # column absent means cpu
    mixed = _grid({"A": {"amount": 0.5}}, {"A": 0.01}, hardware="cpu") + _grid(
        {"B": {"amount": 0.5}}, {"B": 0.01}, hardware="gpu-x"
    )
    runs = gate_a.load_rows([_write(tmp_path / "m.csv", mixed)], "canonical_exact_pp")
    with pytest.raises(ValueError, match="mix hardware labels"):
        gate_a.hardware_label(runs)


def test_freeze_requires_every_engine_on_the_same_fields(tmp_path, repo):
    rows = _rows()
    partial = [r for r in rows if not (r["engine"] == B and r["doc_id"] in {"d0", "d1"})]
    dev = _write(tmp_path / "partial.csv", partial)
    with pytest.raises(ValueError, match="cover different fields"):
        gate_a.freeze([dev], tmp_path / "c.json", repo=repo, paths=PATHS)


def test_freeze_records_router_search_and_hardware(tmp_path, repo):
    accs = {
        "A": {"amount": 0.9, "id": 0.9, "name": 0.9},
        "B": {"amount": 0.5, "id": 0.5, "name": 0.5},
    }
    dev = _write(tmp_path / "dev.csv", _grid(accs, SLOW_FAST, hardware="cpu"))
    cfg = gate_a.freeze([dev], tmp_path / "cfg.json", repo=repo, paths=PATHS)
    assert cfg["hardware"] == "cpu" and cfg["router"] == {"amount": "A", "id": "A", "name": "B"}
    search = cfg["router_search"]
    assert search["combinations_tested"] == 8 and len(search["top"]) >= 1
    assert cfg["dev_fields"] == 120 and list(cfg["criteria"]["secondary_kinds"]) == [
        "name",
        "currency",
    ]


def test_evaluate_reports_secondary_names_and_never_gates_on_them(tmp_path, repo):
    cfg = _config(tmp_path, repo)
    test = _write(tmp_path / "t.csv", _rows(split="test_seen", b_amount=0.95))
    report = gate_a.evaluate(cfg, [test])
    for cand in report["candidates"]:
        assert "name" in cand["secondary"] and cand["secondary"]["name"]["items"] == 40
        assert ("vs_baseline" in cand["secondary"]["name"]) == (not cand["is_baseline"])
        assert all(k["id"] != "names" for k in cand["checks"])  # not a gating criterion
    assert "name" in gate_a.format_report(report)


def test_evaluate_keeps_primary_scores_separate_from_secondary_scores(tmp_path, repo):
    cfg = _config(tmp_path, repo)
    cfg["router"].update(date=A, currency=B)
    rows = _grid(
        {
            A: {"amount": 0.25, "id": 0.5, "date": 0.75, "name": 0.9, "currency": 1.0},
            B: {"amount": 0.75, "id": 0.75, "date": 0.75, "name": 0.5, "currency": 0.0},
        },
        {A: 0.1, B: 0.05},
        split="validation",
    )
    report = gate_a.evaluate(cfg, [_write(tmp_path / "validation.csv", rows)], dev_dry_run=True)
    candidates = {c["name"]: c for c in report["candidates"]}
    assert candidates[A]["primary"]["point"] == pytest.approx(0.5)
    assert candidates[A]["secondary"]["currency"]["point"] == pytest.approx(1.0)
    assert candidates[B]["primary"]["point"] == pytest.approx(0.75)
    assert candidates[B]["secondary"]["currency"]["point"] == pytest.approx(0.0)
    assert candidates[A]["primary"]["lo"] < candidates[A]["primary"]["hi"]
    assert candidates[A]["primary"]["items"] == 120


def test_evaluate_separates_hardware_and_marks_gpu_latency_not_comparable(tmp_path, repo):
    cfg = _config(tmp_path, repo)
    gpu_rows = _rows(split="test_seen")
    for r in gpu_rows:
        r["hardware"] = "gpu-x"
    test = _write(tmp_path / "g.csv", gpu_rows)
    with pytest.raises(ValueError, match="evaluated separately"):
        gate_a.evaluate(cfg, [test])
    cfg["hardware"] = "gpu-x"
    report = gate_a.evaluate(cfg, [test])
    latency = {
        c["name"]: next(k for k in c["checks"] if k["id"] == "latency")
        for c in report["candidates"]
    }
    assert all(k["status"] == "n/a" for k in latency.values())
    assert report["hardware"] == "gpu-x"


def test_freeze_records_commit_and_refuses_dirty_tree_and_test_rows(tmp_path, repo):
    dev = _write(tmp_path / "dev.csv", _rows())
    out = tmp_path / "cfg.json"
    cfg = gate_a.freeze([dev], out, repo=repo, paths=PATHS)
    assert cfg["frozen"] and len(cfg["git_commit"]) == 40 and out.exists()
    assert cfg["postprocess"]["sha256"] and cfg["attestations"][A]["licence"] is None
    (repo / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(gate_a.FrozenError, match="commit your changes"):
        gate_a.freeze([dev], out, repo=repo, paths=PATHS)
    test_rows = _write(tmp_path / "t.csv", _rows(split="test_seen"))
    with pytest.raises(ValueError, match="test split"):
        gate_a.freeze([test_rows], out, repo=repo, allow_dirty=True, paths=PATHS)


def test_verify_frozen_detects_drift_in_frozen_files_only(tmp_path, repo):
    dev = _write(tmp_path / "dev.csv", _rows())
    cfg_path = tmp_path / "cfg.json"
    cfg = gate_a.freeze([dev], cfg_path, repo=repo, paths=PATHS)
    assert cfg["frozen_paths"] == list(PATHS) and set(cfg["frozen_sha256"]) == set(PATHS)
    assert gate_a.verify_frozen(cfg_path, repo)["frozen"]
    # later work elsewhere (new modules, other tests, notes) does not invalidate the freeze
    (repo / "src" / "gate_b_tools.py").write_text("y = 1\n")
    (repo / "tests" / "test_gate_b_tools.py").write_text("def test_y(): pass\n")
    (repo / "notes.txt").write_text("x")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "gate b work")
    assert gate_a.verify_frozen(cfg_path, repo)["frozen"]
    # an edit to a frozen file is caught, committed or not
    (repo / "src" / "a.py").write_text("x = 3\n")
    with pytest.raises(gate_a.FrozenError, match="uncommitted"):
        gate_a.verify_frozen(cfg_path, repo)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    with pytest.raises(gate_a.FrozenError, match="differ from frozen commit"):
        gate_a.verify_frozen(cfg_path, repo)
    with pytest.raises(gate_a.FrozenError, match="changed since the freeze"):
        gate_a.verify_frozen(cfg_path, repo)
    assert gate_a.verify_frozen(cfg_path, repo, allow_dirty=True)["frozen"]


def test_verify_frozen_rejects_missing_unfrozen_and_changed_rules(tmp_path, repo, monkeypatch):
    with pytest.raises(gate_a.FrozenError, match="--frozen-config"):
        gate_a.require_frozen(None)
    with pytest.raises(gate_a.FrozenError, match="does not exist"):
        gate_a.require_frozen(tmp_path / "missing.json")
    cfg_path = tmp_path / "cfg.json"
    cfg = gate_a.freeze([_write(tmp_path / "d.csv", _rows())], cfg_path, repo=repo, paths=PATHS)
    cfg["frozen"] = False
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(gate_a.FrozenError, match="not marked frozen"):
        gate_a.verify_frozen(cfg_path, repo)
    cfg["frozen"] = True
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(gate_a, "_postprocess_sha", lambda: "0" * 64)
    with pytest.raises(gate_a.FrozenError, match="field_postprocess.py changed"):
        gate_a.verify_frozen(cfg_path, repo)
    monkeypatch.undo()
    monkeypatch.setattr(gate_a.field_postprocess, "RULE_VERSION", "999")
    with pytest.raises(gate_a.FrozenError, match="rule version"):
        gate_a.verify_frozen(cfg_path, repo)


def _config(tmp_path, repo, attested=True, **crit):
    cfg = gate_a.freeze(
        [_write(tmp_path / "dev.csv", _rows())], tmp_path / "c.json", repo=repo, paths=PATHS
    )
    cfg["criteria"].update(n_boot=150, min_items=10, **crit)
    cfg["baseline"] = A
    cfg["router"] = {"amount": B, "id": A, "name": A}
    if attested:
        cfg["attestations"] = {e: {"licence": True, "windows_install": True} for e in (A, B)}
    return cfg


def test_evaluate_router_beats_baseline_but_latency_decides(tmp_path, repo):
    cfg = _config(tmp_path, repo)
    test = _write(tmp_path / "t.csv", _rows(split="test_seen", a_acc=0.5, b_amount=0.95))
    report = gate_a.evaluate(cfg, [test])
    cands = {c["name"]: c for c in report["candidates"]}
    assert set(cands) == {A, B, gate_a.ROUTER}
    assert cands[A]["is_baseline"] and cands[A]["checks"][0]["status"] == "reference"
    router = {k["id"]: k for k in cands[gate_a.ROUTER]["checks"]}
    assert router["superiority"]["status"] == "pass" and router["latency"]["status"] == "pass"
    assert cands[A]["latency"]["mean_ms_per_field"] == pytest.approx(600)
    assert {k["id"]: k["status"] for k in cands[A]["checks"]}["latency"] == "fail"
    # the slow baseline fails latency; a faster, significantly better candidate wins
    assert report["decision"]["selected"] in {gate_a.ROUTER, B}
    assert report["decision"]["status"] == "selected"
    assert "document" in gate_a.format_report(report) or "ms/doc" in gate_a.format_report(report)
    assert cands[gate_a.ROUTER]["latency"]["mean_ms_per_document"] > 0


def test_evaluate_keeps_baseline_when_nothing_is_significantly_better(tmp_path, repo):
    cfg = _config(tmp_path, repo, max_mean_latency_ms=1000.0)
    test = _write(tmp_path / "t.csv", _rows(split="test_seen", a_acc=0.5, b_acc=0.5, b_amount=0.5))
    report = gate_a.evaluate(cfg, [test])
    assert report["decision"] == {
        "selected": A,
        "status": "selected",
        "reason": "no candidate significantly improves on the baseline; keep the baseline",
    }


def test_evaluate_unattested_engines_make_the_decision_provisional(tmp_path, repo):
    cfg = _config(tmp_path, repo, attested=False)
    test = _write(tmp_path / "t.csv", _rows(split="test_seen", b_amount=0.95))
    report = gate_a.evaluate(cfg, [test])
    assert report["decision"]["status"] == "provisional"
    assert "attestations still pending" in report["decision"]["reason"]
    cfg["attestations"][B]["licence"] = False
    report = gate_a.evaluate(cfg, [test])
    router = next(c for c in report["candidates"] if c["name"] == gate_a.ROUTER)
    assert not router["eligible"] and not router["provisional"]


def test_evaluate_flags_empty_outputs_and_failures_and_no_decision(tmp_path, repo):
    cfg = _config(tmp_path, repo, max_mean_latency_ms=10.0)
    rows = _rows(split="test_seen")
    for r in rows:
        if r["engine"] == B and r["doc_id"] in {f"d{i}" for i in range(10)}:
            r["hypothesis"], r["error"] = "", "boom"
    report = gate_a.evaluate(cfg, [_write(tmp_path / "t.csv", rows)])
    checks = {
        k["id"]: k["status"] for c in report["candidates"] if c["name"] == B for k in c["checks"]
    }
    assert checks["empty_rate"] == "fail" and checks["failed_fields"] == "fail"
    assert report["decision"]["status"] == "none" and report["decision"]["selected"] is None


def test_evaluate_split_rules_and_missing_engines(tmp_path, repo):
    cfg = _config(tmp_path, repo)
    dev_rows = _write(tmp_path / "dev2.csv", _rows(split="validation"))
    with pytest.raises(ValueError, match="needs rows from split"):
        gate_a.evaluate(cfg, [dev_rows])
    assert gate_a.evaluate(cfg, [dev_rows], dev_dry_run=True)["candidates"]
    test = _write(tmp_path / "t.csv", _rows(split="test_seen"))
    with pytest.raises(ValueError, match="development rows"):
        gate_a.evaluate(cfg, [test], dev_dry_run=True)
    only_b = _write(tmp_path / "b.csv", [r for r in _rows(split="test_seen") if r["engine"] == B])
    with pytest.raises(ValueError, match="missing engines"):
        gate_a.evaluate(cfg, [only_b])


def test_cli_freeze_and_evaluate(tmp_path, repo, capsys, monkeypatch):
    monkeypatch.chdir(repo)
    dev = _write(tmp_path / "dev.csv", _rows())
    cfg = tmp_path / "cfg.json"
    assert gate_a.main(["freeze", str(dev), "--out", str(cfg), "--paths", *PATHS]) == 0
    assert "baseline" in capsys.readouterr().out
    test = _write(tmp_path / "t.csv", _rows(split="test_seen"))
    rep = tmp_path / "rep.json"
    code = gate_a.main(["evaluate", str(test), "--config", str(cfg), "--out", str(rep)])
    assert code == 0 and "decision:" in capsys.readouterr().out
    assert json.loads(rep.read_text(encoding="utf-8"))["decision"]["status"] in {
        "selected",
        "provisional",
        "none",
    }


def test_freeze_records_attestations_and_rejects_unknown_engines(tmp_path, repo):
    dev = _write(tmp_path / "dev.csv", _rows())
    attested = {A: {"licence": True, "windows_install": True}, B: {"licence": True}}
    cfg = gate_a.freeze([dev], tmp_path / "c.json", repo=repo, paths=PATHS, attestations=attested)
    assert cfg["attestations"][A] == {"licence": True, "windows_install": True}
    assert cfg["attestations"][B] == {"licence": True, "windows_install": None}
    with pytest.raises(ValueError, match="unknown engines"):
        gate_a.freeze([dev], tmp_path / "d.json", repo=repo, paths=PATHS, attestations={"x": {}})


def test_freeze_needs_at_least_one_existing_frozen_file(tmp_path, repo):
    dev = _write(tmp_path / "dev.csv", _rows())
    with pytest.raises(gate_a.FrozenError, match="none of the files to freeze"):
        gate_a.freeze([dev], tmp_path / "c.json", repo=repo)  # the default Gate A set is absent


def test_default_frozen_paths_cover_the_evaluation_code_and_exclude_cord_baseline():
    assert "src/auditmate/gate_a.py" in gate_a.FROZEN_PATHS
    assert "src/auditmate/field_postprocess.py" in gate_a.FROZEN_PATHS
    assert "src/auditmate/ocr_baseline.py" not in gate_a.FROZEN_PATHS  # CORU tooling
    assert all(p.startswith(("src/auditmate/", "tests/")) for p in gate_a.FROZEN_PATHS)


def test_cli_freeze_reads_an_attestations_file(tmp_path, repo, monkeypatch):
    monkeypatch.chdir(repo)
    dev = _write(tmp_path / "dev.csv", _rows())
    att = tmp_path / "att.json"
    att.write_text(json.dumps({A: {"licence": True, "windows_install": True}}))
    cfg = tmp_path / "cfg.json"
    code = gate_a.main(
        ["freeze", str(dev), "--out", str(cfg), "--paths", *PATHS, "--attestations", str(att)]
    )
    assert code == 0
    assert json.loads(cfg.read_text(encoding="utf-8"))["attestations"][A]["licence"] is True
