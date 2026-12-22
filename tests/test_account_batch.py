"""Interactive Steam account batch generator (no live browser/submit)."""

from __future__ import annotations

import importlib.util
import json
import random
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_batch_module():
    path = ROOT / "scripts" / "live" / "steam_account_batch.py"
    spec = importlib.util.spec_from_file_location("steam_account_batch", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


batch = _load_batch_module()


def test_generate_names_unique_and_formatted() -> None:
    names = batch.generate_names(random.Random(7), count=5)
    assert len(names) == 5 and len(set(names)) == 5
    for name in names:
        parts = name.split("_")
        assert len(parts) == 3
        assert parts[0].isalpha() and parts[1].isalpha()
        assert parts[2].isdigit() and len(parts[2]) == 4


def test_prompt_count_reprompts_until_valid() -> None:
    answers = iter(["abc", "0", str(batch.MAX_BATCH + 1), "3"])
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    assert batch.prompt_count(ask) == 3
    assert len(prompts) == 4


def test_prompt_count_quit_raises() -> None:
    try:
        batch.prompt_count(lambda _p: "q")
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("quit should raise KeyboardInterrupt")


def test_run_batch_creates_accounts_and_summary(tmp_path) -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []
    lines: list[str] = []

    def runner(argv: list[str]) -> int:
        calls.append(argv)
        label = argv[argv.index("--label") + 1]
        out_dir = tmp_path / "artifacts" / "runs" / label
        out_dir.mkdir(parents=True)
        (out_dir / "account_credentials.json").write_text(
            json.dumps(
                {
                    "email": f"{label}@gmail.com",
                    "account_name": f"user_{label}",
                    "password": "super-secret",
                    "steamid": "76561190000000001",
                    "account_created": True,
                }
            ),
            encoding="utf8",
        )
        return 0

    summary = batch.run_batch(
        2,
        label_prefix="testbatch",
        runner=runner,
        names_factory=lambda: ["quiet_lynx_1234", "calm_heron_5678"],
        delay=5.0,
        root=tmp_path,
        out=lines.append,
        sleep=sleeps.append,
    )

    assert summary["created"] == 2 and summary["failed"] == 0
    assert len(calls) == 2
    labels = [c[c.index("--label") + 1] for c in calls]
    assert labels == ["testbatch_01", "testbatch_02"]
    assert calls[0][calls[0].index("--names") + 1] == "quiet_lynx_1234,calm_heron_5678"
    assert sleeps == [5.0]
    summary_file = tmp_path / "artifacts" / "batches" / "testbatch.json"
    data = json.loads(summary_file.read_text(encoding="utf8"))
    assert data["created"] == 2
    serialized = json.dumps(data)
    assert "super-secret" not in serialized
    assert any("created user_testbatch_01" in line for line in lines)


def test_run_batch_stops_on_throttle_and_marks_skipped(tmp_path) -> None:
    attempts: list[str] = []

    def runner(argv: list[str]) -> int:
        label = argv[argv.index("--label") + 1]
        attempts.append(label)
        return 10

    summary = batch.run_batch(
        3,
        label_prefix="throttle",
        runner=runner,
        names_factory=lambda: ["a_b_1234"],
        delay=0.0,
        root=tmp_path,
        out=lambda _m: None,
        sleep=lambda _s: None,
    )
    assert attempts == ["throttle_01"]
    assert summary["created"] == 0
    assert summary["failed"] == 3
    assert [r.get("skipped", False) for r in summary["results"]] == [False, True, True]


def test_run_batch_parallel_runs_three_at_once(tmp_path) -> None:
    lock = threading.Lock()
    active = 0
    peak = 0

    def runner(argv: list[str]) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.15)
        with lock:
            active -= 1
        label = argv[argv.index("--label") + 1]
        out_dir = tmp_path / "artifacts" / "runs" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "account_credentials.json").write_text(
            json.dumps(
                {
                    "email": f"{label}@gmail.com",
                    "account_name": f"user_{label}",
                    "password": "super-secret",
                    "steamid": "76561190000000001",
                    "account_created": True,
                }
            ),
            encoding="utf8",
        )
        return 0

    summary = batch.run_batch(
        7,
        label_prefix="parallel",
        runner=runner,
        names_factory=lambda: ["quiet_lynx_1234"],
        delay=0.0,
        parallel=3,
        root=tmp_path,
        out=lambda _m: None,
        sleep=lambda _s: None,
    )
    assert summary["created"] == 7 and summary["failed"] == 0
    assert summary["parallel"] == 3
    assert peak == 3
    assert [r["index"] for r in summary["results"]] == list(range(1, 8))
    assert [r["label"] for r in summary["results"]] == [
        f"parallel_{i:02d}" for i in range(1, 8)
    ]
    data = json.loads(
        (tmp_path / "artifacts" / "batches" / "parallel.json").read_text("utf8")
    )
    assert "super-secret" not in json.dumps(data)


def test_run_batch_parallel_stops_launching_after_throttle(tmp_path) -> None:
    started: list[str] = []
    lock = threading.Lock()

    def runner(argv: list[str]) -> int:
        label = argv[argv.index("--label") + 1]
        with lock:
            started.append(label)
        time.sleep(0.05)
        return 10

    summary = batch.run_batch(
        6,
        label_prefix="throttled",
        runner=runner,
        names_factory=lambda: ["a_b_1234"],
        delay=0.0,
        parallel=3,
        root=tmp_path,
        out=lambda _m: None,
        sleep=lambda _s: None,
    )
    assert summary["created"] == 0
    assert summary["failed"] == 6
    assert len(started) <= 3
    assert all(not r["ok"] for r in summary["results"])


def test_run_batch_records_exceptions_and_continues(tmp_path) -> None:
    calls = {"n": 0}

    def runner(argv: list[str]) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return 0

    summary = batch.run_batch(
        2,
        label_prefix="errs",
        runner=runner,
        names_factory=lambda: ["a_b_1234"],
        delay=0.0,
        root=tmp_path,
        out=lambda _m: None,
        sleep=lambda _s: None,
    )
    assert calls["n"] == 2
    assert summary["results"][0]["rc"] == -1
    assert "boom" in summary["results"][0]["error"]
    assert summary["failed"] == 2

def test_run_batch_hybrid_forwards_flag(tmp_path) -> None:
    calls: list[list[str]] = []

    def runner(argv: list[str]) -> int:
        calls.append(argv)
        label = argv[argv.index("--label") + 1]
        out_dir = tmp_path / "artifacts" / "runs" / label
        out_dir.mkdir(parents=True)
        (out_dir / "account_credentials.json").write_text(
            json.dumps(
                {
                    "email": f"{label}@gmail.com",
                    "account_name": f"user_{label}",
                    "password": "super-secret",
                    "steamid": "76561190000000001",
                    "account_created": True,
                }
            ),
            encoding="utf8",
        )
        return 0

    summary = batch.run_batch(
        1,
        label_prefix="hybrid",
        runner=runner,
        names_factory=lambda: ["quiet_lynx_1234"],
        delay=0.0,
        hybrid=True,
        root=tmp_path,
        out=lambda _m: None,
        sleep=lambda _s: None,
    )
    assert summary["created"] == 1 and summary["hybrid"] is True
    assert "--hybrid" in calls[0]
