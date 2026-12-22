"""Batch generator for Steam accounts via hidden-desktop SmailPro.

Run it and it asks how many Steam accounts you want, then creates them up to
``--parallel`` at a time (3 by default) using the fully hidden pipeline in
``account_via_smailpro.py``:

  * each account gets a fresh temporary Gmail from a keyless SmailPro profile
    on a private hidden Windows desktop,
  * one isolated hidden-desktop Edge profile opens the Steam join page,
    solves hCaptcha over CDP, and submits the form once,
  * the verification mail is read via SmailPro, the account is completed on
    ``/join/completesignup``, and credentials are saved under
    ``artifacts/runs/<label>/account_credentials.json``.

Parallel runs execute in worker threads of one process, so the CLIP/SAM models
are loaded once and shared; each account still has its own hidden browsers and
its own probe directory under ``artifacts/runs/<label>/steam_client_probe``.
Shared JSON ledgers are locked and the vault is updated under a lock.

Nothing appears on the user's desktop.  Passwords are never printed; they
stay in each run's credentials file.

Usage:
  python scripts/live/steam_account_batch.py
  python scripts/live/steam_account_batch.py --count 10
  python scripts/live/steam_account_batch.py --count 10 --parallel 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "live"))

MAX_BATCH = 25
DEFAULT_PARALLEL = 3

ADJECTIVES = (
    "amber", "brisk", "calm", "cobalt", "crimson", "dusky", "ember", "fleet",
    "frosty", "golden", "hazel", "ivory", "jolly", "keen", "lunar", "mellow",
    "misty", "nimble", "opal", "pine", "quiet", "rapid", "silver", "sunny",
    "tidal", "umber", "velvet", "witty", "zesty",
)
NOUNS = (
    "badger", "comet", "falcon", "glacier", "harbor", "heron", "kestrel",
    "lantern", "lynx", "meadow", "otter", "panda", "quartz", "raven",
    "sparrow", "swift", "thistle", "vervet", "willow", "zephyr",
)


def generate_names(rng: random.Random | None = None, count: int = 3) -> list[str]:
    """Return unique Steam account-name candidates like ``quiet_lynx_4821``."""
    rng = rng or random.Random()
    names: list[str] = []
    seen: set[str] = set()
    guard = 0
    while len(names) < count and guard < count * 100:
        guard += 1
        name = f"{rng.choice(ADJECTIVES)}_{rng.choice(NOUNS)}_{rng.randint(1000, 9999)}"
        if name not in seen:
            seen.add(name)
            names.append(name)
    if len(names) < count:
        raise RuntimeError("could not generate enough unique account names")
    return names


def prompt_count(ask: Callable[[str], str] = input) -> int:
    """Ask how many accounts to generate; re-prompt until valid."""
    while True:
        try:
            raw = ask(f"How many Steam accounts do you want to generate? (1-{MAX_BATCH}) ")
        except EOFError:
            raise KeyboardInterrupt from None
        raw = raw.strip()
        if raw.isdigit() and 1 <= int(raw) <= MAX_BATCH:
            return int(raw)
        if raw.lower() in {"q", "quit", "exit"}:
            raise KeyboardInterrupt
        print(f"Please enter a whole number between 1 and {MAX_BATCH}.")


def _load_pipeline():
    import account_via_smailpro  # noqa: PLC0415

    return account_via_smailpro


def run_batch(
    count: int,
    *,
    label_prefix: str,
    runner: Callable[[list[str]], int] | None = None,
    names_factory: Callable[[], list[str]] | None = None,
    timeout: float = 300.0,
    poll: float = 5.0,
    attempts: int = 3,
    delay: float = 15.0,
    stop_on_error: bool = False,
    parallel: int = 1,
    hybrid: bool = False,
    root: Path | str = ROOT,
    out: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Generate ``count`` accounts, running up to ``parallel`` at once.

    ``delay`` is the pause between accounts in sequential mode and the start
    spacing between account launches in parallel mode.  If a run returns a
    throttle/stale-token exit code (10/8), or any failure with
    ``stop_on_error``, no new accounts are started; already-running accounts
    finish normally.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    if parallel < 1:
        raise ValueError("parallel must be at least 1")
    root_path = Path(root)
    out_lock = threading.Lock()

    def emit(message: str) -> None:
        with out_lock:
            out(message)

    if runner is None:
        def runner(argv: list[str]) -> int:  # type: ignore[no-redef]
            label = argv[argv.index("--label") + 1]
            probe_dir = root_path / "artifacts" / "runs" / label / "steam_client_probe"
            from steamgen.steam import join_flow as jf  # noqa: PLC0415

            token = jf.set_run_out(probe_dir)
            try:
                return int(_load_pipeline().main(argv))
            finally:
                jf.reset_run_out(token)

    if names_factory is None:
        names_factory = lambda: generate_names(count=3)  # noqa: E731

    def record_entry(
        index: int, label: str, rc: int, started: float, error: str | None
    ) -> dict:
        creds_path = root_path / "artifacts" / "runs" / label / "account_credentials.json"
        entry: dict = {
            "index": index,
            "label": label,
            "rc": rc,
            "run_dir": f"artifacts/runs/{label}",
            "ok": False,
            "elapsed_s": round(time.time() - started, 1),
        }
        if error:
            entry["error"] = error
        try:
            creds = json.loads(creds_path.read_text(encoding="utf8"))
        except Exception:  # noqa: BLE001
            creds = None
        if isinstance(creds, dict) and creds.get("account_created"):
            entry.update(
                {
                    "ok": True,
                    "account_name": creds.get("account_name"),
                    "steamid": creds.get("steamid"),
                    "email": creds.get("email"),
                    "credentials": f"artifacts/runs/{label}/account_credentials.json",
                }
            )
            emit(
                f"  created {entry['account_name']} (SteamID {entry['steamid']}) "
                f"-> {entry['credentials']}"
            )
        else:
            emit(f"  failed (rc={rc})" + (f": {error}" if error else ""))
        return entry

    results: list[dict] = []
    if parallel <= 1:
        for index in range(1, count + 1):
            label = f"{label_prefix}_{index:02d}"
            names = names_factory()
            argv = [
                "--label", label,
                "--names", ",".join(names),
                "--timeout", str(timeout),
                "--poll", str(poll),
                "--attempts", str(attempts),
            ]
            if hybrid:
                argv.append("--hybrid")
            emit(f"[{index}/{count}] generating account (run label: {label})")
            started = time.time()
            error = None
            try:
                rc = int(runner(argv))
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001 - record and continue with next account
                rc = -1
                error = f"{type(exc).__name__}: {exc}"
            entry = record_entry(index, label, rc, started, error)
            results.append(entry)

            # A stale token or Steam throttle will fail the remaining accounts too.
            if not entry["ok"] and (stop_on_error or rc in (8, 10)):
                emit(f"  stopping batch after rc={rc}")
                for j in range(index + 1, count + 1):
                    results.append(
                        {
                            "index": j,
                            "label": f"{label_prefix}_{j:02d}",
                            "rc": None,
                            "run_dir": f"artifacts/runs/{label_prefix}_{j:02d}",
                            "ok": False,
                            "skipped": True,
                        }
                    )
                break
            if index < count and delay > 0:
                emit(f"  waiting {delay:.0f}s before the next account")
                sleep(delay)
    else:
        # Generate names on the calling thread so a custom names_factory does
        # not need to be thread-safe.
        specs: list[tuple[int, str, list[str]]] = []
        for index in range(1, count + 1):
            specs.append((index, f"{label_prefix}_{index:02d}", names_factory()))

        stop_event = threading.Event()
        start_lock = threading.Lock()
        next_start = [0.0]

        def run_one(spec: tuple[int, str, list[str]]) -> dict:
            index, label, names = spec
            if stop_event.is_set():
                return {
                    "index": index,
                    "label": label,
                    "rc": None,
                    "run_dir": f"artifacts/runs/{label}",
                    "ok": False,
                    "skipped": True,
                }

            if delay > 0:
                # Space account launches (default 15s) so three accounts do
                # not hit Steam and SmailPro at the exact same instant.
                with start_lock:
                    if stop_event.is_set():
                        return {
                            "index": index,
                            "label": label,
                            "rc": None,
                            "run_dir": f"artifacts/runs/{label}",
                            "ok": False,
                            "skipped": True,
                        }
                    wait = next_start[0] - time.monotonic()
                    if wait > 0:
                        if sleep is time.sleep:
                            # Wake immediately if another worker hits a
                            # throttle and stops the batch.
                            stop_event.wait(wait)
                        else:
                            sleep(wait)
                    if stop_event.is_set():
                        return {
                            "index": index,
                            "label": label,
                            "rc": None,
                            "run_dir": f"artifacts/runs/{label}",
                            "ok": False,
                            "skipped": True,
                        }
                    next_start[0] = time.monotonic() + delay

            if stop_event.is_set():
                return {
                    "index": index,
                    "label": label,
                    "rc": None,
                    "run_dir": f"artifacts/runs/{label}",
                    "ok": False,
                    "skipped": True,
                }

            argv = [
                "--label", label,
                "--names", ",".join(names),
                "--timeout", str(timeout),
                "--poll", str(poll),
                "--attempts", str(attempts),
            ]
            if hybrid:
                argv.append("--hybrid")
            emit(
                f"[{index}/{count}] generating account (run label: {label}, "
                f"parallel slot)"
            )
            started = time.time()
            error = None
            try:
                rc = int(runner(argv))
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                rc = -1
                error = f"{type(exc).__name__}: {exc}"
            entry = record_entry(index, label, rc, started, error)
            if not entry["ok"] and (stop_on_error or rc in (8, 10)):
                stop_event.set()
                emit(f"  stopping batch after rc={rc}")
            return entry

        workers = min(int(parallel), count)
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="steamgen-account"
        ) as pool:
            results = list(pool.map(run_one, specs))

    created = sum(1 for entry in results if entry.get("ok"))
    summary = {
        "label_prefix": label_prefix,
        "requested": count,
        "parallel": int(parallel),
        "hybrid": bool(hybrid),
        "created": created,
        "failed": sum(1 for r in results if not r["ok"]),
        "results": results,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    summary_path = root_path / "artifacts" / "batches" / f"{label_prefix}.json"
    try:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
        )
    except Exception as exc:  # noqa: BLE001 - summary is informational
        emit(f"could not write batch summary: {exc}")
    summary["summary_path"] = str(summary_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ask how many Steam accounts to generate, then create them "
                    "up to --parallel at a time in fully hidden browsers.",
    )
    ap.add_argument("--count", type=int, default=None,
                    help="number of accounts (skips the interactive question)")
    ap.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL,
                    help=f"accounts to generate at once (default {DEFAULT_PARALLEL})")
    ap.add_argument("--label-prefix", default=None,
                    help="prefix for run folders (default batch_YYYYMMDD_HHMMSS)")
    ap.add_argument("--names-per-run", type=int, default=3,
                    help="account-name candidates tried per account (default 3)")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="seconds to wait for each verification email")
    ap.add_argument("--poll", type=float, default=5.0,
                    help="seconds between inbox polls")
    ap.add_argument("--attempts", type=int, default=3,
                    help="max join attempts on non-submitting challenge failures")
    ap.add_argument("--delay", type=float, default=15.0,
                    help="seconds between accounts / starts (default 15)")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="stop the batch after the first failed account")
    ap.add_argument("--hybrid", action="store_true",
                    help="use hidden browsers only for SmailPro + hCaptcha and "
                         "do Steam submit/verify/create over plain HTTP")
    args = ap.parse_args(argv)

    count = args.count
    if count is None:
        try:
            count = prompt_count()
        except KeyboardInterrupt:
            print("\ncancelled")
            return 130
    if count < 1 or count > MAX_BATCH:
        print(f"count must be between 1 and {MAX_BATCH}", file=sys.stderr)
        return 2
    if args.parallel < 1 or args.parallel > MAX_BATCH:
        print(f"parallel must be between 1 and {MAX_BATCH}", file=sys.stderr)
        return 2
    prefix = args.label_prefix or time.strftime("batch_%Y%m%d_%H%M%S")
    print(
        f"Generating {count} Steam account(s) {args.parallel} at a time. Each uses "
        f"a fresh temporary SmailPro inbox and one Steam signup submission, all "
        f"on hidden desktops."
    )
    summary = run_batch(
        count,
        label_prefix=prefix,
        names_factory=lambda: generate_names(count=max(1, args.names_per_run)),
        timeout=args.timeout,
        poll=args.poll,
        attempts=args.attempts,
        delay=args.delay,
        stop_on_error=args.stop_on_error,
        parallel=args.parallel,
        hybrid=args.hybrid,
    )
    print(
        f"Done: {summary['created']}/{summary['requested']} account(s) created. "
        f"Summary: {summary['summary_path']}"
    )
    for row in summary["results"]:
        if row.get("ok"):
            print(f"  {row['account_name']} ({row['steamid']}) -> {row['credentials']}")
    return 0 if summary["created"] == summary["requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
