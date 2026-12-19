"""Download task images and configs captured by probe_hooks."""

import json
import urllib.request
from pathlib import Path

ROOT = Path("artifacts/collected/hooks")
OUT = Path("artifacts/collected/tasks")


def main():
    for name in ("easy", "moderate", "discord"):
        d = json.loads((ROOT / name / "dump.json").read_text(encoding="utf8"))
        setups = d.get("setups") or []
        if not setups:
            print(name, "no setup")
            continue
        s = json.loads(setups[0]["data"])
        print(name, "|", s["requester_question"], "| type:", s["request_type"], "| tasks:", len(s["tasklist"]))
        rc = s["request_config"]
        print(
            "   config: shape", rc["shape_type"],
            "min", rc["min_shapes_per_image"],
            "max", rc["max_shapes_per_image"],
        )
        dest = OUT / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "setup.json").write_text(json.dumps(s, indent=2), encoding="utf8")
        for i, t in enumerate(s["tasklist"]):
            uri = t["datapoint_uri"]
            try:
                req = urllib.request.Request(uri, headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=30).read()
                suffix = Path(uri.split("?")[0]).suffix or ".jpg"
                p = dest / f"task{i}{suffix}"
                p.write_bytes(data)
                print("   saved", p, len(data))
            except Exception as e:
                print("   ERR", i, e)


if __name__ == "__main__":
    main()
