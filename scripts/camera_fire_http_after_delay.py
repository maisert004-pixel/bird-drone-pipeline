#!/usr/bin/env python3
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "runtime"


def main() -> int:
    p = argparse.ArgumentParser(description="Wait, then send latest XY to drone HTTP endpoint.")
    p.add_argument("--delay-sec", type=float, default=20.0)
    p.add_argument("--latest-xy-file", default=str(RUNTIME_DIR / "latest_xy.json"))
    p.add_argument("--max-age-sec", type=float, default=3.0)
    p.add_argument("--min-conf", type=float, default=0.70)
    p.add_argument("--endpoint", default="http://127.0.0.1:8080/go")
    p.add_argument("--token", default="", help="Optional token for X-Token header")
    p.add_argument("--dry-run", action="store_true", help="Ask drone endpoint to dry-run mission only")
    p.add_argument(
        "--visit-order",
        choices=["given", "nearest"],
        default="nearest",
        help="Order for multi-target mission when targets_cm is available.",
    )
    args = p.parse_args()

    wait_s = max(0.0, float(args.delay_sec))
    print(f"[INFO] waiting {wait_s:.1f}s ...")
    time.sleep(wait_s)

    src = Path(args.latest_xy_file).expanduser()
    if not src.exists():
        print(f"[ERR] latest xy file not found after wait: {src}")
        return 2

    data = json.loads(src.read_text(encoding="utf-8"))
    x = float(data["x_cm"])
    y = float(data["y_cm"])
    conf = float(data.get("conf", 0.0))
    targets_raw = data.get("targets_cm")
    targets = []
    if isinstance(targets_raw, list):
        for t in targets_raw:
            if not isinstance(t, dict):
                continue
            if "x_cm" not in t or "y_cm" not in t:
                continue
            try:
                tx = float(t["x_cm"])
                ty = float(t["y_cm"])
                tc = float(t.get("conf", conf))
                targets.append({"x_cm": tx, "y_cm": ty, "conf": tc})
            except Exception:
                continue
    if targets:
        # Keep backward-compatible single x/y fields and use best confidence as request-level conf.
        best = max(targets, key=lambda t: t["conf"])
        x = float(best["x_cm"])
        y = float(best["y_cm"])
        conf = float(best["conf"])
    age = time.time() - float(data.get("updated_at_unix", 0.0))
    if age > args.max_age_sec:
        print(f"[ERR] latest xy stale: age={age:.2f}s > {args.max_age_sec:.2f}s")
        return 3
    if conf < args.min_conf:
        print(f"[ERR] conf too low: conf={conf:.3f} < {args.min_conf:.3f}")
        return 4

    payload = {
        "x_cm": x,
        "y_cm": y,
        "conf": conf,
        "dry_run": bool(args.dry_run),
    }
    if targets:
        payload["targets_cm"] = targets
        payload["visit_order"] = args.visit_order
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if args.token.strip():
        headers["X-Token"] = args.token.strip()

    req = urllib.request.Request(args.endpoint, data=body, headers=headers, method="POST")
    print(f"[INFO] POST {args.endpoint} payload={payload}")
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            print(f"[INFO] status={resp.status} body={txt}")
            return 0 if 200 <= resp.status < 300 else 5
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        # Endpoint returns 409 when a previous mission is still running.
        # Treat as a soft skip so periodic trigger loops can continue automatically.
        if e.code == 409:
            print(f"[WARN] endpoint busy (409), skip this round. body={body}")
            return 0
        print(f"[ERR] http error: status={e.code} body={body}")
        return 6
    except Exception as e:
        print(f"[ERR] request failed: {e}")
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
