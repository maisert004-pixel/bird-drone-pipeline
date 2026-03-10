#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
RUNTIME_DIR = REPO_ROOT / "runtime"


def parse_args():
    p = argparse.ArgumentParser(description="One-click ground z=0 flow (camera + HTTP trigger to drone).")
    p.add_argument("--python-bin", default="python3")
    p.add_argument("--runner-script", default=str(SCRIPTS_DIR / "oneclick_camera_to_drone_http.py"))
    p.add_argument("--delay-sec", type=float, default=10.0)
    p.add_argument("--repeat-every-sec", type=float, default=80.0)
    p.add_argument("--max-age-sec", type=float, default=3.0)
    p.add_argument("--min-conf", type=float, default=0.70)
    p.add_argument("--endpoint", default="http://127.0.0.1:8080/go")
    p.add_argument("--visit-order", choices=["given", "nearest"], default="nearest")
    p.add_argument("--record-raw", action="store_true", help="Enable raw RTSP recording (disabled by default).")
    p.add_argument("--dry-run-drone", action="store_true")
    return p.parse_known_args()


def main() -> int:
    args, extra = parse_args()
    runner = str(Path(args.runner_script).expanduser())
    cmd = [
        args.python_bin,
        runner,
        "--delay-sec",
        str(args.delay_sec),
        "--repeat-every-sec",
        str(args.repeat_every_sec),
        "--max-age-sec",
        str(args.max_age_sec),
        "--min-conf",
        str(args.min_conf),
        "--endpoint",
        args.endpoint,
        "--latest-xy-file",
        str(RUNTIME_DIR / "latest_xy_ground_z0.json"),
        "--imgsz",
        "640",
        "--conf",
        "0.55",
        "--object_z_cm",
        "0",
        "--sample_point",
        "foot",
        "--no-height-aware",
        "--no-top1",
        "--visit-order",
        args.visit_order,
        "--post_affine_json",
        "",
        "--final_affine_json",
        "",
        "--residual_affine_json",
        "",
    ]
    if not args.record_raw:
        cmd.append("--no-record")
    if args.dry_run_drone:
        cmd.append("--dry-run-drone")
    if extra:
        cmd.extend(extra)
    print("[INFO] run:", " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
