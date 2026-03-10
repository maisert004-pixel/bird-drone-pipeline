#!/usr/bin/env python3
import argparse
from datetime import datetime
import signal
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
CONFIGS_DIR = REPO_ROOT / "configs"
MODELS_DIR = REPO_ROOT / "models"
RUNTIME_DIR = REPO_ROOT / "runtime"


def build_live_cmd(args):
    cmd = [
        args.python_bin,
        str(Path(args.live_script).expanduser()),
        "--model",
        args.model,
        "--source1",
        args.source1,
        "--source2",
        "",
        "--calib1",
        args.calib1,
        "--calib2",
        args.calib2,
        "--device",
        args.device,
        "--imgsz",
        str(args.imgsz),
        "--conf",
        str(args.conf),
        "--class-id",
        str(args.class_id),
        "--min-box-area",
        str(args.min_box_area),
        "--ema-alpha",
        str(args.ema_alpha),
        "--print-hz",
        str(args.print_hz),
        "--height-aware",
        "--camera-x-cm",
        str(args.camera_x_cm),
        "--camera-y-cm",
        str(args.camera_y_cm),
        "--camera-z-cm",
        str(args.camera_z_cm),
        "--object-z-cm",
        str(args.object_z_cm),
        "--sample-point",
        args.sample_point,
        "--post-affine-json",
        args.post_affine_json,
        "--final-affine-json",
        args.final_affine_json,
        "--residual-affine-json",
        args.residual_affine_json,
        "--latest-xy-file",
        args.latest_xy_file,
    ]
    if not args.height_aware:
        cmd.remove("--height-aware")
    if args.top1:
        cmd.append("--top1")
    if args.record_overlay:
        cmd.append("--save-overlay-video")
        if str(args.overlay_video_path).strip():
            cmd.extend(["--overlay-video-path", args.overlay_video_path])
        cmd.extend(["--overlay-video-fps", str(args.overlay_fps)])
    return cmd


def build_fire_cmd(args, delay_sec=None):
    delay_value = args.delay_sec if delay_sec is None else delay_sec
    cmd = [
        args.python_bin,
        str(Path(args.fire_script).expanduser()),
        "--delay-sec",
        str(delay_value),
        "--latest-xy-file",
        args.latest_xy_file,
        "--max-age-sec",
        str(args.max_age_sec),
        "--min-conf",
        str(args.min_conf),
        "--endpoint",
        args.endpoint,
        "--visit-order",
        args.visit_order,
    ]
    if args.token.strip():
        cmd.extend(["--token", args.token.strip()])
    if args.dry_run_drone:
        cmd.append("--dry-run")
    return cmd


def build_record_cmd(args, output_path: Path):
    return [
        args.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-rtsp_transport",
        "tcp",
        "-i",
        args.source1,
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def stop_proc(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5)
    except Exception:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


def parse_args():
    p = argparse.ArgumentParser(description="One-click HTTP mode: start live and fire /go once or periodically.")
    p.add_argument("--python-bin", default="python3.10")
    p.add_argument("--live-script", default=str(SCRIPTS_DIR / "live_yolo_roommap_heightaware.py"))
    p.add_argument("--fire-script", default=str(SCRIPTS_DIR / "camera_fire_http_after_delay.py"))
    p.add_argument("--delay-sec", type=float, default=20.0)
    p.add_argument("--latest-xy-file", default=str(RUNTIME_DIR / "latest_xy.json"))
    p.add_argument("--max-age-sec", type=float, default=3.0)
    p.add_argument("--min-conf", type=float, default=0.70)
    p.add_argument("--endpoint", default="http://127.0.0.1:8080/go")
    p.add_argument("--token", default="")
    p.add_argument("--dry-run-drone", action="store_true")
    p.add_argument(
        "--visit-order",
        choices=["given", "nearest"],
        default="nearest",
        help="Waypoint order when multi-target data is available.",
    )
    p.add_argument(
        "--repeat-every-sec",
        type=float,
        default=0.0,
        help="If >0, keep firing automatically in this interval (seconds) until Ctrl+C.",
    )
    p.add_argument(
        "--max-rounds",
        type=int,
        default=0,
        help="Optional limit for total fire rounds (0 = unlimited when repeat mode is on).",
    )
    p.add_argument("--stop-live", action="store_true", help="Stop live when firing loop ends (default keeps live running).")
    p.add_argument(
        "--exit-after-fire",
        action="store_true",
        help="Exit right after firing (default keeps this process attached to live until Ctrl+C).",
    )
    p.add_argument("--record", dest="record", action="store_true", default=True, help="Record source1 while running.")
    p.add_argument("--no-record", dest="record", action="store_false", help="Disable recording.")
    p.add_argument("--ffmpeg-bin", default="ffmpeg")
    p.add_argument("--recordings-dir", default=str(RUNTIME_DIR / "recordings"))
    p.add_argument("--record-overlay", dest="record_overlay", action="store_true", default=True, help="Record YOLO overlay video from live window.")
    p.add_argument("--no-record-overlay", dest="record_overlay", action="store_false", help="Disable YOLO overlay recording.")
    p.add_argument("--overlay-recordings-dir", default=str(RUNTIME_DIR / "recordings"))
    p.add_argument("--overlay-fps", type=float, default=20.0)

    # Live defaults (single target)
    p.add_argument("--model", default=str(MODELS_DIR / "best.pt"))
    p.add_argument("--source1", default="rtsp://127.0.0.1:8554/live/iphone1")
    p.add_argument("--calib1", default=str(CONFIGS_DIR / "calib_camera1.example.json"))
    p.add_argument("--calib2", default=str(CONFIGS_DIR / "calib_camera2.example.json"))
    p.add_argument("--device", default="mps")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--conf", type=float, default=0.70)
    p.add_argument("--class_id", type=int, default=0)
    p.add_argument("--min_box_area", type=float, default=0.0)
    p.add_argument("--top1", dest="top1", action="store_true", default=True, help="Keep only top confidence detection.")
    p.add_argument("--no-top1", dest="top1", action="store_false", help="Allow multiple detections per frame.")
    p.add_argument("--ema_alpha", type=float, default=0.08)
    p.add_argument("--print_hz", type=float, default=2.0)
    p.add_argument("--camera_x_cm", type=float, default=-480.0)
    p.add_argument("--camera_y_cm", type=float, default=200.0)
    p.add_argument("--camera_z_cm", type=float, default=166.0)
    p.add_argument("--object_z_cm", type=float, default=110.0)
    p.add_argument("--height-aware", dest="height_aware", action="store_true", default=True)
    p.add_argument("--no-height-aware", dest="height_aware", action="store_false")
    p.add_argument("--sample_point", choices=["center", "foot"], default="center")
    p.add_argument("--post_affine_json", default=str(CONFIGS_DIR / "world_correction.example.json"))
    p.add_argument("--final_affine_json", default=str(CONFIGS_DIR / "final_correction.example.json"))
    p.add_argument("--residual_affine_json", default=str(CONFIGS_DIR / "residual_correction.example.json"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    Path(args.latest_xy_file).expanduser().parent.mkdir(parents=True, exist_ok=True)

    repeat_sec = max(0.0, float(args.repeat_every_sec))
    max_rounds = max(0, int(args.max_rounds))
    if args.record_overlay:
        overlay_dir = Path(args.overlay_recordings_dir).expanduser()
        overlay_dir.mkdir(parents=True, exist_ok=True)
        args.overlay_video_path = str(overlay_dir / f"yolo_overlay_iphone1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        print(f"[INFO] overlay recording file: {args.overlay_video_path}")
    else:
        args.overlay_video_path = ""
    live_cmd = build_live_cmd(args)
    record_proc = None
    if args.record:
        rec_dir = Path(args.recordings_dir).expanduser()
        rec_dir.mkdir(parents=True, exist_ok=True)
        rec_file = rec_dir / f"iphone1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        record_cmd = build_record_cmd(args, rec_file)
        print("[INFO] start record:", " ".join(record_cmd))
        record_proc = subprocess.Popen(record_cmd)
        time.sleep(0.6)
        if record_proc.poll() is not None:
            print("[ERR] record process exited early")
            return 3
        print(f"[INFO] recording file: {rec_file}")

    print("[INFO] start live:", " ".join(live_cmd))
    live_proc = subprocess.Popen(live_cmd)
    time.sleep(1.5)
    if live_proc.poll() is not None:
        print("[ERR] live process exited early")
        if record_proc is not None:
            stop_proc(record_proc)
        return 2

    try:
        rounds = 0
        last_rc = 0
        fire_cmd = build_fire_cmd(args, delay_sec=args.delay_sec)
        print("[INFO] fire flow:", " ".join(fire_cmd))
        rc = subprocess.run(fire_cmd).returncode
        rounds += 1
        last_rc = rc
        print(f"[INFO] fire result rc={rc} round={rounds}")
        if args.stop_live:
            stop_proc(live_proc)
            if record_proc is not None:
                stop_proc(record_proc)
            return last_rc
        if args.exit_after_fire and repeat_sec <= 0:
            if record_proc is not None:
                stop_proc(record_proc)
            return last_rc

        if repeat_sec > 0:
            print(f"[INFO] repeat mode enabled: interval={repeat_sec:.1f}s max_rounds={max_rounds or 'unlimited'}")
            while True:
                if max_rounds > 0 and rounds >= max_rounds:
                    print(f"[INFO] reached max_rounds={max_rounds}, stop firing loop.")
                    break
                if live_proc.poll() is not None:
                    print("[WARN] live process exited; stop firing loop.")
                    break
                fire_cmd = build_fire_cmd(args, delay_sec=repeat_sec)
                print("[INFO] fire flow:", " ".join(fire_cmd))
                rc = subprocess.run(fire_cmd).returncode
                rounds += 1
                last_rc = rc
                print(f"[INFO] fire result rc={rc} round={rounds}")
                if args.exit_after_fire:
                    break
            if args.stop_live:
                stop_proc(live_proc)
                if record_proc is not None:
                    stop_proc(record_proc)
                return last_rc

        print("[INFO] fire done; live is still running (Ctrl+C to stop).")
        live_proc.wait()
        if record_proc is not None:
            stop_proc(record_proc)
        return last_rc
    except KeyboardInterrupt:
        print("\n[INFO] interrupted, stopping live...")
        stop_proc(live_proc)
        if record_proc is not None:
            stop_proc(record_proc)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
