#!/usr/bin/env python3
import argparse
import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


@dataclass
class AppState:
    busy: bool = False
    current_job_id: str | None = None
    current_started_unix: float | None = None
    last_result: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def build_go_cmd(args, payload: dict[str, Any]) -> list[str]:
    targets_raw = payload.get("targets_cm")
    targets: list[tuple[float, float]] = []
    if isinstance(targets_raw, list):
        for t in targets_raw:
            if not isinstance(t, dict):
                continue
            if "x_cm" not in t or "y_cm" not in t:
                continue
            targets.append((float(t["x_cm"]), float(t["y_cm"])))

    target_height = int(payload.get("target_height", args.target_height))
    speed = int(payload.get("speed", args.speed))
    y_positive = str(payload.get("y_positive", args.y_positive))
    no_return_home = bool(payload.get("no_return_home", args.no_return_home))
    dry_run = bool(payload.get("dry_run", False))
    visit_order = str(payload.get("visit_order", "nearest")).strip().lower() or "nearest"
    if visit_order not in ("given", "nearest"):
        visit_order = "nearest"

    base_cmd = [
        args.python_bin,
        str(Path(args.go_script).expanduser()),
        "--map-mode",
        args.map_mode,
        "--target-height",
        str(target_height),
        "--speed",
        str(speed),
        "--y-positive",
        y_positive,
        "--max-x",
        str(args.max_x),
        "--max-y",
        str(args.max_y),
    ]
    if no_return_home:
        base_cmd.append("--no-return-home")
    if dry_run:
        base_cmd.append("--dry-run")

    if targets:
        cmd = list(base_cmd)
        cmd.extend(["--visit-order", visit_order])
        for x, y in targets:
            cmd.extend(["--waypoint", f"{x:.3f},{y:.3f}"])
        return cmd

    x = float(payload["x_cm"])
    y = float(payload["y_cm"])
    cmd = list(base_cmd)
    cmd.extend(["--target-x", f"{x:.3f}", "--target-y", f"{y:.3f}"])
    return cmd


def run_job_in_background(job_id: str, cmd: list[str], state: AppState):
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    finished = time.time()
    with state.lock:
        state.busy = False
        state.current_job_id = None
        state.current_started_unix = None
        state.last_result = {
            "job_id": job_id,
            "rc": proc.returncode,
            "started_unix": started,
            "finished_unix": finished,
            "duration_sec": round(finished - started, 3),
            "cmd": cmd,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-4000:],
        }
    print(f"[JOB {job_id}] done rc={proc.returncode}")


def make_handler(args, state: AppState):
    token = args.token.strip()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: dict[str, Any]):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _parse_json(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            raw = self.rfile.read(length) if length > 0 else b""
            if not raw:
                return {}
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return None

        def _auth_ok(self) -> bool:
            if not token:
                return True
            x_token = (self.headers.get("X-Token") or "").strip()
            auth = (self.headers.get("Authorization") or "").strip()
            if x_token == token:
                return True
            if auth.startswith("Bearer ") and auth[7:].strip() == token:
                return True
            return False

        def do_GET(self):
            if self.path == "/health":
                with state.lock:
                    busy = state.busy
                    current_job_id = state.current_job_id
                return self._json(200, {"ok": True, "busy": busy, "current_job_id": current_job_id})

            if self.path == "/status":
                with state.lock:
                    payload = {
                        "ok": True,
                        "busy": state.busy,
                        "current_job_id": state.current_job_id,
                        "current_started_unix": state.current_started_unix,
                        "last_result": state.last_result,
                    }
                return self._json(200, payload)

            return self._json(404, {"ok": False, "error": "not_found"})

        def do_POST(self):
            if self.path != "/go":
                return self._json(404, {"ok": False, "error": "not_found"})

            if not self._auth_ok():
                return self._json(401, {"ok": False, "error": "unauthorized"})

            payload = self._parse_json()
            if payload is None:
                return self._json(400, {"ok": False, "error": "invalid_json"})

            has_single = ("x_cm" in payload and "y_cm" in payload)
            has_multi = isinstance(payload.get("targets_cm"), list) and len(payload.get("targets_cm")) > 0
            if not has_single and not has_multi:
                return self._json(400, {"ok": False, "error": "x_cm_and_y_cm_or_targets_cm_required"})

            try:
                conf = float(payload.get("conf", 1.0))
            except Exception:
                return self._json(400, {"ok": False, "error": "invalid_conf"})
            if conf < float(args.min_conf):
                return self._json(422, {"ok": False, "error": "conf_too_low", "conf": conf, "min_conf": args.min_conf})

            with state.lock:
                if state.busy:
                    return self._json(409, {"ok": False, "error": "busy", "current_job_id": state.current_job_id})
                state.busy = True
                state.current_job_id = str(uuid.uuid4())
                state.current_started_unix = time.time()
                job_id = state.current_job_id

            try:
                cmd = build_go_cmd(args, payload)
            except Exception as e:
                with state.lock:
                    state.busy = False
                    state.current_job_id = None
                    state.current_started_unix = None
                return self._json(400, {"ok": False, "error": "invalid_payload", "detail": str(e)})

            th = threading.Thread(target=run_job_in_background, args=(job_id, cmd, state), daemon=True)
            th.start()
            return self._json(202, {"ok": True, "job_id": job_id, "cmd": cmd})

        def log_message(self, fmt: str, *args_):
            return

    return Handler


def parse_args():
    p = argparse.ArgumentParser(description="HTTP endpoint for triggering Tello go_to_xy missions.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--token", default="", help="Optional shared token. If set, require X-Token or Bearer token.")
    p.add_argument("--min-conf", type=float, default=0.70, help="Reject /go request if payload conf is below this.")
    p.add_argument("--python-bin", default="python3")
    p.add_argument("--go-script", default=str(SCRIPTS_DIR / "tello_go_to_xy.py"))
    p.add_argument("--map-mode", choices=["hardcode"], default="hardcode")
    p.add_argument("--target-height", type=int, default=120)
    p.add_argument("--speed", type=int, default=50)
    p.add_argument("--y-positive", choices=["right", "left"], default="right")
    p.add_argument("--max-x", type=float, default=450.0)
    p.add_argument("--max-y", type=float, default=400.0)
    p.add_argument("--no-return-home", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    state = AppState()
    handler = make_handler(args, state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[INFO] Drone HTTP endpoint listening on http://{args.host}:{args.port}")
    print("[INFO] GET /health, GET /status, POST /go")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
