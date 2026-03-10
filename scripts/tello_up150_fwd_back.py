#!/usr/bin/env python3
import argparse
from datetime import datetime
from pathlib import Path
import socket
import threading
import time
from typing import Callable, Optional

TELLO_IP = "192.168.10.1"
TELLO_PORT = 8889
TELLO_ADDR = (TELLO_IP, TELLO_PORT)

TIME_BETWEEN_COMMANDS = 0.35


def is_ok_or_error(resp: str) -> bool:
    s = resp.strip().lower()
    return s.startswith("ok") or s.startswith("error")


def parse_height_cm(resp: str) -> Optional[int]:
    s = resp.strip().lower()
    if s.endswith("cm") and s[:-2].isdigit():
        return int(s[:-2])
    if s.endswith("dm") and s[:-2].isdigit():
        return int(s[:-2]) * 10
    if s.endswith("m") and s[:-1].isdigit():
        return int(s[:-1]) * 100
    if s.isdigit():
        return int(s)
    return None


def parse_state_packet(payload: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in payload.strip().split(";"):
        if not part or ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        try:
            if "." in value:
                out[key] = float(value)
            else:
                out[key] = float(int(value))
        except ValueError:
            continue
    return out


def build_logger(log_file: str) -> Callable[[str], None]:
    log_path = Path(log_file).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return _log


class Tello:
    def __init__(
        self,
        local_port: int = 9000,
        logger: Optional[Callable[[str], None]] = None,
        state_port: int = 8890,
        enable_state: bool = True,
    ) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", local_port))
        self.last_cmd_ts = 0.0
        self.in_air = False
        self.log = logger or print

        self.state_sock: Optional[socket.socket] = None
        self.state_lock = threading.Lock()
        self.latest_state: dict[str, float] = {}
        self.latest_state_ts = 0.0
        self.state_running = False
        self.state_thread: Optional[threading.Thread] = None
        if enable_state:
            try:
                self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.state_sock.bind(("", state_port))
                self.state_sock.settimeout(0.5)
                self.state_running = True
                self.state_thread = threading.Thread(target=self._state_loop, daemon=True)
                self.state_thread.start()
                self.log(f"state listener on UDP :{state_port}")
            except OSError as e:
                self.log(f"state listener unavailable: {e}")
                self.state_sock = None

    def close(self) -> None:
        self.state_running = False
        if self.state_sock is not None:
            try:
                self.state_sock.close()
            except OSError:
                pass
            self.state_sock = None
        if self.state_thread is not None:
            self.state_thread.join(timeout=0.8)
        self.sock.close()

    @property
    def state_ready(self) -> bool:
        return self.state_sock is not None

    def _state_loop(self) -> None:
        while self.state_running and self.state_sock is not None:
            try:
                data, _ = self.state_sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            payload = data.decode("utf-8", errors="ignore")
            parsed = parse_state_packet(payload)
            if parsed:
                with self.state_lock:
                    self.latest_state = parsed
                    self.latest_state_ts = time.monotonic()

    def get_state_snapshot(self) -> tuple[dict[str, float], float]:
        with self.state_lock:
            return dict(self.latest_state), self.latest_state_ts

    def get_vgxy(self, max_age: float = 1.2) -> tuple[Optional[float], Optional[float]]:
        state, ts = self.get_state_snapshot()
        if not state:
            return None, None
        age = time.monotonic() - ts
        if age > max_age:
            return None, None
        return state.get("vgx"), state.get("vgy")

    def _drain(self) -> None:
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recvfrom(1024)
        except BlockingIOError:
            pass
        finally:
            self.sock.setblocking(True)

    def _wait_gap(self) -> None:
        diff = time.monotonic() - self.last_cmd_ts
        if diff < TIME_BETWEEN_COMMANDS:
            time.sleep(TIME_BETWEEN_COMMANDS - diff)

    def send(
        self,
        cmd: str,
        timeout: float = 7.0,
        retries: int = 3,
        accept: Optional[Callable[[str], bool]] = None,
    ) -> str:
        accept_fn = accept or is_ok_or_error
        last_resp = "timeout"

        for i in range(1, retries + 1):
            self._wait_gap()
            self._drain()
            self.sock.sendto(cmd.encode("utf-8"), TELLO_ADDR)
            self.last_cmd_ts = time.monotonic()

            deadline = time.monotonic() + timeout
            self.sock.settimeout(0.6)
            while time.monotonic() < deadline:
                try:
                    data, addr = self.sock.recvfrom(1024)
                except socket.timeout:
                    continue

                if addr != TELLO_ADDR:
                    continue

                resp = data.decode("utf-8", errors="ignore").strip()
                self.log(f"> {cmd} -> {resp}")
                last_resp = resp
                if accept_fn(resp):
                    return resp

            self.log(f"> {cmd} -> timeout ({i}/{retries})")
            # Recover command mode before next retry on non-command requests.
            if cmd.lower() != "command":
                self.log("timeout: reconnect with `command`")
                self.reconnect(timeout=3.0, retries=1)
            time.sleep(0.2)

        return last_resp

    def reconnect(self, timeout: float = 3.0, retries: int = 2) -> bool:
        resp = self.send(
            "command",
            timeout=timeout,
            retries=retries,
            accept=lambda x: x.lower().startswith("ok") or x.lower().startswith("v"),
        )
        s = resp.lower()
        ok = s.startswith("ok") or s.startswith("v")
        self.log("reconnect ok" if ok else f"reconnect failed: {resp}")
        return ok

    def send_motion(self, cmd: str, timeout: float = 7.0) -> str:
        resp = self.send(cmd, timeout=timeout, retries=2, accept=is_ok_or_error)
        if "not joystick" in resp.lower():
            self.reconnect(timeout=4.0, retries=2)
            time.sleep(0.2)
            resp = self.send(cmd, timeout=timeout, retries=1, accept=is_ok_or_error)
        return resp

    def battery(self) -> Optional[int]:
        resp = self.send(
            "battery?",
            timeout=3.0,
            retries=2,
            accept=lambda x: x.isdigit() or is_ok_or_error(x),
        )
        if resp.isdigit():
            value = int(resp)
            self.log(f"[BATTERY] {value}%")
            return value
        return None

    def height_cm(self) -> Optional[int]:
        resp = self.send(
            "height?",
            timeout=3.5,
            retries=2,
            accept=lambda x: parse_height_cm(x) is not None or is_ok_or_error(x),
        )
        return parse_height_cm(resp)

    def land_retry(self, attempts: int = 3) -> bool:
        for i in range(1, attempts + 1):
            resp = self.send("land", timeout=4.0, retries=1, accept=is_ok_or_error)
            s = resp.lower()
            if s.startswith("ok") or "motor stop" in s:
                return True
            self.log(f"land retry {i}/{attempts}")
            time.sleep(0.8)
        return False


def stabilize_hover(tello: Tello, seconds: float, reconnect_interval: float = 0.0) -> None:
    end_t = time.monotonic() + max(0.0, seconds)
    next_reconnect = (
        time.monotonic() + reconnect_interval if reconnect_interval and reconnect_interval > 0 else float("inf")
    )
    while True:
        now = time.monotonic()
        if now >= end_t:
            break
        if now >= next_reconnect:
            tello.log("idle heartbeat reconnect")
            tello.reconnect(timeout=3.0, retries=1)
            next_reconnect = now + reconnect_interval
        remaining = end_t - now
        time.sleep(min(0.1, max(0.01, remaining)))


def wait_start_gate(
    tello: Tello,
    stable_speed_cmps: float,
    stable_sec: float,
    timeout_sec: float,
    sample_hz: float = 20.0,
) -> bool:
    if not tello.state_ready:
        tello.log("start-gate: state unavailable -> skip")
        return False

    speed_th = max(0.5, float(stable_speed_cmps))
    need_stable = max(0.1, float(stable_sec))
    timeout = max(0.2, float(timeout_sec))
    dt = 1.0 / max(2.0, float(sample_hz))

    tello.log(
        f"start-gate: wait |vgx|,|vgy| <= {speed_th:.1f} cm/s "
        f"for {need_stable:.2f}s (timeout {timeout:.1f}s)"
    )
    start_t = time.monotonic()
    stable_t0: Optional[float] = None
    while True:
        now = time.monotonic()
        if now - start_t >= timeout:
            tello.log("start-gate: timeout -> continue mission")
            return False

        vgx, vgy = tello.get_vgxy(max_age=1.2)
        if vgx is None or vgy is None:
            stable_t0 = None
            time.sleep(dt)
            continue

        if abs(vgx) <= speed_th and abs(vgy) <= speed_th:
            if stable_t0 is None:
                stable_t0 = now
            if now - stable_t0 >= need_stable:
                tello.log(f"start-gate: pass vgx={vgx:.1f} vgy={vgy:.1f}")
                return True
        else:
            stable_t0 = None
        time.sleep(dt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hover", type=int, default=0, help="Optional hover time in seconds.")
    parser.add_argument("--settle", type=float, default=0.8, help="Stabilize time after takeoff (seconds).")
    parser.add_argument("--post-up-settle", type=float, default=0.5, help="Stabilize time after climb to 150 (seconds).")
    parser.add_argument("--pre-land-settle", type=float, default=0.6, help="Stabilize time after forward move before land.")
    parser.add_argument("--min-battery", type=int, default=15)
    parser.add_argument("--speed", type=int, default=30, help="Flight speed 10-100 (cm/s).")
    parser.add_argument("--target-height", type=int, default=150, help="Target height in cm.")
    parser.add_argument("--forward", type=int, default=300, help="Move distance in cm (20-500).")
    parser.add_argument(
        "--direction",
        choices=["forward", "back", "left", "right"],
        default="forward",
        help="Move direction for distance command.",
    )
    parser.add_argument(
        "--takeoff-comp-cm",
        type=int,
        default=0,
        help="Compensate takeoff drift by moving forward this distance before main move (0=off).",
    )
    parser.add_argument(
        "--takeoff-comp-settle",
        type=float,
        default=0.8,
        help="Stabilize time after takeoff compensation move (seconds).",
    )
    parser.add_argument("--height-tolerance", type=int, default=10, help="Allowed height error around target (cm).")
    parser.add_argument("--reconnect-interval", type=float, default=0.0, help="Idle reconnect interval in seconds (0=off).")
    parser.add_argument("--state-port", type=int, default=8890, help="UDP port for Tello state packets.")
    parser.add_argument("--disable-start-gate", action="store_true", help="Disable vgxy stability gate before main move.")
    parser.add_argument("--start-gate-vxy", type=float, default=6.0, help="Start gate threshold for |vgx|,|vgy| (cm/s).")
    parser.add_argument("--start-gate-stable", type=float, default=0.8, help="Required stable time for start gate (seconds).")
    parser.add_argument("--start-gate-timeout", type=float, default=6.0, help="Max wait time for start gate (seconds).")
    parser.add_argument("--log-file", default="tello_flight.log")
    args = parser.parse_args()

    log = build_logger(args.log_file)
    log(f"Start mission, log file: {args.log_file}")
    log(
        f"Mission: up~{args.target_height} -> comp_fwd={args.takeoff_comp_cm} -> "
        f"{args.direction}{args.forward} -> land"
    )
    tello = Tello(
        local_port=9000,
        logger=log,
        state_port=args.state_port,
        enable_state=(not args.disable_start_gate),
    )
    try:
        if not tello.send("command", timeout=4.0, retries=3, accept=is_ok_or_error).lower().startswith(("ok", "v")):
            log("เข้า SDK mode ไม่สำเร็จ")
            return 1

        battery = tello.battery()
        if battery is not None:
            if battery < args.min_battery:
                log(f"แบตต่ำเกินไป (<{args.min_battery}%) ยกเลิกการบิน")
                return 2

        # Set movement speed before takeoff (SDK range 10-100 cm/s)
        speed = max(10, min(100, args.speed))
        if speed != args.speed:
            log(f"speed {args.speed} อยู่นอกช่วง ปรับเป็น {speed}")
        speed_resp = tello.send(f"speed {speed}", timeout=4.0, retries=2, accept=is_ok_or_error)
        if speed_resp.lower().startswith("ok"):
            log(f"ตั้งความเร็วแล้ว: {speed} cm/s")
        else:
            log("ตั้งความเร็วไม่สำเร็จ จะบินด้วยค่าความเร็วเดิมของโดรน")

        tk = tello.send_motion("takeoff", timeout=20.0)
        if not tk.lower().startswith("ok"):
            log("takeoff ไม่สำเร็จ")
            return 3
        tello.in_air = True
        log(f"stabilize after takeoff {args.settle:.1f}s")
        stabilize_hover(tello, args.settle, reconnect_interval=args.reconnect_interval)

        # Climb to ~150cm in one command (no split steps).
        h = tello.height_cm()
        if h is None:
            h = 60
        target_h = max(20, min(500, args.target_height))
        delta = target_h - h
        if delta >= 20:
            up_once = min(500, delta)
            log(f"ขึ้นทีเดียว: up {up_once} (จาก {h}cm -> เป้า {target_h}cm)")
            resp = tello.send_motion(f"up {up_once}")
            if not resp.lower().startswith("ok"):
                log(f"up {up_once} ไม่สำเร็จ")
                return 4
            time.sleep(1.8)
        else:
            log(f"ความสูงปัจจุบัน {h}cm ใกล้ {target_h}cm แล้ว ข้าม up")

        # Verify height after climb and correct once if clearly above target.
        h_after = tello.height_cm()
        if h_after is not None:
            tol = max(0, args.height_tolerance)
            log(f"ความสูงหลังขึ้น: {h_after}cm (เป้า {target_h}±{tol})")
            if h_after > target_h + tol:
                over = h_after - target_h
                if over >= 20:
                    down_once = min(500, over)
                    log(f"สูงเกิน {over}cm -> แก้ด้วย down {down_once}")
                    tello.send_motion(f"down {down_once}")
                    time.sleep(1.2)
            elif h_after < target_h - tol:
                under = target_h - h_after
                if under >= 20:
                    up_fix = min(500, under)
                    log(f"ต่ำกว่าเป้า {under}cm -> แก้ด้วย up {up_fix}")
                    tello.send_motion(f"up {up_fix}")
                    time.sleep(1.2)
        log(f"stabilize after climb {args.post_up_settle:.1f}s")
        stabilize_hover(tello, args.post_up_settle, reconnect_interval=args.reconnect_interval)

        if args.takeoff_comp_cm > 0:
            comp_dist = max(20, min(500, args.takeoff_comp_cm))
            if comp_dist != args.takeoff_comp_cm:
                log(f"takeoff-comp {args.takeoff_comp_cm} อยู่นอกช่วง ปรับเป็น {comp_dist}")
            comp_cmd = f"forward {comp_dist}"
            log(f"takeoff compensation: {comp_cmd}")
            if not tello.send_motion(comp_cmd, timeout=20.0).lower().startswith("ok"):
                log(f"{comp_cmd} ไม่สำเร็จ")
            log(f"stabilize after takeoff compensation {args.takeoff_comp_settle:.1f}s")
            stabilize_hover(
                tello,
                args.takeoff_comp_settle,
                reconnect_interval=args.reconnect_interval,
            )

        # Optional hover with keepalive + reconnect heartbeat.
        stabilize_hover(tello, float(args.hover), reconnect_interval=args.reconnect_interval)

        if not args.disable_start_gate:
            wait_start_gate(
                tello=tello,
                stable_speed_cmps=args.start_gate_vxy,
                stable_sec=args.start_gate_stable,
                timeout_sec=args.start_gate_timeout,
            )

        move_dist = max(20, min(500, args.forward))
        move_cmd = f"{args.direction} {move_dist}"
        log(f"move {move_cmd} แบบครั้งเดียว")
        if not tello.send_motion(move_cmd, timeout=20.0).lower().startswith("ok"):
            log(f"{move_cmd} ไม่สำเร็จ")

        log(f"stabilize before land {args.pre_land_settle:.1f}s")
        stabilize_hover(tello, args.pre_land_settle, reconnect_interval=args.reconnect_interval)

        if tello.land_retry():
            tello.in_air = False
        log("Mission done")
        return 0
    finally:
        if tello.in_air:
            try:
                tello.land_retry()
            except Exception:
                pass
        tello.close()


if __name__ == "__main__":
    raise SystemExit(main())
