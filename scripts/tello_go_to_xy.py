#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path

from tello_up150_fwd_back import Tello, is_ok_or_error, stabilize_hover


def build_logger(log_file: str):
    log_path = Path(log_file).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return _log


def clamp_cmd_cm(v: int) -> int:
    return max(20, min(500, v))


def default_map(direction: str, actual_cm: float) -> int:
    k = {
        "forward": 255.0 / 300.0,
        "back": 283.0 / 300.0,
        "right": 188.0 / 200.0,
        "left": 182.0 / 200.0,
    }[direction]
    return clamp_cmd_cm(int(round(actual_cm * k)))


def load_calibration_pairs(csv_path: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {"forward": [], "back": [], "right": [], "left": []}
    p = Path(csv_path).expanduser()
    with p.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            d = (row.get("direction") or "").strip().lower()
            if d not in out:
                continue
            try:
                target = float(row["target_cm"])
                command = float(row["command_cm"])
            except Exception:
                continue
            out[d].append((target, command))
    for d in out:
        out[d].sort(key=lambda t: t[0])
    return out


def interp_command(pairs: list[tuple[float, float]], actual_cm: float) -> float:
    if not pairs:
        raise ValueError("empty calibration pairs")
    if len(pairs) == 1:
        x0, y0 = pairs[0]
        if x0 <= 1e-6:
            return y0
        return (actual_cm / x0) * y0

    if actual_cm <= pairs[0][0]:
        x0, y0 = pairs[0]
        x1, y1 = pairs[1]
    elif actual_cm >= pairs[-1][0]:
        x0, y0 = pairs[-2]
        x1, y1 = pairs[-1]
    else:
        for i in range(len(pairs) - 1):
            x0, y0 = pairs[i]
            x1, y1 = pairs[i + 1]
            if x0 <= actual_cm <= x1:
                break
    if abs(x1 - x0) < 1e-6:
        return y0
    t = (actual_cm - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def to_cmd_cm(direction: str, actual_cm: float, pairs_by_dir: dict[str, list[tuple[float, float]]] | None) -> int:
    if pairs_by_dir is None:
        return default_map(direction, actual_cm)
    pairs = pairs_by_dir.get(direction, [])
    if not pairs:
        return default_map(direction, actual_cm)
    return clamp_cmd_cm(int(round(interp_command(pairs, actual_cm))))


def chunk_cmd(direction: str, cmd_cm: int) -> list[str]:
    out = []
    remain = cmd_cm
    while remain > 0:
        step = min(500, remain)
        if step < 20:
            break
        out.append(f"{direction} {step}")
        remain -= step
    return out


def parse_waypoint(s: str) -> tuple[float, float]:
    raw = (s or "").strip()
    if "," not in raw:
        raise ValueError(f"invalid waypoint '{s}', expected x,y")
    a, b = raw.split(",", 1)
    return float(a.strip()), float(b.strip())


def clip_xy(x: float, y: float, max_x: float, max_y: float) -> tuple[float, float]:
    return max(0.0, min(max_x, x)), max(0.0, min(max_y, y))


def order_waypoints_nearest(points: list[tuple[float, float]], start: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    remain = list(points)
    out: list[tuple[float, float]] = []
    cur_x, cur_y = start
    while remain:
        best_i = 0
        best_d = float("inf")
        for i, (x, y) in enumerate(remain):
            d = math.hypot(x - cur_x, y - cur_y)
            if d < best_d:
                best_d = d
                best_i = i
        nx, ny = remain.pop(best_i)
        out.append((nx, ny))
        cur_x, cur_y = nx, ny
    return out


def axis_plan_x(delta_x_cm: float, pairs_by_dir: dict[str, list[tuple[float, float]]] | None) -> list[str]:
    if abs(delta_x_cm) < 1e-6:
        return []
    direction = "forward" if delta_x_cm >= 0 else "back"
    cmd_cm = to_cmd_cm(direction, abs(delta_x_cm), pairs_by_dir)
    return chunk_cmd(direction, cmd_cm)


def axis_plan_y(
    delta_y_cm: float,
    y_positive: str,
    pairs_by_dir: dict[str, list[tuple[float, float]]] | None,
) -> list[str]:
    if abs(delta_y_cm) < 1e-6:
        return []
    if y_positive == "right":
        direction = "right" if delta_y_cm >= 0 else "left"
    else:
        direction = "left" if delta_y_cm >= 0 else "right"
    cmd_cm = to_cmd_cm(direction, abs(delta_y_cm), pairs_by_dir)
    return chunk_cmd(direction, cmd_cm)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-x", type=float, default=360.0, help="Target x in cm from home.")
    parser.add_argument("--target-y", type=float, default=200.0, help="Target y in cm from home.")
    parser.add_argument("--max-x", type=float, default=450.0, help="Room x max in cm.")
    parser.add_argument("--max-y", type=float, default=400.0, help="Room y max in cm.")
    parser.add_argument("--target-height", type=int, default=120)
    parser.add_argument("--speed", type=int, default=50)
    parser.add_argument("--settle", type=float, default=1.2)
    parser.add_argument(
        "--y-positive",
        choices=["right", "left"],
        default="right",
        help="Coordinate convention for +y.",
    )
    parser.add_argument(
        "--no-return-home",
        action="store_true",
        help="Disable return-to-home leg; go to target then land there.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan only, no flight.")
    parser.add_argument("--log-file", default="tello_go_to_xy.log")
    parser.add_argument(
        "--map-mode",
        choices=["hardcode"],
        default="hardcode",
        help="Use hardcoded mapping.",
    )
    parser.add_argument(
        "--waypoint",
        action="append",
        default=[],
        help="Waypoint as x,y in room cm (repeatable). If set, --target-x/--target-y are ignored.",
    )
    parser.add_argument(
        "--visit-order",
        choices=["given", "nearest"],
        default="given",
        help="Waypoint visit order when using --waypoint.",
    )
    args = parser.parse_args()

    log = build_logger(args.log_file)
    waypoints: list[tuple[float, float]] = []
    if args.waypoint:
        for i, raw in enumerate(args.waypoint, 1):
            wx, wy = parse_waypoint(raw)
            cx, cy = clip_xy(wx, wy, args.max_x, args.max_y)
            if (cx, cy) != (wx, wy):
                log(f"waypoint[{i}] clipped to ({cx:.1f},{cy:.1f}) within room ({args.max_x:.1f},{args.max_y:.1f})")
            waypoints.append((cx, cy))
        if args.visit_order == "nearest" and len(waypoints) > 1:
            original = list(waypoints)
            waypoints = order_waypoints_nearest(waypoints, start=(0.0, 0.0))
            log(f"visit_order=nearest from home, ordered={waypoints}")
            if waypoints == original:
                log("visit_order: input order already nearest")
    else:
        tx, ty = clip_xy(args.target_x, args.target_y, args.max_x, args.max_y)
        if tx != args.target_x or ty != args.target_y:
            log(f"target clipped to ({tx:.1f},{ty:.1f}) within room ({args.max_x:.1f},{args.max_y:.1f})")
        waypoints = [(tx, ty)]

    pairs_by_dir = None
    log("mapping: hardcode")

    return_home = not args.no_return_home
    leg_plans: list[list[str]] = []
    cur_x, cur_y = 0.0, 0.0
    for i, (wx, wy) in enumerate(waypoints, 1):
        dx = wx - cur_x
        dy = wy - cur_y
        x_plan = axis_plan_x(dx, pairs_by_dir)
        y_plan = axis_plan_y(dy, args.y_positive, pairs_by_dir)
        leg_cmds = x_plan + y_plan
        leg_plans.append(leg_cmds)
        log(f"plan: leg[{i}] from=({cur_x:.1f},{cur_y:.1f}) to=({wx:.1f},{wy:.1f})")
        log(f"plan: leg[{i}] dx={dx:.1f} -> {x_plan}")
        log(f"plan: leg[{i}] dy={dy:.1f} -> {y_plan}")
        cur_x, cur_y = wx, wy

    return_plan: list[str] = []
    if return_home:
        # Return by y then x to match the previous single-target behavior.
        ret_dy = -cur_y
        ret_dx = -cur_x
        return_plan = axis_plan_y(ret_dy, args.y_positive, pairs_by_dir) + axis_plan_x(ret_dx, pairs_by_dir)
        log(f"plan: return from=({cur_x:.1f},{cur_y:.1f}) to=(0.0,0.0)")
        log(f"plan: return cmds -> {return_plan}")

    if args.dry_run:
        log("dry-run: done")
        return 0

    tello = Tello(local_port=9000, logger=log, enable_state=False)
    in_air = False
    try:
        if not tello.send("command", timeout=4.0, retries=3, accept=is_ok_or_error).lower().startswith(("ok", "v")):
            log("failed to enter SDK mode")
            return 1

        speed = max(10, min(100, args.speed))
        tello.send(f"speed {speed}", timeout=4.0, retries=2, accept=is_ok_or_error)
        log(f"speed={speed}")

        if not tello.send_motion("takeoff", timeout=20.0).lower().startswith("ok"):
            log("takeoff failed")
            return 2
        in_air = True
        stabilize_hover(tello, args.settle)

        h = tello.height_cm()
        if h is None:
            h = 60
        target_h = max(20, min(500, args.target_height))
        delta = target_h - h
        if delta >= 20:
            tello.send_motion(f"up {clamp_cmd_cm(delta)}")
            stabilize_hover(tello, args.settle)

        for i, leg_cmds in enumerate(leg_plans, 1):
            for cmd in leg_cmds:
                log(f"move[{i}]: {cmd}")
                tello.send_motion(cmd, timeout=20.0)
                stabilize_hover(tello, args.settle)

        if return_home:
            for cmd in return_plan:
                log(f"return: {cmd}")
                tello.send_motion(cmd, timeout=20.0)
                stabilize_hover(tello, args.settle)

        stabilize_hover(tello, max(1.2, args.settle))
        tello.land_retry()
        in_air = False
        log("mission done")
        return 0
    finally:
        if in_air:
            try:
                tello.land_retry()
            except Exception:
                pass
        tello.close()


if __name__ == "__main__":
    raise SystemExit(main())
