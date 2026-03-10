#!/usr/bin/env python3
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="YOLO + room coordinate mapping (height-aware, homography-based)")
    p.add_argument("--model", required=True)
    p.add_argument("--source1", default="rtsp://127.0.0.1:8554/live/iphone1")
    p.add_argument("--source2", default="rtsp://127.0.0.1:8554/live/iphone2")
    p.add_argument("--calib1", required=True, help="Calibration JSON for source1")
    p.add_argument("--calib2", required=True, help="Calibration JSON for source2")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--class-id", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--print-hz", type=float, default=3.0)
    p.add_argument("--swap-xy", action="store_true", help="Swap mapped x/y after homography")
    p.add_argument("--scale-x", type=float, default=1.0, help="Linear correction: x = scale_x*x + bias_x")
    p.add_argument("--bias-x", type=float, default=0.0, help="Linear correction bias for x (cm)")
    p.add_argument("--scale-y", type=float, default=1.0, help="Linear correction: y = scale_y*y + bias_y")
    p.add_argument("--bias-y", type=float, default=0.0, help="Linear correction bias for y (cm)")
    p.add_argument("--height-aware", action="store_true", help="Compensate XY for fixed object height z=h")
    p.add_argument("--camera-x-cm", type=float, default=0.0, help="Camera ground-projection X in room cm")
    p.add_argument("--camera-y-cm", type=float, default=0.0, help="Camera ground-projection Y in room cm")
    p.add_argument("--camera-z-cm", type=float, default=165.0, help="Camera height from floor in cm")
    p.add_argument("--object-z-cm", type=float, default=110.0, help="Target fixed height from floor in cm")
    p.add_argument(
        "--sample-point",
        choices=["foot", "center"],
        default="center",
        help="BBox point used for mapping (center recommended for flying target)",
    )
    p.add_argument("--top1", action="store_true", help="Keep only highest-confidence detection per frame")
    p.add_argument("--min-box-area", type=float, default=0.0, help="Drop detections with bbox area below this pixel threshold")
    p.add_argument(
        "--post-homography-json",
        default="",
        help="Optional world-correction JSON with key 'homography': 3x3 matrix (maps current xy -> corrected xy)",
    )
    p.add_argument(
        "--post-affine-json",
        default="",
        help="Optional world-correction JSON with key 'affine': 2x3 matrix (maps current xy -> corrected xy)",
    )
    p.add_argument(
        "--final-affine-json",
        default="",
        help="Optional final correction JSON with key 'affine': 2x3 matrix (applied at end of mapping chain)",
    )
    p.add_argument(
        "--residual-affine-json",
        default="",
        help="Optional residual correction JSON with key 'affine': 2x3 matrix (applied after final-affine)",
    )
    p.add_argument("--ema-alpha", type=float, default=0.0, help="EMA smoothing for output xy (0 disables, typical 0.15-0.35)")
    p.add_argument(
        "--latest-xy-file",
        default="",
        help="Optional JSON path to publish latest mapped xy from cam1 (for one-button drone command).",
    )
    p.add_argument(
        "--save-overlay-video",
        action="store_true",
        help="Save cam1 view with YOLO overlays to an MP4 file.",
    )
    p.add_argument(
        "--overlay-video-path",
        default="",
        help="Output path for overlay video; default creates recordings/yolo_overlay_cam1_*.mp4 under cwd.",
    )
    p.add_argument(
        "--overlay-video-fps",
        type=float,
        default=20.0,
        help="FPS for overlay video recording.",
    )
    return p.parse_args()


def load_calib(path: str):
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    H = np.array(data["homography"], dtype=np.float32)
    room_w = float(data["room_width_cm"])
    room_h = float(data["room_height_cm"])
    return H, room_w, room_h


def image_to_world(H: np.ndarray, u: float, v: float):
    p = np.array([[[u, v]]], dtype=np.float32)
    q = cv2.perspectiveTransform(p, H)[0, 0]
    return float(q[0]), float(q[1])


def apply_world_homography(Hw: np.ndarray, x: float, y: float):
    p = np.array([[[x, y]]], dtype=np.float32)
    q = cv2.perspectiveTransform(p, Hw)[0, 0]
    return float(q[0]), float(q[1])


def load_optional_world_h(path: str):
    if not path or not str(path).strip():
        return None
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    H = np.array(data["homography"], dtype=np.float32)
    if H.shape != (3, 3):
        raise SystemExit("post-homography-json must contain 3x3 matrix in key 'homography'")
    return H


def load_optional_world_affine(path: str):
    if not path or not str(path).strip():
        return None
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    A = np.array(data["affine"], dtype=np.float32)
    if A.shape != (2, 3):
        raise SystemExit("post-affine-json must contain 2x3 matrix in key 'affine'")
    return A


def apply_world_affine(A: np.ndarray, x: float, y: float):
    v = np.array([x, y, 1.0], dtype=np.float32)
    q = A @ v
    return float(q[0]), float(q[1])


def smooth_xy(dets, prev_xy, alpha):
    if alpha <= 0.0:
        return dets, prev_xy
    a = max(0.0, min(1.0, float(alpha)))
    one_minus = 1.0 - a
    for i, d in enumerate(dets):
        x, y = d["xy_cm"]
        if i in prev_xy:
            px, py = prev_xy[i]
            sx = one_minus * px + a * x
            sy = one_minus * py + a * y
            d["xy_cm"] = (sx, sy)
            prev_xy[i] = (sx, sy)
        else:
            prev_xy[i] = (x, y)
    stale = [k for k in prev_xy.keys() if k >= len(dets)]
    for k in stale:
        prev_xy.pop(k, None)
    return dets, prev_xy


def publish_latest_xy(path: str, dets, source: str):
    if not path or not str(path).strip() or not dets:
        return
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    x, y = dets[0]["xy_cm"]
    payload = {
        "x_cm": float(x),
        "y_cm": float(y),
        "conf": float(dets[0]["conf"]),
        "targets_cm": [
            {
                "x_cm": float(d["xy_cm"][0]),
                "y_cm": float(d["xy_cm"][1]),
                "conf": float(d["conf"]),
            }
            for d in dets
        ],
        "updated_at_unix": time.time(),
        "source": source,
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(p)


def run_inference(model: YOLO, frame, conf, imgsz, class_id, device):
    res = model.predict(
        source=frame,
        conf=conf,
        imgsz=imgsz,
        classes=[class_id],
        device=device,
        verbose=False,
    )[0]
    return res


def order_points_nearest(points, start=(0.0, 0.0)):
    remain = list(points)
    ordered = []
    cx, cy = start
    while remain:
        i_best = 0
        d_best = float("inf")
        for i, (x, y) in enumerate(remain):
            d = math.hypot(x - cx, y - cy)
            if d < d_best:
                d_best = d
                i_best = i
        nx, ny = remain.pop(i_best)
        ordered.append((nx, ny))
        cx, cy = nx, ny
    return ordered


def estimate_trip_cm(points, start=(0.0, 0.0), return_home=True):
    if not points:
        return 0.0
    ordered = order_points_nearest(points, start=start)
    cx, cy = start
    total = 0.0
    for x, y in ordered:
        total += math.hypot(x - cx, y - cy)
        cx, cy = x, y
    if return_home:
        total += math.hypot(cx - start[0], cy - start[1])
    return total


def draw_frame(frame, dets, cam_name, extra_lines=None):
    out = frame.copy()
    cv2.putText(out, cam_name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    if extra_lines:
        y0 = 56
        for line in extra_lines:
            cv2.putText(out, str(line), (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 200, 0), 2, cv2.LINE_AA)
            y0 += 24
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        xw, yw = d["xy_cm"]
        conf = d["conf"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(out, (d["sample_u"], d["sample_v"]), 4, (0, 0, 255), -1)
        txt = f"({xw:.0f},{yw:.0f})cm c={conf:.2f}"
        cv2.putText(out, txt, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def compensate_height_fixed_plane(x_floor, y_floor, cam_x, cam_y, cam_z, obj_z):
    if cam_z <= 1e-6:
        return x_floor, y_floor
    ratio = (cam_z - obj_z) / cam_z
    ratio = max(0.0, min(1.0, ratio))
    xh = cam_x + ratio * (x_floor - cam_x)
    yh = cam_y + ratio * (y_floor - cam_y)
    return xh, yh


def frame_detections(
    result,
    H,
    room_w,
    room_h,
    swap_xy=False,
    scale_x=1.0,
    bias_x=0.0,
    scale_y=1.0,
    bias_y=0.0,
    height_aware=False,
    camera_x_cm=0.0,
    camera_y_cm=0.0,
    camera_z_cm=165.0,
    object_z_cm=110.0,
    sample_point="center",
    top1=False,
    min_box_area=0.0,
    world_H=None,
    world_A=None,
    final_A=None,
    residual_A=None,
):
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out

    xyxy = result.boxes.xyxy.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    for box, conf in zip(xyxy, confs):
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area < min_box_area:
            continue
        if sample_point == "foot":
            sample_u = int((x1 + x2) / 2)
            sample_v = int(y2)
        else:
            sample_u = int((x1 + x2) / 2)
            sample_v = int((y1 + y2) / 2)
        xw, yw = image_to_world(H, float(sample_u), float(sample_v))
        if swap_xy:
            xw, yw = yw, xw
        if height_aware:
            xw, yw = compensate_height_fixed_plane(
                xw,
                yw,
                cam_x=camera_x_cm,
                cam_y=camera_y_cm,
                cam_z=camera_z_cm,
                obj_z=object_z_cm,
            )
        if world_H is not None:
            xw, yw = apply_world_homography(world_H, xw, yw)
        if world_A is not None:
            xw, yw = apply_world_affine(world_A, xw, yw)
        xw = scale_x * xw + bias_x
        yw = scale_y * yw + bias_y
        if final_A is not None:
            xw, yw = apply_world_affine(final_A, xw, yw)
        if residual_A is not None:
            xw, yw = apply_world_affine(residual_A, xw, yw)
        xw = max(0.0, min(room_w, xw))
        yw = max(0.0, min(room_h, yw))
        out.append(
            {
                "box": (x1, y1, x2, y2),
                "conf": float(conf),
                "area": float(area),
                "sample_u": sample_u,
                "sample_v": sample_v,
                "xy_cm": (xw, yw),
            }
        )
    if top1 and out:
        out = [max(out, key=lambda d: d["conf"])]
    return out


def main():
    args = parse_args()
    model = YOLO(args.model)
    H1, room_w1, room_h1 = load_calib(args.calib1)
    world_H = load_optional_world_h(args.post_homography_json)
    world_A = load_optional_world_affine(args.post_affine_json)
    final_A = load_optional_world_affine(args.final_affine_json)
    residual_A = load_optional_world_affine(args.residual_affine_json)
    use_second_cam = bool(str(args.source2).strip())
    if use_second_cam:
        H2, room_w2, room_h2 = load_calib(args.calib2)
        room_w = min(room_w1, room_w2)
        room_h = min(room_h1, room_h2)
    else:
        H2, room_w2, room_h2 = None, room_w1, room_h1
        room_w = room_w1
        room_h = room_h1

    cap1 = cv2.VideoCapture(args.source1)
    cap1.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap1.isOpened():
        raise SystemExit(f"Cannot open source1: {args.source1}")
    cap2 = None
    if use_second_cam:
        cap2 = cv2.VideoCapture(args.source2)
        cap2.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap2.isOpened():
            raise SystemExit(f"Cannot open source2: {args.source2}")

    cv2.namedWindow("roommap_cam1", cv2.WINDOW_NORMAL)
    if use_second_cam:
        cv2.namedWindow("roommap_cam2", cv2.WINDOW_NORMAL)

    last_print = 0.0
    print_dt = 1.0 / max(0.5, args.print_hz)
    prev_xy_cam1 = {}
    prev_xy_cam2 = {}
    overlay_writer = None
    overlay_path = None
    try:
        while True:
            ok1, f1 = cap1.read()
            ok2, f2 = True, None
            if use_second_cam:
                ok2, f2 = cap2.read()
            if not ok1 or f1 is None or (use_second_cam and (not ok2 or f2 is None)):
                time.sleep(0.01)
                continue

            r1 = run_inference(model, f1, args.conf, args.imgsz, args.class_id, args.device)
            r2 = run_inference(model, f2, args.conf, args.imgsz, args.class_id, args.device) if use_second_cam else None

            d1 = frame_detections(
                r1,
                H1,
                room_w,
                room_h,
                swap_xy=args.swap_xy,
                scale_x=args.scale_x,
                bias_x=args.bias_x,
                scale_y=args.scale_y,
                bias_y=args.bias_y,
                height_aware=args.height_aware,
                camera_x_cm=args.camera_x_cm,
                camera_y_cm=args.camera_y_cm,
                camera_z_cm=args.camera_z_cm,
                object_z_cm=args.object_z_cm,
                sample_point=args.sample_point,
                top1=args.top1,
                min_box_area=args.min_box_area,
                world_H=world_H,
                world_A=world_A,
                final_A=final_A,
                residual_A=residual_A,
            )
            d2 = (
                frame_detections(
                    r2,
                    H2,
                    room_w,
                    room_h,
                    swap_xy=args.swap_xy,
                    scale_x=args.scale_x,
                    bias_x=args.bias_x,
                    scale_y=args.scale_y,
                    bias_y=args.bias_y,
                    height_aware=args.height_aware,
                    camera_x_cm=args.camera_x_cm,
                    camera_y_cm=args.camera_y_cm,
                    camera_z_cm=args.camera_z_cm,
                    object_z_cm=args.object_z_cm,
                    sample_point=args.sample_point,
                    top1=args.top1,
                    min_box_area=args.min_box_area,
                    world_H=world_H,
                    world_A=world_A,
                    final_A=final_A,
                    residual_A=residual_A,
                )
                if use_second_cam
                else []
            )
            d1, prev_xy_cam1 = smooth_xy(d1, prev_xy_cam1, args.ema_alpha)
            if use_second_cam:
                d2, prev_xy_cam2 = smooth_xy(d2, prev_xy_cam2, args.ema_alpha)

            pts1 = [d["xy_cm"] for d in d1]
            trip1 = estimate_trip_cm(pts1, start=(0.0, 0.0), return_home=True)
            extra1 = [f"targets={len(d1)}", f"trip~{trip1:.0f}cm (nearest+home)"]
            v1 = draw_frame(f1, d1, "cam1", extra_lines=extra1)
            cv2.imshow("roommap_cam1", v1)
            if args.save_overlay_video:
                if overlay_writer is None:
                    if str(args.overlay_video_path).strip():
                        overlay_path = Path(args.overlay_video_path).expanduser()
                    else:
                        overlay_path = Path.cwd() / "recordings" / f"yolo_overlay_cam1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                    overlay_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = v1.shape[:2]
                    overlay_writer = cv2.VideoWriter(
                        str(overlay_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1.0, float(args.overlay_video_fps)),
                        (w, h),
                    )
                    if not overlay_writer.isOpened():
                        print(f"[ERR] cannot open overlay writer: {overlay_path}")
                        overlay_writer = None
                    else:
                        print(f"[INFO] overlay recording -> {overlay_path}")
                if overlay_writer is not None:
                    overlay_writer.write(v1)
            if use_second_cam:
                pts2 = [d["xy_cm"] for d in d2]
                trip2 = estimate_trip_cm(pts2, start=(0.0, 0.0), return_home=True)
                extra2 = [f"targets={len(d2)}", f"trip~{trip2:.0f}cm (nearest+home)"]
                v2 = draw_frame(f2, d2, "cam2", extra_lines=extra2)
                cv2.imshow("roommap_cam2", v2)

            now = time.monotonic()
            if now - last_print >= print_dt:
                msg1 = [(round(x["xy_cm"][0], 1), round(x["xy_cm"][1], 1), round(x["conf"], 2)) for x in d1]
                if use_second_cam:
                    msg2 = [(round(x["xy_cm"][0], 1), round(x["xy_cm"][1], 1), round(x["conf"], 2)) for x in d2]
                    print(f"cam1={msg1} cam2={msg2}")
                else:
                    print(f"cam1={msg1}")
                publish_latest_xy(args.latest_xy_file, d1, source=str(args.source1))
                last_print = now

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
    finally:
        cap1.release()
        if cap2 is not None:
            cap2.release()
        if overlay_writer is not None:
            overlay_writer.release()
            if overlay_path is not None:
                print(f"[INFO] overlay saved: {overlay_path}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
