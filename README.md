# bird-drone-pipeline

Cloned project for publishing and cleanup. The original files remain unchanged outside this repo.

This setup is built around an `iPhone 12 Pro` camera feed and a `DJI Tello` drone.
The public version keeps only example calibration/correction files under `configs/`.

## Structure

- `scripts/`: detector, trigger, and drone control scripts
- `configs/`: example calibration and correction files
- `models/`: YOLO model weights
- `runtime/`: generated outputs, recordings, and latest XY files

## Main Modes

### z = h mode

Uses height-aware mapping with correction matrices and writes output to `runtime/latest_xy.json`.

```bash
python3 scripts/oneclick_camera_to_drone_http.py
```

### z = 0 mode

Ground mode. Disables correction matrices and writes output to `runtime/latest_xy_ground_z0.json`.

```bash
python3 scripts/oneclick_ground_z0.py
```

### Drone HTTP endpoint

```bash
python3 scripts/tello_http_endpoint.py
```

## Inference

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare before running:

- Put your YOLO weight file at `models/best.pt` or pass a different `--model` path
- Replace the example files in `configs/` with your own calibration/correction data
- Make sure your RTSP source is available for the camera stream you want to use

Run detector in `z = h` mode:

```bash
python3 scripts/oneclick_camera_to_drone_http.py
```

Run detector in `z = 0` mode:

```bash
python3 scripts/oneclick_ground_z0.py
```

Useful outputs:

- `runtime/latest_xy.json`
- `runtime/latest_xy_ground_z0.json`
- `runtime/recordings/`

## Setup Assumptions

- Camera: `iPhone 12 Pro`
- Drone: `DJI Tello`
- Public repo contains example config files only
- If camera model, lens, resolution, camera position, or room layout changes, recalibration is required

## Config Replacement

- Replace `configs/calib_camera1.example.json` with your own camera 1 homography/calibration
- Replace `configs/calib_camera2.example.json` with your own camera 2 homography/calibration if you use a second stream
- Replace `configs/world_correction.example.json`, `configs/final_correction.example.json`, and `configs/residual_correction.example.json` with your own correction data
- Script defaults point to these example files so you should update arguments or replace the example files before real use

## Notes Before Publishing

- `runtime/` outputs are ignored by git and should stay untracked.
- Site-specific calibration and correction data has been removed from this public-ready copy.
