#!/usr/bin/env python3
"""Live waste classification from the Mac's built-in camera or a USB webcam.

Usage:
    python waste_cam.py            # default camera (0 = built-in FaceTime camera)
    python waste_cam.py 1          # another camera (USB webcam, iPhone, ...)

Hold the item inside the white square. Keys in the video window:
    s  save a snapshot to captures/ (and a row in captures/camera_results.csv)
    q  or Esc to quit
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit("Error: opencv is missing. Activate the venv and run: pip install opencv-python")
from PIL import Image

from waste import load_classifier, to_group

WINDOW = "Waste classifier (s = snapshot, q = quit)"
INTERVAL = 0.4      # seconds between classifications
BOX_FRAC = 0.6      # size of the center square, as a fraction of the shorter side
MIN_CONF = 0.5      # below this, show "UNSURE"
SNAP_DIR = Path("captures")
SNAP_CSV = SNAP_DIR / "camera_results.csv"

# BGR colors for OpenCV
COLORS = {
    "paper": (80, 175, 255),
    "plastic": (255, 160, 40),
    "metal": (200, 200, 200),
    "organic": (60, 200, 60),
    "other": (90, 90, 230),
}

USAGE = f"""Usage: python {Path(sys.argv[0]).name} [camera_index]

  camera_index  0 = built-in camera (default), 1, 2, ... = other cameras
Keys: s = save snapshot, q / Esc = quit"""


def center_box(width: int, height: int, frac: float = BOX_FRAC):
    side = int(min(width, height) * frac)
    return (width - side) // 2, (height - side) // 2, side


def crop_to_pil(frame, box) -> Image.Image:
    x, y, side = box
    return Image.fromarray(cv2.cvtColor(frame[y:y + side, x:x + side], cv2.COLOR_BGR2RGB))


def draw_overlay(frame, box, preds):
    """Draw the center square and the prediction text onto `frame` (in place)."""
    x, y, side = box
    if not preds:
        cv2.rectangle(frame, (x, y), (x + side, y + side), (255, 255, 255), 2)
        cv2.putText(frame, "Loading...", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        return

    top = preds[0]
    group = to_group(top["label"])
    sure = top["score"] >= MIN_CONF
    color = COLORS[group] if sure else (255, 255, 255)
    title = f"{group.upper()} {top['score']:.0%}" if sure else f"UNSURE ({group.upper()}? {top['score']:.0%})"

    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (frame.shape[1], 150), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)  # semi-transparent text bar
    cv2.rectangle(frame, (x, y), (x + side, y + side), color, 3)
    cv2.putText(frame, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    for i, p in enumerate(preds[:3]):
        line = f"{p['label']:<10} -> {to_group(p['label']):<8} {p['score']:.3f}"
        cv2.putText(frame, line, (20, 85 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1)


def open_camera(index: int, wait_seconds: float = 30):
    """Open the camera. On macOS the first attempt fails while the permission
    prompt is on screen, so keep retrying for a while."""
    deadline = time.monotonic() + wait_seconds
    told = False
    while True:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
        if time.monotonic() > deadline:
            break
        if not told:
            print("Waiting for the camera... if macOS asks for camera access, click Allow.", flush=True)
            told = True
        time.sleep(1.5)
    sys.exit(
            f"Error: could not open camera {index}.\n"
            "  - Check that it is connected (try index 0, 1, 2).\n"
            "  - macOS: System Settings > Privacy & Security > Camera, allow Terminal."
        )


def save_snapshot(frame, preds) -> str:
    SNAP_DIR.mkdir(exist_ok=True)
    name = datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg")
    cv2.imwrite(str(SNAP_DIR / name), frame)
    new_file = not SNAP_CSV.exists()
    with SNAP_CSV.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["filename", "group", "label", "score"])
        if preds:
            top = preds[0]
            w.writerow([name, to_group(top["label"]), top["label"], f"{top['score']:.4f}"])
        else:
            w.writerow([name, "", "", ""])
    return name


def main() -> int:
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and not sys.argv[1].isdigit()):
        print(USAGE)
        return 0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 1
    index = int(sys.argv[1]) if len(sys.argv) == 2 else 0

    clf = load_classifier()
    cap = open_camera(index)
    print(f"Camera {index} open. Hold an item in the square. Press s to save, q to quit.\n", flush=True)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    preds, last_run, last_group, failures = None, 0.0, None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 30:
                    print("Error: camera stopped sending frames "
                          "(on macOS, check camera permission for Terminal).")
                    return 1
                time.sleep(0.05)
                continue
            failures = 0

            frame = cv2.flip(frame, 1)  # mirror view, feels natural for a front camera
            box = center_box(frame.shape[1], frame.shape[0])

            if time.monotonic() - last_run >= INTERVAL:
                try:
                    preds = clf(crop_to_pil(frame, box), top_k=3)
                except Exception as e:
                    print(f"[warn] classification failed: {e}")
                last_run = time.monotonic()
                if preds:
                    group = to_group(preds[0]["label"])
                    if group != last_group:
                        tops = " | ".join(f"{p['label']} {p['score']:.3f}" for p in preds)
                        print(f"[{datetime.now():%H:%M:%S}] {group.upper():<8} {preds[0]['score']:.1%}   ({tops})",
                              flush=True)
                        last_group = group

            clean = frame.copy()
            draw_overlay(frame, box, preds)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                print(f"Saved {SNAP_DIR / save_snapshot(clean, preds)}", flush=True)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Camera closed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
