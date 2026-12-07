#!/usr/bin/env python3
"""Smart-bin mode: find the clearest object in the camera view, box it, classify it,
and send ONE signal per item to an Arduino over USB serial.

Usage:
    python waste_bin.py                          # camera 0, Arduino auto-detected
    python waste_bin.py --camera 1               # USB webcam
    python waste_bin.py --target plastic         # only signal when PLASTIC is confirmed
    python waste_bin.py --port /dev/cu.usbmodem1101
    python waste_bin.py --no-serial              # dry run: print signals only
    python waste_bin.py --test test_images       # no camera: run on images, save boxed copies

Signals sent to the Arduino (one line each, 9600 baud):
    P = paper   L = plastic   M = metal   O = organic   X = other

Keys in the video window: s = snapshot, r = reset (allow re-signal), q / Esc = quit
    1 paper, 2 plastic, 3 metal, 4 organic, 5 other = save the current frame to dataset/<group>/
    (your labeled samples; then measure accuracy with: python waste_bin.py --eval)
"""

import argparse
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit("Error: opencv is missing. Activate the venv and run: pip install opencv-python")
import numpy as np
from PIL import Image

from waste import IMAGE_EXTS, load_classifier, to_group

# ---------------- settings ----------------
DETECTOR_ID = os.environ.get("WASTE_DETECTOR", "google/owlvit-base-patch32")
OBJECT_QUERIES = [
    # plastic
    "a bottle", "a plastic bottle", "a plastic bag", "a plastic container", "a plastic cup",
    "a snack wrapper",
    # metal
    "a can", "a tin can", "a metal lid", "aluminum foil",
    # paper
    "a box", "a cardboard box", "a sheet of paper", "a crumpled paper", "a paper cup",
    "a newspaper", "a carton",
    # organic
    "food", "a fruit", "a banana peel", "an apple core", "an orange peel", "an egg shell",
    "a vegetable",
    # other
    "a glass bottle", "a jar", "a battery", "a shoe", "a piece of clothing", "a cup",
    "a piece of trash",
]
IGNORE_QUERIES = ["a person", "a human face", "a hand"]
DET_THRESHOLD = 0.10      # detector score needed to count as an object
MIN_AREA, MAX_AREA = 0.01, 0.90   # box size as a fraction of the frame
DETECT_MAX_SIDE = 640     # frames are shrunk to this before detection (speed)
PAD = 0.10                # crop padding around the box before classifying

WINDOW = 5                # last N analyses used for the decision
NEED = 4                  # ...of which this many must agree
MIN_CONF = 0.60           # ...with at least this average confidence
EMPTY_RESET = 4           # analyses with no object before the next item can be signaled
COOLDOWN = 3.0            # seconds between two signals

SMOOTH_ALPHA = 0.25       # how fast the averaged answer follows new frames (lower = steadier)
SWITCH_MARGIN = 0.15      # another group must lead by this much before the answer changes
STICKY_BONUS = 1.5        # prefer the box that overlaps the previous one

SIGNALS = {"paper": "P", "plastic": "L", "metal": "M", "organic": "O", "other": "X"}
COLORS = {"paper": (80, 175, 255), "plastic": (255, 160, 40), "metal": (200, 200, 200),
          "organic": (60, 200, 60), "other": (90, 90, 230)}  # BGR
SNAP_DIR = Path("captures")
DATASET_DIR = Path("dataset")   # keys 1-5 save the current frame here, labeled by you
DATASET_KEYS = {ord("1"): "paper", ord("2"): "plastic", ord("3"): "metal",
                ord("4"): "organic", ord("5"): "other"}


# ---------------- detection + classification ----------------
class Detector:
    """OWL-ViT zero-shot detector. All text queries go through the model in ONE forward
    pass (the transformers pipeline runs one pass per query, which is ~10x slower)."""

    def __init__(self, model_id: str, labels: list[str], device: str):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.device, self.labels = torch, device, labels
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        text = self.processor(text=[labels], return_tensors="pt", padding=True)
        self.text = {k: v.to(device) for k, v in text.items()}

    def __call__(self, image: Image.Image, threshold: float = 0.05):
        torch = self.torch
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=pixels, **self.text)
        probs = out.logits[0].sigmoid()                 # (num_boxes, num_labels)
        scores, idx = probs.max(dim=-1)
        keep = scores >= threshold
        boxes = out.pred_boxes[0][keep].float().cpu()   # (cx, cy, w, h), relative 0..1
        w, h = image.size
        results = []
        for (cx, cy, bw, bh), s, i in zip(boxes.tolist(), scores[keep].tolist(), idx[keep].tolist()):
            results.append({"label": self.labels[i], "score": s, "box": {
                "xmin": max(0.0, (cx - bw / 2) * w), "ymin": max(0.0, (cy - bh / 2) * h),
                "xmax": min(float(w), (cx + bw / 2) * w), "ymax": min(float(h), (cy + bh / 2) * h)}})
        return results


def load_detector(model_id: str = DETECTOR_ID):
    print(f"Loading detector {model_id} ...", flush=True)
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        det = Detector(model_id, OBJECT_QUERIES + IGNORE_QUERIES, device)
    except Exception as e:
        sys.exit(f"Error: could not load detector '{model_id}': {e}")
    print(f"Detector loaded on {device}.", flush=True)
    return det


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def pick_best(dets, width, height, prev_box=None):
    """Choose the clearest object: high detector score AND a reasonable size.
    Boxes that are really a person / face / hand are skipped. A box that overlaps the
    previously chosen one gets a bonus, so the choice doesn't jump between objects."""
    frame_area = width * height
    ignore = [d for d in dets if d["label"] in IGNORE_QUERIES]
    best, best_rank = None, 0.0
    for d in dets:
        if d["label"] in IGNORE_QUERIES or d["score"] < DET_THRESHOLD:
            continue
        b = d["box"]
        frac = (b[2] - b[0]) * (b[3] - b[1]) / frame_area
        if not (MIN_AREA <= frac <= MAX_AREA):
            continue
        if any(g["score"] > d["score"] and iou(g["box"], b) > 0.7 for g in ignore):
            continue
        rank = d["score"] * frac ** 0.5     # prominence
        if prev_box and iou(prev_box, b) > 0.3:
            rank *= STICKY_BONUS
        if rank > best_rank:
            best, best_rank = d, rank
    return best


def analyze(detector, clf, image: Image.Image, prev_box=None) -> dict:
    """Detect -> pick the clearest object -> classify its crop."""
    t0 = time.perf_counter()
    w, h = image.size
    scale = min(1.0, DETECT_MAX_SIDE / max(w, h))
    small = image.resize((int(w * scale), int(h * scale))) if scale < 1 else image
    raw = detector(small, threshold=DET_THRESHOLD * 0.5)
    dets = [{"label": d["label"], "score": float(d["score"]),
             "box": tuple(int(v / scale) for v in (d["box"]["xmin"], d["box"]["ymin"],
                                                    d["box"]["xmax"], d["box"]["ymax"]))}
            for d in raw]
    best = pick_best(dets, w, h, prev_box)
    result = {"box": None, "det": None, "preds": None, "group": None, "gconf": 0.0, "groups": {}, "ms": 0}
    if best:
        x0, y0, x1, y1 = best["box"]
        px, py = int((x1 - x0) * PAD), int((y1 - y0) * PAD)
        crop = image.crop((max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)))
        preds = classify_crop(clf, crop)
        groups = group_probs(preds)
        group = max(groups, key=groups.get)
        result.update(box=best["box"], det=best, preds=preds, group=group, gconf=groups[group], groups=groups)
    result["ms"] = int((time.perf_counter() - t0) * 1000)
    return result


def classify_crop(clf, crop: Image.Image):
    """All 10 labels, averaged over the crop and its mirror image (test-time augmentation).
    Returns [{'label', 'score'}] sorted best first."""
    views = [crop, crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    outs = clf(views, top_k=getattr(clf.model.config, "num_labels", 10))
    totals = {}
    for out in outs:
        for p in out:
            totals[p["label"]] = totals.get(p["label"], 0.0) + p["score"] / len(outs)
    return [{"label": k, "score": v} for k, v in sorted(totals.items(), key=lambda kv: -kv[1])]


def group_probs(preds) -> dict:
    """Add up label probabilities per group (e.g. paper = Paper + Cardboard)."""
    groups = {g: 0.0 for g in SIGNALS}
    for p in preds:
        groups[to_group(p["label"])] += p["score"]
    return groups


# ---------------- decision + Arduino ----------------
class Smoother:
    """Averages the group probabilities (and the box) over recent frames, and only changes
    its answer when another group is clearly ahead, so the label does not flicker."""

    def __init__(self, alpha: float = SMOOTH_ALPHA, margin: float = SWITCH_MARGIN):
        self.alpha, self.margin = alpha, margin
        self.reset()

    def reset(self):
        self.probs, self.box, self.group, self.label, self.empty = None, None, None, None, 0

    def update(self, result) -> dict:
        if not result or not result["box"]:
            self.empty += 1
            if self.empty >= EMPTY_RESET:
                self.reset()
            return self.view()
        self.empty = 0
        new = result["groups"]
        if self.probs is None:
            self.probs, self.box = dict(new), result["box"]
        else:
            a = self.alpha
            self.probs = {g: (1 - a) * self.probs[g] + a * new[g] for g in new}
            self.box = tuple(int(0.5 * o + 0.5 * n) for o, n in zip(self.box, result["box"]))
        best = max(self.probs, key=self.probs.get)
        if self.group is None or self.probs[best] > self.probs[self.group] + self.margin:
            self.group = best
        self.label = result["preds"][0]["label"]
        return self.view()

    def view(self) -> dict:
        if self.probs is None:
            return {"box": None, "group": None, "gconf": 0.0, "preds": None}
        return {"box": self.box, "group": self.group, "gconf": self.probs[self.group],
                "preds": [{"label": self.label, "score": self.probs[self.group]}]}


class Decider:
    """Turns a stream of per-frame results into ONE signal per item."""

    def __init__(self, target: str = "any"):
        self.target = target
        self.hist = deque(maxlen=WINDOW)
        self.empty = 0
        self.signaled = None          # group already signaled for the current item
        self.last_time = 0.0

    def reset(self):
        self.hist.clear()
        self.signaled = None

    def update(self, group, conf):
        """Feed one analysis (group=None when no object). Returns a dict describing the state;
        state['send'] is the group to signal now, or None."""
        if group is None:
            self.empty += 1
            self.hist.append(None)
            if self.empty >= EMPTY_RESET:
                self.signaled = None   # item gone -> ready for the next one
            return {"send": None, "status": "waiting for an object"}
        self.empty = 0
        self.hist.append((group, conf))
        votes = [item[1] for item in self.hist if item and item[0] == group]
        confirmed = len(votes) >= NEED and sum(votes) / len(votes) >= MIN_CONF
        if not confirmed:
            return {"send": None, "status": f"checking {group.upper()} {len(votes)}/{NEED}"}
        if self.target not in ("any", group):
            return {"send": None, "status": f"{group.upper()} is not the target ({self.target.upper()})"}
        if self.signaled == group:
            return {"send": None, "status": f"{group.upper()} already sent - remove item"}
        if time.monotonic() - self.last_time < COOLDOWN:
            return {"send": None, "status": "cooldown"}
        self.signaled, self.last_time = group, time.monotonic()
        return {"send": group, "status": f"SENT {group.upper()}"}


def find_arduino_port():
    try:
        from serial.tools import list_ports
    except ImportError:
        return None, "pyserial not installed"
    ports = list(list_ports.comports())
    for p in ports:
        if any(k in p.device for k in ("usbmodem", "usbserial", "wchusbserial", "ttyACM", "ttyUSB")):
            return p.device, None
    names = ", ".join(p.device for p in ports) or "none"
    return None, f"no Arduino-like port found (ports: {names})"


class Arduino:
    def __init__(self, port: str, baud: int = 9600):
        import serial
        self.port = port
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0)
        time.sleep(2.0)  # most boards reset when the port opens
        self.ser.reset_input_buffer()

    def send(self, code: str):
        self.ser.write(f"{code}\n".encode())
        self.ser.flush()

    def replies(self):
        out = []
        while self.ser.in_waiting:
            line = self.ser.readline().decode(errors="replace").strip()
            if line:
                out.append(line)
        return out

    def close(self):
        self.ser.close()


# ---------------- drawing ----------------
def draw(frame, result, header):
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)
    for i, line in enumerate(header):
        cv2.putText(frame, line, (15, 28 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    if not result or not result["box"]:
        return
    x0, y0, x1, y1 = result["box"]
    group, conf = result["group"], result["gconf"]
    color = COLORS[group] if conf >= MIN_CONF else (255, 255, 255)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
    tag = f"{group.upper()} {conf:.0%}  ({result['preds'][0]['label']})"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    ty = max(y0, 70 + th + 10)
    cv2.rectangle(frame, (x0, ty - th - 10), (x0 + tw + 10, ty), color, -1)
    cv2.putText(frame, tag, (x0 + 5, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)


# ---------------- background worker ----------------
class Worker(threading.Thread):
    """Runs detection + classification on the newest frame while the video keeps playing."""

    def __init__(self, detector, clf):
        super().__init__(daemon=True)
        self.detector, self.clf = detector, clf
        self.lock = threading.Lock()
        self.frame, self.result, self.fresh = None, None, False
        self.prev_box = None
        self.stopped = threading.Event()
        self.error = None

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def take(self):
        with self.lock:
            fresh, self.fresh = self.fresh, False
            return self.result, fresh

    def run(self):
        while not self.stopped.is_set():
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                time.sleep(0.01)
                continue
            try:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = analyze(self.detector, self.clf, img, self.prev_box)
                self.prev_box = res["box"]
            except Exception as e:
                self.error = e
                continue
            with self.lock:
                self.result, self.fresh = res, True


# ---------------- modes ----------------
def run_test(folder: Path, detector, clf) -> int:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS) if folder.is_dir() else [folder]
    if not images:
        sys.exit(f"Error: no images in {folder}")
    out = Path("test_out")
    out.mkdir(exist_ok=True)
    for p in images:
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"[SKIP] {p.name}: {e}")
            continue
        res = analyze(detector, clf, img)
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        if res["box"]:
            print(f"{p.name}: {res['group'].upper()} {res['gconf']:.1%} (top label {res['preds'][0]['label']})  "
                  f"box={res['box']} detector='{res['det']['label']}' {res['det']['score']:.2f}  [{res['ms']} ms]")
        else:
            print(f"{p.name}: no object found  [{res['ms']} ms]")
        draw(frame, res, [p.name])
        cv2.imwrite(str(out / f"{p.stem}_boxed.jpg"), frame)
    print(f"Boxed images saved to {out.resolve()}")
    return 0


def run_eval(folder: Path, detector, clf) -> int:
    """Accuracy on your own labeled frames: dataset/<group>/*.jpg (saved with keys 1-5).
    Runs the full pipeline (detector + classifier) on every frame."""
    names = list(SIGNALS)
    confusion = {g: {p: 0 for p in names + ["none"]} for g in names}
    mistakes, total, correct = [], 0, 0
    for g in names:
        for p in sorted((folder / g).glob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"[SKIP] {p}: {e}")
                continue
            res = analyze(detector, clf, img)
            pred = res["group"] if res["box"] else "none"
            confusion[g][pred] += 1
            total += 1
            if pred == g:
                correct += 1
            else:
                why = f"{pred.upper()} {res['gconf']:.0%} (detector: {res['det']['label']})" if res["box"] else "no object found"
                mistakes.append(f"  {g}/{p.name}: true {g.upper()}, got {why}")
    if not total:
        sys.exit(f"Error: no labeled images in {folder}/<group>/. Collect some with keys 1-5 in live mode.")

    print(f"\nOVERALL ACCURACY: {correct}/{total} = {correct / total:.1%}\n")
    corner = "true / predicted"
    print(f"{corner:<17}" + "".join(f"{n:>9}" for n in names + ["none"]) + "   accuracy")
    for g in names:
        row = confusion[g]
        n = sum(row.values())
        acc = f"{row[g] / n:.0%} ({row[g]}/{n})" if n else "-"
        print(f"{g:<17}" + "".join(f"{row[c]:>9}" for c in names + ["none"]) + f"   {acc}")
    if mistakes:
        print("\nMistakes:")
        print("\n".join(mistakes))
    return 0


def open_camera(index: int, wait_seconds: float = 30):
    deadline, told = time.monotonic() + wait_seconds, False
    while True:
        cap = cv2.VideoCapture(index)
        if cap.isOpened() and cap.read()[0]:
            return cap
        cap.release()
        if time.monotonic() > deadline:
            sys.exit(f"Error: could not open camera {index} (check the connection, or allow Terminal "
                     "in System Settings > Privacy & Security > Camera).")
        if not told:
            print("Waiting for the camera... if macOS asks for camera access, click Allow.", flush=True)
            told = True
        time.sleep(1.5)


def run_live(args, detector, clf) -> int:
    arduino = None
    if not args.no_serial:
        port = args.port
        if port == "auto":
            port, why = find_arduino_port()
            if not port:
                print(f"Arduino: {why}. Running WITHOUT serial (signals are only printed).", flush=True)
        if port:
            try:
                arduino = Arduino(port, args.baud)
                print(f"Arduino connected on {port} @ {args.baud} baud.", flush=True)
            except Exception as e:
                sys.exit(f"Error: could not open serial port {port}: {e}")

    cap = open_camera(args.camera)
    win = "Smart bin (1-5 = save labeled sample, s = snapshot, r = reset, q = quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    worker = Worker(detector, clf)
    worker.start()
    decider = Decider(args.target)
    smoother = Smoother()
    view = smoother.view()
    status, last_sent, fails, shown = "starting...", "-", 0, None
    print(f"Camera {args.camera} open. Target: {args.target.upper()}. Show one item to the camera.\n", flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    print("Error: camera stopped sending frames.")
                    return 1
                time.sleep(0.05)
                continue
            fails = 0
            if args.mirror:
                frame = cv2.flip(frame, 1)
            worker.submit(frame.copy())

            result, fresh = worker.take()
            if worker.error:
                print(f"[warn] analysis failed: {worker.error}", flush=True)
                worker.error = None
            if fresh:
                view = smoother.update(result)
                if view["box"] and result["box"]:
                    state = decider.update(view["group"], view["gconf"])
                else:
                    state = decider.update(None, 0.0)
                status = state["status"]
                if decider.signaled and decider.signaled == view["group"]:
                    status = f"LOCKED {view['group'].upper()} - remove item"
                if view["group"] != shown:
                    shown = view["group"]
                    if shown:
                        print(f"[answer] {shown.upper()} {view['gconf']:.0%}", flush=True)
                if state["send"]:
                    code = SIGNALS[state["send"]]
                    last_sent = f"{state['send'].upper()} ({code}) at {datetime.now():%H:%M:%S}"
                    if arduino:
                        arduino.send(code)
                        print(f"[signal] sent '{code}' = {state['send'].upper()} to {arduino.port}", flush=True)
                    else:
                        print(f"[signal] (dry run) would send '{code}' = {state['send'].upper()}", flush=True)
            if arduino:
                for line in arduino.replies():
                    print(f"[arduino] {line}", flush=True)

            ms = result["ms"] if result else 0
            header = [f"{status}   | analysis {ms} ms",
                      f"target: {args.target.upper()}  | arduino: {arduino.port if arduino else 'off'}  | last: {last_sent}"]
            clean = frame.copy()
            draw(frame, view, header)
            cv2.imshow(win, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                decider.reset()
                smoother.reset()
                print("[reset] ready to signal again", flush=True)
            if key in DATASET_KEYS:
                true_group = DATASET_KEYS[key]
                folder = DATASET_DIR / true_group
                folder.mkdir(parents=True, exist_ok=True)
                name = folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f.jpg")
                cv2.imwrite(str(name), clean)
                said = f"{view['group'].upper()} {view['gconf']:.0%}" if view["box"] else "no object"
                n = len(list(folder.glob("*.jpg")))
                print(f"[dataset] saved #{n} as {true_group.upper()}   (model said: {said})", flush=True)
            if key == ord("s"):
                SNAP_DIR.mkdir(exist_ok=True)
                name = SNAP_DIR / datetime.now().strftime("bin_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(str(name), clean)
                print(f"Saved {name}", flush=True)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        worker.stopped.set()
        cap.release()
        cv2.destroyAllWindows()
        if arduino:
            arduino.close()
    print("Closed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Smart bin: detect, classify and signal an Arduino.")
    ap.add_argument("--camera", type=int, default=0, help="camera index (0 = built-in)")
    ap.add_argument("--target", default="any", choices=["any", *SIGNALS], help="only signal this group")
    ap.add_argument("--port", default="auto", help="serial port, e.g. /dev/cu.usbmodem1101 (default: auto)")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--no-serial", action="store_true", help="never open a serial port (dry run)")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="do not mirror the video")
    ap.add_argument("--test", metavar="PATH", help="run on an image or folder instead of the camera")
    ap.add_argument("--eval", metavar="DIR", nargs="?", const=str(DATASET_DIR),
                    help="measure accuracy on labeled frames in DIR/<group>/ (default: dataset)")
    args = ap.parse_args()

    for path in (args.test, args.eval):
        if path and not Path(path).exists():
            sys.exit(f"Error: path not found: {path}")

    clf = load_classifier()
    detector = load_detector()
    if args.eval:
        return run_eval(Path(args.eval), detector, clf)
    if args.test:
        return run_test(Path(args.test), detector, clf)
    return run_live(args, detector, clf)


if __name__ == "__main__":
    sys.exit(main())
