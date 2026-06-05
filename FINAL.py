"""Squat rep tracker using MediaPipe Pose (Tasks API) + OpenCV.
Rotary encoder (via gpiod v2 on Orange Pi 5) selects number of sets
before tracking begins.

Usage:
    sudo python3 squat_tracker.py

Hotkeys (focus the video window):
    q  quit
    r  reset rep counter
    p  pause / resume

Encoder wiring (OPi5 physical pins):
    CLK -> Pin 15  (gpiochip0 line 28)
    DT  -> Pin 16  (gpiochip1 line 27)
    SW  -> Pin 18  (gpiochip1 line 26)
    +   -> Pin 17  (3.3V)
    GND -> Pin 25

On first run, downloads the MediaPipe pose model (~6 MB) into ./models/.
"""
import math
import os
import sys
import time
import threading
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import gpiod
from gpiod.line import Direction, Bias

# --- model ---
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# --- GPIO (gpiod v2, Orange Pi 5) ---
CLK_CHIP, CLK_LINE = '/dev/gpiochip0', 28
DT_CHIP,  DT_LINE  = '/dev/gpiochip1', 27
SW_CHIP,  SW_LINE  = '/dev/gpiochip1', 26

# --- BlazePose landmark indices ---
LM_LEFT_HIP    = 23
LM_RIGHT_HIP   = 24
LM_LEFT_KNEE   = 25
LM_RIGHT_KNEE  = 26
LM_LEFT_ANKLE  = 27
LM_RIGHT_ANKLE = 28

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# --- rep counter thresholds ---
UP_THRESHOLD       = 160.0
DOWN_THRESHOLD     = 100.0
CUE_LINGER_SECONDS = 2.0
VISIBILITY_MIN     = 0.5

# --- set selection limits ---
MIN_SETS = 1
MAX_SETS = 10


# ─────────────────────────────────────────────
# Encoder reader (runs in its own thread)
# ─────────────────────────────────────────────

class EncoderReader:
    """Non-blocking rotary encoder reader using gpiod v2."""

    def __init__(self):
        self._delta    = 0          # accumulated rotation steps
        self._clicked  = False      # button pressed since last check
        self._lock     = threading.Lock()
        self._running  = True

        settings = gpiod.LineSettings(direction=Direction.INPUT, bias=Bias.PULL_UP)
        self._clk_req = gpiod.request_lines(CLK_CHIP, consumer="enc_clk", config={CLK_LINE: settings})
        self._dt_req  = gpiod.request_lines(DT_CHIP,  consumer="enc_dt",  config={DT_LINE:  settings})
        self._sw_req  = gpiod.request_lines(SW_CHIP,  consumer="enc_sw",  config={SW_LINE:  settings})

        self._last_clk = self._clk_req.get_value(CLK_LINE)
        self._last_sw  = self._sw_req.get_value(SW_LINE)

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            clk = self._clk_req.get_value(CLK_LINE)
            dt  = self._dt_req.get_value(DT_LINE)
            sw  = self._sw_req.get_value(SW_LINE)

            # Rotation: detect falling edge on CLK
            if clk != self._last_clk and clk == 0:
                with self._lock:
                    if dt != clk:
                        self._delta += 1   # clockwise
                    else:
                        self._delta -= 1   # counter-clockwise

            # Button: detect falling edge on SW (active low)
            if sw == 0 and self._last_sw == 1:
                time.sleep(0.02)           # debounce
                if self._sw_req.get_value(SW_LINE) == 0:
                    with self._lock:
                        self._clicked = True

            self._last_clk = clk
            self._last_sw  = sw
            time.sleep(0.001)

    def get_delta(self):
        """Return accumulated rotation steps and reset."""
        with self._lock:
            d = self._delta
            self._delta = 0
        return d

    def was_clicked(self):
        """Return True if button was pressed since last call."""
        with self._lock:
            c = self._clicked
            self._clicked = False
        return c

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self._clk_req.release()
        self._dt_req.release()
        self._sw_req.release()


# ─────────────────────────────────────────────
# Set-selection screen
# ─────────────────────────────────────────────

def run_set_selection(cap, encoder):
    """Show set-selection screen. Returns chosen number of sets."""
    num_sets = 3  # default

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Darken frame as background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Handle encoder input
        delta = encoder.get_delta()
        if delta != 0:
            num_sets = max(MIN_SETS, min(MAX_SETS, num_sets + delta))

        if encoder.was_clicked():
            return num_sets

        # Also allow keyboard: up/down arrows, Enter to confirm
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return None
        if key == 82 or key == ord('+'):   # up arrow or +
            num_sets = min(MAX_SETS, num_sets + 1)
        if key == 84 or key == ord('-'):   # down arrow or -
            num_sets = max(MIN_SETS, num_sets - 1)
        if key == 13 or key == ord(' '):   # Enter or Space
            return num_sets

        # ── Draw UI ──
        cx = w // 2

        # Title
        title = "How many sets?"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        cv2.putText(frame, title, (cx - tw // 2, h // 2 - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

        # Big number
        num_str = str(num_sets)
        (nw, nh), _ = cv2.getTextSize(num_str, cv2.FONT_HERSHEY_SIMPLEX, 5.0, 6)
        cv2.putText(frame, num_str, (cx - nw // 2, h // 2 + nh // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 255, 255), 6)

        # Arrows to show min/max limits
        if num_sets > MIN_SETS:
            cv2.putText(frame, "-", (cx - nw // 2 - 60, h // 2 + nh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (180, 180, 180), 4)
        if num_sets < MAX_SETS:
            cv2.putText(frame, "+", (cx + nw // 2 + 20, h // 2 + nh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (180, 180, 180), 4)

        # Instructions
        instr = "Rotate encoder to adjust   |   Click to confirm"
        (iw, _), _ = cv2.getTextSize(instr, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, instr, (cx - iw // 2, h // 2 + 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Squat Tracker", frame)


# ─────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────

def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Fetching pose model (~6 MB) from {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  saved to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) // 1024} KB)")
    except Exception as e:
        print(f"ERROR: failed to download model: {e}")
        sys.exit(1)


def angle_at_vertex(a, v, b):
    ax, ay = a[0] - v[0], a[1] - v[1]
    bx, by = b[0] - v[0], b[1] - v[1]
    cross = ax * by - ay * bx
    dot   = ax * bx + ay * by
    return math.degrees(math.atan2(abs(cross), dot))


def lm_point(lm, idx, w, h):
    p = lm[idx]
    if getattr(p, "visibility", 1.0) < VISIBILITY_MIN:
        return None
    return (p.x * w, p.y * h)


def leg_knee_angle(lm, w, h, hip_i, knee_i, ankle_i):
    hip   = lm_point(lm, hip_i,   w, h)
    knee  = lm_point(lm, knee_i,  w, h)
    ankle = lm_point(lm, ankle_i, w, h)
    if hip and knee and ankle:
        return angle_at_vertex(hip, knee, ankle)
    return None


def compute_knee_angle(lm, w, h):
    r = leg_knee_angle(lm, w, h, LM_RIGHT_HIP, LM_RIGHT_KNEE, LM_RIGHT_ANKLE)
    l = leg_knee_angle(lm, w, h, LM_LEFT_HIP,  LM_LEFT_KNEE,  LM_LEFT_ANKLE)
    if r is not None and l is not None:
        return (r + l) / 2.0
    return r if r is not None else l


# ─────────────────────────────────────────────
# Rep counter
# ─────────────────────────────────────────────

class RepCounter:
    def __init__(self):
        self.reps              = 0
        self.state             = "UP"
        self.min_angle_in_rep  = 999.0
        self.last_cue          = ""
        self.last_cue_at       = 0.0

    def update(self, angle):
        if angle is None:
            return
        if self.state == "UP":
            if angle < DOWN_THRESHOLD:
                self.state = "DOWN"
                self.min_angle_in_rep = angle
        else:
            if angle < self.min_angle_in_rep:
                self.min_angle_in_rep = angle
            if angle > UP_THRESHOLD:
                self.state = "UP"
                self.reps += 1
                self.last_cue    = self._cue(self.min_angle_in_rep)
                self.last_cue_at = time.time()
                self.min_angle_in_rep = 999.0

    @staticmethod
    def _cue(min_angle):
        if min_angle < 90:
            return "Great depth!"
        if min_angle < 110:
            return "Good rep"
        return "Go lower"

    def reset(self):
        self.reps              = 0
        self.state             = "UP"
        self.min_angle_in_rep  = 999.0
        self.last_cue          = ""
        self.last_cue_at       = 0.0


# ─────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────

def draw_landmarks(frame, lm, w, h):
    pts = {}
    for i, p in enumerate(lm):
        if getattr(p, "visibility", 1.0) >= VISIBILITY_MIN:
            pts[i] = (int(p.x * w), int(p.y * h))
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for x, y in pts.values():
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def draw_hud(frame, reps, angle, state, cue, paused, fps, current_set, total_sets):
    h, w = frame.shape[:2]

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 76), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    angle_str = f"{angle:.0f} deg" if angle is not None else "--"
    line1 = f"Reps: {reps}    Angle: {angle_str}    State: {state}    FPS: {fps:.1f}"
    cv2.putText(frame, line1, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if cue:
        cv2.putText(frame, cue, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Set indicator (top-right)
    set_str = f"Set {current_set} / {total_sets}"
    (sw2, _), _ = cv2.getTextSize(set_str, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.putText(frame, set_str, (w - sw2 - 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)

    if paused:
        cv2.putText(frame, "PAUSED", (w // 2 - 90, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    ensure_model()

    # Init encoder
    try:
        encoder = EncoderReader()
    except Exception as e:
        print(f"ERROR: could not initialise encoder: {e}")
        sys.exit(1)

    # Open webcam
    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        c = cv2.VideoCapture(0, backend)
        if c.isOpened():
            ok, _ = c.read()
            if ok:
                cap = c
                break
        c.release()
    if cap is None:
        print("ERROR: could not open webcam (device 0).")
        encoder.close()
        sys.exit(1)

    cv2.namedWindow("Squat Tracker", cv2.WINDOW_NORMAL)

    # ── Set selection ──
    total_sets = run_set_selection(cap, encoder)
    if total_sets is None:
        cap.release()
        encoder.close()
        cv2.destroyAllWindows()
        return

    print(f"Starting workout: {total_sets} set(s)")

    # ── Pose tracking ──
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    counter      = RepCounter()
    paused       = False
    last_angle   = None
    last_lm      = None
    live_cue     = ""
    last_ts      = time.time()
    start_ts     = time.time()
    fps          = 0.0
    current_set  = 1

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("WARN: failed to read frame")
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                if not paused:
                    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms    = int((time.time() - start_ts) * 1000)
                    result   = landmarker.detect_for_video(mp_image, ts_ms)

                    angle   = None
                    last_lm = None
                    if result.pose_landmarks:
                        lm      = result.pose_landmarks[0]
                        angle   = compute_knee_angle(lm, w, h)
                        last_lm = lm
                    counter.update(angle)
                    last_angle = angle

                    now = time.time()
                    dt  = now - last_ts
                    if dt > 0:
                        inst = 1.0 / dt
                        fps = fps * 0.8 + inst * 0.2 if fps > 0 else inst
                    last_ts = now

                # Show cue while linger time active
                if counter.last_cue and (time.time() - counter.last_cue_at) < CUE_LINGER_SECONDS:
                    live_cue = counter.last_cue
                else:
                    live_cue = ""

                if last_lm is not None:
                    draw_landmarks(frame, last_lm, w, h)
                draw_hud(frame, counter.reps, last_angle, counter.state,
                         live_cue, paused, fps, current_set, total_sets)

                cv2.imshow("Squat Tracker", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    break
                if key == ord('r'):
                    counter.reset()
                if key == ord('p'):
                    paused = not paused
                    last_ts = time.time()
                # Next set with 'n'
                if key == ord('n') and current_set < total_sets:
                    current_set += 1
                    counter.reset()

        finally:
            cap.release()
            encoder.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()