"""
Camera Worker - Threaded camera capture for PySide6.
Priority order:
  1. picamera2 (Raspberry Pi native)
  2. rpicam-still subprocess (fallback for Pi 5)
  3. OpenCV VideoCapture (USB / V4L2)
  4. Simulation canvas (last resort — logs a BIG warning)
"""

import os
import subprocess
import tempfile
import time
import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot, QThread
from PySide6.QtGui import QImage

from config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS_DELAY_MS

# ── Debug flag ────────────────────────────────────────────────────────────────
DEBUG = True

def dbg(msg):
    if DEBUG:
        print(f"[CAMERA DEBUG] {msg}", flush=True)


class CameraWorker(QObject):
    """Captures frames in a background thread and emits them as QImage signals."""

    frame_ready      = Signal(QImage)
    frame_bgr_ready  = Signal(object)
    status_changed   = Signal(str)
    finished         = Signal()

    # Emitted whenever we successfully save a snapshot to disk
    snapshot_saved   = Signal(str)   # path to the saved JPEG

    def __init__(self):
        super().__init__()
        self.running  = False
        self.capture  = None
        self.picam2   = None
        self._backend = "none"

    # ── Public API ────────────────────────────────────────────────────────────

    @Slot()
    def start(self):
        """Start camera capture loop (called from worker thread)."""
        dbg("start() called")

        if self._start_picamera2():
            dbg("Using backend: picamera2")
            self._backend = "picamera2"
            self._picamera2_loop()
            self.picam2 = None
            if not self.running:
                self.finished.emit()
                return

        if self._start_opencv():
            dbg("Using backend: OpenCV")
            self._backend = "opencv"
            self._opencv_loop()
            self.capture = None
            if not self.running:
                self.finished.emit()
                return

        # Last resort
        dbg("⚠️  ALL real camera backends failed — entering SIMULATION MODE.")
        dbg("⚠️  Images sent to the model will be FAKE. Fix your camera driver!")
        self._backend = "simulation"
        self.running = True
        self.status_changed.emit("⚠ Simulation Mode (no camera)")
        self._simulation_loop()
        self.finished.emit()

    @Slot()
    def stop(self):
        """Stop the capture loop."""
        dbg("stop() called")
        self.running = False

    def capture_snapshot(self, out_path: str) -> bool:
        """
        Save the CURRENT live frame to *out_path* (JPEG).
        Returns True on success.  Called from the UI thread before scanning.
        """
        dbg(f"capture_snapshot() → backend={self._backend}, path={out_path}")

        # --- picamera2: grab a fresh high-quality still ---
        if self._backend == "picamera2" and self.picam2:
            try:
                arr = self.picam2.capture_array()
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                ok = cv2.imwrite(out_path, bgr)
                dbg(f"  picamera2 still saved OK={ok}, shape={bgr.shape}")
                return ok
            except Exception as e:
                dbg(f"  picamera2 still failed: {e}")

        # --- rpicam-still subprocess fallback ---
        if self._backend in ("picamera2", "none"):
            try:
                result = subprocess.run(
                    ["rpicam-still", "-o", out_path,
                     "--width", str(CAMERA_WIDTH),
                     "--height", str(CAMERA_HEIGHT),
                     "-t", "500",   # 500 ms warmup
                     "--nopreview"],
                    capture_output=True, timeout=10
                )
                dbg(f"  rpicam-still returncode={result.returncode}")
                if result.returncode == 0 and os.path.exists(out_path):
                    dbg(f"  rpicam-still saved to {out_path}")
                    return True
                else:
                    dbg(f"  rpicam-still stderr: {result.stderr.decode()[:200]}")
            except FileNotFoundError:
                dbg("  rpicam-still not found in PATH")
            except Exception as e:
                dbg(f"  rpicam-still exception: {e}")

        # --- OpenCV: grab the most recent frame ---
        if self._backend == "opencv" and self.capture and self.capture.isOpened():
            ok, frame = self.capture.read()
            if ok and frame is not None:
                cv2.imwrite(out_path, frame)
                dbg(f"  OpenCV frame saved, shape={frame.shape}")
                return True
            dbg("  OpenCV read() failed")

        dbg("  ⚠ No real camera available for snapshot — saving fake simulation frame")
        return False

    # ── Private helpers ───────────────────────────────────────────────────────

    def _start_picamera2(self):
        if os.getenv("CAMERA_BACKEND", "auto").lower() == "opencv":
            return False
        try:
            from picamera2 import Picamera2
        except ImportError:
            dbg("picamera2 not installed")
            return False
        try:
            self.picam2 = Picamera2()
            cfg = self.picam2.create_preview_configuration(
                main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"}
            )
            self.picam2.configure(cfg)
            self.picam2.start()
            time.sleep(0.5)          # allow sensor to settle
            self.running = True
            self.status_changed.emit("Pi Camera ready ✓")
            dbg(f"picamera2 started ({CAMERA_WIDTH}x{CAMERA_HEIGHT})")
            return True
        except Exception as e:
            dbg(f"picamera2 init failed: {e}")
            self.status_changed.emit(f"Pi Camera error: {str(e)[:40]}")
            self.picam2 = None
            return False

    def _picamera2_loop(self):
        dbg("_picamera2_loop() started")
        while self.running and self.picam2:
            try:
                frame_rgb = self.picam2.capture_array()
                if frame_rgb is None:
                    raise RuntimeError("capture_array() returned None")
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                self._emit_frame(frame_bgr)
            except Exception as e:
                dbg(f"picamera2 loop error: {e}")
                self.status_changed.emit(f"Camera error: {str(e)[:35]}")
                break
            QThread.msleep(CAMERA_FPS_DELAY_MS)
        if self.picam2:
            try:
                self.picam2.stop()
                dbg("picamera2 stopped")
            except Exception:
                pass

    def _start_opencv(self):
        dbg("Trying OpenCV VideoCapture(0)…")
        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        if self.capture.isOpened():
            ok, test = self.capture.read()
            if ok and test is not None:
                self.running = True
                self.status_changed.emit("Camera ready ✓")
                dbg(f"OpenCV camera opened, frame shape={test.shape}")
                return True
        dbg("OpenCV camera not available")
        self.status_changed.emit("No camera detected")
        return False

    def _opencv_loop(self):
        dbg("_opencv_loop() started")
        while self.running:
            ok, frame = self.capture.read()
            if ok and frame is not None:
                self._emit_frame(frame)
            else:
                dbg("OpenCV read() failed — stopping loop")
                self.status_changed.emit("Camera disconnected")
                break
            QThread.msleep(CAMERA_FPS_DELAY_MS)
        if self.capture:
            self.capture.release()
            dbg("OpenCV capture released")

    def _simulation_loop(self):
        dbg("_simulation_loop() started")
        w, h = CAMERA_WIDTH, CAMERA_HEIGHT
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            r = int(26 + (y / h) * 30)
            g = int(26 + (y / h) * 50)
            b = int(46 + (y / h) * 60)
            frame[y, :] = [b, g, r]
        cv2.circle(frame, (w // 2, h // 2 + 20), 110, (200, 200, 200), 3)
        cv2.circle(frame, (w // 2, h // 2 + 20), 80,  (100, 80, 60), -1)
        cv2.putText(frame, "SIMULATION MODE — NO REAL CAMERA",
                    (w // 2 - 220, h // 2 - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 64, 255), 2)
        cv2.putText(frame, "Detection results will be MEANINGLESS",
                    (w // 2 - 200, h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 145, 255), 1)
        while self.running:
            self._emit_frame(frame)
            QThread.msleep(CAMERA_FPS_DELAY_MS)

    def _emit_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.frame_ready.emit(image)
        self.frame_bgr_ready.emit(frame_bgr.copy())
