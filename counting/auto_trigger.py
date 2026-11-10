"""Hitung otomatis: jalankan counting setelah isi ROI diam selama AUTO_STILL_SECONDS.

Alurnya:
1. Ambil frame preview secara berkala (ringan, bukan snapshot resolusi penuh).
2. Kecilkan ROI, ubah ke abu-abu, blur, lalu bandingkan dengan frame sebelumnya.
3. Jika porsi piksel yang berubah melebihi AUTO_MOTION_RATIO, dianggap ada gerakan:
   pemicu "dipersenjatai" (armed) dan penghitung waktu diam diulang dari nol.
4. Jika sudah armed dan tidak ada gerakan selama AUTO_STILL_SECONDS, panggil
   ObjectCounter.count() satu kali, lalu tunggu gerakan berikutnya.

Dengan begitu susunan yang sama tidak dihitung berulang-ulang; hitungan baru hanya
terjadi setelah ada benda yang ditambah, diambil, atau digeser.
"""
import logging
import threading
import time

import cv2

from camera.camera_manager import CameraUnavailable
from counting.counter import CountingBusy
from counting.roi import roi_bounds

log = logging.getLogger(__name__)


def scene_signature(frame, cfg, width=160):
    """Versi kecil, abu-abu, dan blur dari ROI untuk mendeteksi gerakan."""
    x1, y1, x2, y2 = roi_bounds(frame.shape, cfg)
    roi = frame[y1:y2, x1:x2]
    height = max(1, round(roi.shape[0] * width / max(1, roi.shape[1])))
    small = cv2.resize(roi, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def motion_ratio(previous, current, pixel_threshold):
    """Porsi piksel yang berubah lebih dari pixel_threshold (0..1)."""
    if previous is None or previous.shape != current.shape:
        return 1.0
    changed = cv2.absdiff(previous, current) > pixel_threshold
    return float(changed.mean())


class AutoCounter:
    def __init__(self, camera, counter, cfg, clock=time.monotonic):
        self.camera, self.counter, self.cfg, self.clock = camera, counter, cfg, clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._enabled = bool(cfg.AUTO_COUNT_ENABLED)
        self._reset_state()

    def _reset_state(self):
        self._previous = None
        self._armed = True          # susunan pertama yang diam langsung dihitung
        self._still_since = None
        self._state = "settling"
        self._last_motion = 0.0
        self._last_error = None

    # ---------- kontrol ----------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="auto-counter", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def set_enabled(self, enabled):
        with self._lock:
            self._enabled = bool(enabled)
            self._reset_state()
        return self.status()

    def rearm(self):
        """Dipanggil setelah RESET agar susunan yang sedang diam dihitung lagi."""
        with self._lock:
            self._armed = True
            self._still_since = None

    def status(self):
        with self._lock:
            still = 0.0
            if self._enabled and self._armed and self._still_since is not None:
                still = max(0.0, self.clock() - self._still_since)
            return {"enabled": self._enabled, "state": self._state if self._enabled else "off",
                    "armed": self._armed, "still_seconds": round(still, 1),
                    "required_seconds": self.cfg.AUTO_STILL_SECONDS,
                    "motion": round(self._last_motion, 4), "error": self._last_error}

    # ---------- inti ----------
    def step(self, frame):
        """Proses satu frame. Mengembalikan True jika counting perlu dijalankan."""
        signature = scene_signature(frame, self.cfg)
        now = self.clock()
        with self._lock:
            if not self._enabled:
                return False
            ratio = motion_ratio(self._previous, signature, self.cfg.AUTO_PIXEL_THRESHOLD)
            first_frame = self._previous is None
            self._previous = signature
            self._last_motion = ratio
            if first_frame or ratio > self.cfg.AUTO_MOTION_RATIO:
                if not first_frame:
                    self._armed = True
                self._still_since = now
                self._state = "moving" if not first_frame else "settling"
                return False
            if not self._armed:
                self._state = "waiting_motion"
                return False
            if self._still_since is None:
                self._still_since = now
            self._state = "settling"
            if now - self._still_since < self.cfg.AUTO_STILL_SECONDS:
                return False
            self._state = "counting"
            return True

    def _finish(self, success, error=None):
        with self._lock:
            self._last_error = error
            if success:
                self._armed = False
                self._state = "waiting_motion"
            else:
                self._still_since = self.clock()   # coba lagi setelah jeda diam berikutnya
                self._state = "settling"

    def _run(self):
        interval = 1.0 / self.cfg.AUTO_SAMPLE_FPS
        while not self._stop.wait(interval):
            try:
                frame = self.camera.get_frame()
            except CameraUnavailable:
                with self._lock:
                    self._previous, self._still_since = None, None
                    if self._enabled:
                        self._state = "camera_unavailable"
                continue
            try:
                if not self.step(frame):
                    continue
            except Exception:
                log.exception("Auto-count motion check failed")
                continue
            try:
                result = self.counter.count()
                log.info("Auto-count: %s objek", result.get("count"))
                self._finish(True)
            except CountingBusy:
                self._finish(False)          # counter sedang sibuk (mis. RESET); coba lagi
            except CameraUnavailable as exc:
                self._finish(False, str(exc))
            except Exception as exc:
                log.exception("Auto-count failed")
                self._finish(False, f"Hitung otomatis gagal: {exc}")
