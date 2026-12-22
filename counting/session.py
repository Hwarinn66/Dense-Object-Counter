"""Mode hitung yang sedang aktif beserta detector, counter, dan auto-trigger-nya."""
import logging
import threading

from detection.factory import create_detector
from .auto_trigger import AutoCounter
from .counter import CountingBusy, ObjectCounter
from .modes import MODES

log = logging.getLogger(__name__)


class CountingSession:
    """Satu kamera, satu mode aktif. Model dimuat saat modenya pertama kali dipilih."""

    def __init__(self, camera, cfg, detector=None):
        self.camera, self.cfg = camera, cfg
        self._injected = detector          # test double; dipakai untuk semua mode
        self._detectors = {}
        self._switch_lock = threading.Lock()
        self._auto_enabled = bool(cfg.AUTO_COUNT_ENABLED)
        self.mode = self.counter = self.auto = self.error = None
        self.loading = None

    def model_ready(self, mode):
        cfg = mode.configure(self.cfg)
        return self._injected is not None or cfg.DETECTOR == "opencv" or cfg.MODEL_PATH.is_file()

    def _detector(self, mode, cfg):
        if self._injected is not None:
            return self._injected
        if mode.key not in self._detectors:
            self._detectors[mode.key] = create_detector(cfg, mode)
        return self._detectors[mode.key]

    def select(self, key):
        """Pindah mode. Jika model gagal dimuat, dashboard tetap hidup dan `error` terisi."""
        mode = MODES[key]
        if not self._switch_lock.acquire(blocking=False):
            raise CountingBusy("Mode lain sedang dimuat; tunggu sebentar")
        try:
            if self.mode is mode and self.counter is not None:
                return
            self.loading = mode.key
            cfg = mode.configure(self.cfg)
            try:
                detector, error = self._detector(mode, cfg), None
            except Exception as exc:
                detector, error = None, str(exc)
                log.exception("Detector unavailable; camera/dashboard remain running")
            self._retire()
            counter = ObjectCounter(self.camera, detector, cfg, mode) if detector else None
            auto = AutoCounter(self.camera, counter, cfg) if counter else None
            self.mode, self.error, self.counter, self.auto = mode, error, counter, auto
            if auto:
                auto.set_enabled(self._auto_enabled)
                auto.start()
        finally:
            self.loading = None
            self._switch_lock.release()

    def _retire(self):
        """Hentikan mode lama. CountingBusy jika mode itu masih menghitung."""
        if self.counter:
            self.counter.close()
        if self.auto:
            self._auto_enabled = self.auto.status()["enabled"]
            self.auto.stop()

    def stop(self):
        if self.auto:
            self.auto.stop()
