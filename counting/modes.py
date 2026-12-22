"""Pilihan mode hitung: DOP (satu jenis) atau baut & mur (dua jenis).

Setiap mode memakai modelnya sendiri. `classes` adalah nama class di dalam model
yang dijumlahkan ke satu kelompok hasil, misalnya baut_socket dan grub_screw
keduanya dihitung sebagai "Baut".
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CountGroup:
    key: str
    label: str
    classes: tuple[str, ...]
    color: str          # "#rrggbb", dipakai di gambar hasil dan dashboard
    prefix: str = ""    # awalan nomor pada gambar hasil, misalnya B12

    @property
    def bgr(self):
        red, green, blue = (int(self.color[i:i+2], 16) for i in (1, 3, 5))
        return blue, green, red


@dataclass(frozen=True)
class CountMode:
    key: str
    label: str
    description: str
    groups: tuple[CountGroup, ...]
    # Nama setting di config.py -> setting pengganti yang dipakai saat mode ini aktif.
    overrides: tuple[tuple[str, str], ...] = ()
    detector: str | None = None   # None = ikuti --detector

    def class_groups(self):
        """Nama class model -> indeks kelompok hasil."""
        return {name: index for index, group in enumerate(self.groups) for name in group.classes}

    def configure(self, cfg):
        changes = {target: getattr(cfg, source) for target, source in self.overrides}
        if self.detector:
            changes["DETECTOR"] = self.detector
        return replace(cfg, **changes)


DOP = CountMode(
    key="dop", label="Hitung DOP", description="Menghitung jumlah DOP di dalam area counting.",
    groups=(CountGroup("dop", "DOP", ("object",), "#82e13c"),))

BAUT_MUR = CountMode(
    key="baut_mur", label="Hitung Baut & Mur",
    description="Menghitung baut dan mur sekaligus, jumlahnya ditampilkan terpisah.",
    groups=(CountGroup("baut", "Baut", ("baut", "baut_socket", "grub_screw"), "#ff8a5c", "B"),
            CountGroup("mur", "Mur", ("mur",), "#5cb8ff", "M")),
    overrides=(("MODEL_PATH", "BAUT_MUR_MODEL_PATH"),
               ("CONF_THRESHOLD", "BAUT_MUR_CONF_THRESHOLD"),
               ("YOLO_IOU_THRESHOLD", "BAUT_MUR_NMS_IOU_THRESHOLD"),
               ("NMS_IOU_THRESHOLD", "BAUT_MUR_NMS_IOU_THRESHOLD")),
    detector="yolo")   # baseline warna OpenCV tidak bisa membedakan baut dan mur

MODES = {mode.key: mode for mode in (DOP, BAUT_MUR)}
