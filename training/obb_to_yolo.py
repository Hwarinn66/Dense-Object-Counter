"""Ubah label YOLO OBB (class x1 y1 x2 y2 x3 y3 x4 y4) menjadi box biasa (class cx cy w h).

Setiap box miring diganti dengan kotak tegak terkecil yang membungkus keempat sudutnya.
Baris yang sudah 5 kolom dibiarkan apa adanya. Semua class dipaksa menjadi 0 (object).

Pemakaian:
    python obb_to_yolo.py <folder_labels_obb> <folder_output>
Contoh:
    python obb_to_yolo.py "task_xxx/labels/train" "dense-object-counter/dataset/labels/train"
"""
import sys
from pathlib import Path


def convert_line(line):
    parts = line.split()
    if not parts:
        return None
    values = [float(v) for v in parts[1:]]
    if len(values) == 4:  # sudah format cx cy w h
        cx, cy, w, h = values
    elif len(values) == 8:  # 4 titik sudut
        xs, ys = values[0::2], values[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        raise ValueError(f"Jumlah kolom tidak dikenal ({len(parts)}): {line}")
    clip = lambda v: min(max(v, 0.0), 1.0)
    return f"0 {clip(cx):.6f} {clip(cy):.6f} {clip(w):.6f} {clip(h):.6f}"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob("*.txt"))
    if not files:
        sys.exit(f"Tidak ada file .txt di {source}")
    total = 0
    for file in files:
        lines = [convert_line(l) for l in file.read_text(encoding="utf-8").splitlines()]
        lines = [l for l in lines if l]
        (target / file.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        total += len(lines)
        print(f"{file.name}: {len(lines)} box")
    print(f"Selesai: {len(files)} file, {total} box -> {target}")


if __name__ == "__main__":
    main()
