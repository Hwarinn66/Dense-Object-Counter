# Validasi implementasi

Tanggal: **6 Oktober 2026**. Hasil pengujian source code ini: **37 passed**, satu warning deprecation dependency TestClient/AnyIO, tanpa kegagalan pada run terakhir.

## Yang benar-benar dijalankan

Environment pengujian: Linux, Python 3.12, NumPy 2.2.6, OpenCV 4.11.0 (wheel headless 4.11.0.86), FastAPI 0.115.12, Uvicorn 0.34.3, Jinja2 3.1.6, httpx 0.28.1, pytest 8.3.5, PyYAML 6.0.2. Dependensi dasar dipasang dalam direktori pengujian tersendiri; source deliverable tidak membawa environment tersebut. `requirements-base.txt` memakai wheel `opencv-python` versi yang sama untuk instalasi PC umum, bukan memasang dua varian cv2.

| Area | Pengujian dan hasil |
|---|---|
| Kamera | Capture test double gagal pada koneksi pertama, kemudian reconnect; start idempotent; semua read/release milik thread capture; stop me-release; frame snapshot disalin. |
| Frame basi | Frame melewati timeout mengubah status dan tidak bisa dihitung. |
| HTTP camera integration | Server kamera MJPEG **lokal sintetis**, OpenCV FFmpeg asli, FastAPI/Uvicorn asli, HTTP client asli. Live MJPEG dapat dibaca, still snapshot menghasilkan **500** dari 500 lingkaran biru sintetis, resolusi 1350×1100 dipertahankan. |
| Disconnect/reconnect integrasi | Kamera HTTP lokal dibuat offline; dashboard tetap 200, POST count 503, kemudian status kembali connected setelah stream online. Shutdown selesai. |
| Still endpoint | Decode still resolusi lebih tinggi; mismatch aspect memicu fallback/error; ROI still independen; fallback tidak mengembalikan frame basi. |
| API | Dashboard/static/status/count/reset; missing model tidak mematikan dashboard; result file/in-memory dapat dibaca; reset menghapus state tanpa restart kamera. |
| Concurrency | Dua request count dan reset ketika inference berjalan: request kedua mendapat 409, status tetap responsif. |
| Tile coverage | Seluruh piksel covered untuk 4K, ukuran ganjil, gambar kecil, dan edge cases; tidak ada origin tile ganda. |
| Dense merge | **500 objek sintetis terpisah**, detector warna untuk memeriksa geometri crop: raw detections >500 karena overlap, final tepat 500; koordinat pusat seluruh hasil sesuai sumber. Ini bukan tes akurasi YOLO. |
| NMS | Duplikat antar-tile dihapus, objek tetangga dipertahankan, fragment seam dibersihkan secara terbatas. **701** box unik tetap 701, tidak terpotong limit 300/500. |
| ROI | Benda luar crop tidak terdeteksi, offset bbox kembali ke frame asli, kandidat pada tepi dikeluarkan. |
| Output/debug | Nama run unik, IDs berurutan, debug raw/merged/final tersimpan, memory-only image bekerja, exception melepaskan lock. |
| Dataset dan evaluasi | Label hilang ditolak, negative eksplisit sah, class salah ditolak, bucket boundary dan rumus metrik benar. CLI preparation tile dan evaluasi OpenCV dijalankan pada fixture sintetis. |
| YOLO adapter | Kontrak parameter/box diuji dengan model test double; COCO/multi-class/segmentation ditolak. Wheel Ultralytics **8.3.161** berhasil didapat dan parameter relevan diperiksa pada source versinya. |
| Training wrapper | Model test double memverifikasi resolved absolute dataset paths, pretrained/single_cls/max_det, penyalinan best weights, dan backup bobot lama. Tidak menjalankan gradient training. |
| Syntax | Modul Python dikompilasi, help CLI app dijalankan, JavaScript diperiksa dengan `node --check`. |

## Pembaruan mode Baut & Mur — 22 Desember 2026

**61 passed** (Python 3.13, FastAPI 0.115.12, Ultralytics 8.3.161). Tes baru (`tests/test_modes.py`) memeriksa hitungan per jenis, pemetaan class ke kelompok, NMS antar-kelompok, penolakan model milik mode lain, perpindahan mode saat counting berjalan, model yang belum terpasang, dan bahwa training baut & mur tidak menyentuh `models/best.pt`. Halaman pilihan dan dashboard diperiksa di Chromium pada lebar 1366 px dan 390 px. Akurasi pada kamera aslinya belum diuji.

## Yang belum dibuktikan

- Stabilitas HP/IP Webcam, Wi-Fi, dan driver kamera fisik Anda, termasuk sesi berjam-jam, overheating, latency, fokus, dan 4K aktual.
- Training PyTorch/Ultralytics dengan dataset Anda, inference numerik YOLO pada weights sungguhan, GPU/CUDA, throughput dan VRAM target. Paket belum menyertakan dataset nyata atau `best.pt`.
- Akurasi benda nyata 300–500+, semua orientasi, touching/overlap, pencahayaan, serta semua konfigurasi seam/NMS.
- Kalibrasi centimeter ke pixel pada alas Anda. Default ROI hanya contoh geometri 16:9.
- Pengujian Windows/macOS dan inspeksi visual lintas browser. HTML/CSS responsif dan route/render diuji secara programatis.

Karena itu angka 500 dalam tes adalah **fixture sintetis untuk verifikasi perangkat lunak**, bukan klaim bahwa model akan menghitung 500 benda Anda secara akurat. Lakukan fase acceptance di README dan evaluasi test set nyata sebelum penggunaan operasional.

## Reproduksi

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tes HTTP memerlukan kemampuan bind port loopback lokal. `httpx` test menggunakan koneksi loopback langsung, bukan proxy environment. Tes lain menggunakan test double tanpa perangkat eksternal.

Untuk hanya menjalankan kamera/API lebih dahulu:

```bash
python -m pytest -q tests/test_camera.py tests/test_api.py tests/test_http_camera_integration.py
```

Pengujian integrasi tidak menghubungi IP HP Anda. Semua kamera sintetis berhenti dan thread/port dilepas setelah tes.
