# Arsitektur dan API

## Kepemilikan dan alur

`CameraManager` adalah satu-satunya pemilik akses `cv2.VideoCapture`. Background thread membuka, membaca, dan me-release capture. Frame terbaru berukuran asli disalin di bawah lock; preview JPEG diperkecil/di-encode sekali pada frekuensi terbatas lalu digunakan bersama semua browser. Detector dan stream HTTP tidak membuka kamera kedua.

GET preview/status tidak memanggil model. Counting dipicu oleh `AutoCounter` (`counting/auto_trigger.py`) di background thread sendiri setelah isi ROI diam selama `AUTO_STILL_SECONDS`, sehingga event loop tetap dapat melayani MJPEG/status saat inference berjalan. Tidak ada endpoint hitung manual. Lock `ObjectCounter` menolak RESET selama counting dengan HTTP 409. Instance YOLO tidak dipanggil konkuren oleh endpoint lain.

Satu proses server berarti satu camera manager, satu detector, satu result state. API tidak menyediakan sesi pengguna. RESET di satu tab mereset hasil aktif di tab lain pada polling berikutnya. Berkas historis tetap ada. Ketika proses direstart, latest result dalam memori kosong, tetapi arsip output tidak dihapus.

## Kontrak detector

```python
class BaseDetector(ABC):
    def detect(self, image: np.ndarray) -> list[Detection]:
        ...

Detection(
    bbox=(x1, y1, x2, y2),  # pixel, xyxy, half-open
    confidence=0.94,
    class_id=0,             # indeks kelompok hasil di CountMode.groups
    tile_id=-1,
    seam_clipped=False,
)
```

Kedua adapter mengembalikan format yang sama. Metadata tile diisi wrapper. Counter menambahkan ID setelah suppression lalu menghasilkan count/detections/annotated image. Annotation tidak dibuat per tile di adapter, karena ID/count final belum diketahui di sana.

FastAPI bergantung pada factory dan counter, bukan mengimpor YOLO langsung. Missing weights tidak menutup dashboard. Runtime adapter mencocokkan nama class model dengan mode yang dipilih (`object` untuk DOP; `baut`/`baut_socket`/`grub_screw` dan `mur` untuk Baut & Mur) dan memerlukan task `detect`. Model COCO, atau model milik mode lain, ditolak.

## Mode hitung

`counting/modes.py` mendefinisikan `CountMode`: kelompok hasil, class model yang masuk ke tiap kelompok, dan setting `config.py` yang diganti saat mode aktif. `CountingSession` memegang satu mode aktif. Saat pindah mode, counter dan auto-trigger lama dihentikan lalu dibuat baru; model yang sudah dimuat disimpan di memori.

Suppression berjalan **per kelompok**: mur yang menempel di baut tidak menghapus bautnya. Dua kelompok berbeda hanya digabung jika kotaknya hampir sama (`CROSS_GROUP_IOU_THRESHOLD=0.70`), yaitu satu benda yang terbaca dua kali. Mode Baut & Mur punya batas sendiri (`BAUT_MUR_CONF_THRESHOLD` dan `BAUT_MUR_NMS_IOU_THRESHOLD`, keduanya 0.50). Dua baut bersilangan di dataset bisa mencapai IoU 0.61, tetapi NMS 0.65 pada foto validasi justru menambah hitungan ganda.

## ROI dan transform koordinat

1. Ambil snapshot asli `H×W`.
2. Konversi ROI normalized menjadi piksel. Left/top dibulatkan ke dalam dengan ceil, right/bottom dengan floor.
3. Crop `frame[ry1:ry2, rx1:rx2]`; tidak mengirim bagian luar ROI ke model.
4. Potong tile dalam koordinat ROI.
5. YOLO mengembalikan box dalam koordinat input tile. Ultralytics sudah mengembalikan ukuran pixel gambar input, sehingga jangan mengoreksi letterbox dua kali.
6. Untuk tile origin `(tx,ty)`, bbox ROI = bbox tile + `(tx,ty,tx,ty)`.
7. Global suppression dilakukan pada koordinat ROI.
8. Terapkan aturan external ROI edge. Urutkan box final berdasarkan pusat y lalu x, lalu beri ID 1..N.
9. Bbox frame penuh = bbox ROI + `(rx1,ry1,rx1,ry1)`.

Annotated result selalu frame lengkap dengan overlay ROI dan box ID. ID merupakan nomor pada snapshot itu, **bukan ID tracking**, dan bisa berubah pada snapshot berikutnya. Warna dan ukuran label ada di `config.py`.

## Tiling dan suppression

Tile dibuat untuk menutupi semua piksel ROI. Tile pada tepi gambar bergeser ke dalam agar tidak membentuk strip kecil. Jarak start didistribusikan merata, sehingga overlap aktual dapat lebih besar dari minimum yang diminta. Gambar kecil cukup satu tile. Tidak ada downscale ROI penuh sebelum tiling. Set `YOLO_IMAGE_SIZE` sesuai `TILE_SIZE`; model tetap melakukan letterbox internal.

NMS global memprioritaskan box yang tidak terpotong seam, lalu confidence. Dua kandidat dengan IoU ≥ threshold dihapus satu, tanpa batas total 300/500. Fragmen seam yang kecil bisa memiliki IoU rendah terhadap box lengkap; tambahan IoS (intersection dibagi area box lebih kecil) hanya diterapkan jika kandidat berasal dari tile berbeda dan setidaknya satu menyentuh seam internal. Deteksi di batas luar ROI ditangani terpisah.

IoS tidak diterapkan universal: dua benda yang overlap sungguhan bisa memiliki containment besar. NMS/IoS tetap heuristic; pengujian seam nyata wajib. Jika perlu, matikan IoS (`None`) dan bandingkan val set. Merge complexity NMS worst-case O(N²); ratusan hingga beberapa ribu kandidat masih target MVP, bukan jutaan kandidat.

## Endpoint

### GET `/`

HTML dashboard Jinja2. Semua CSS/JS lokal, tanpa React/Vue/CDN.

### GET `/video_feed`

`multipart/x-mixed-replace; boundary=frame`, setiap part JPEG. Placeholder ditampilkan saat tidak ada frame segar. Satu encoder preview dipakai bersama semua client. Capture tetap menerima full-resolution frame.

### GET `/api/status`

Contoh struktur (angka ilustrasi, bukan pengukuran):

```json
{
  "status": "ready",
  "camera_connected": true,
  "camera_state": "connected",
  "camera_resolution": {"width": 1920, "height": 1080},
  "frame_age_seconds": 0.08,
  "camera_error": null,
  "mode": "baut_mur",
  "mode_loading": null,
  "modes": [{"key": "baut_mur", "label": "Hitung Baut & Mur", "model_ready": true, "groups": [{"key": "baut", "label": "Baut", "color": "#ff8a5c"}]}],
  "detector_loaded": true,
  "detector": "YOLO",
  "detector_error": null,
  "processing": false,
  "roi_calibrated": true,
  "tiled_inference": true,
  "last_result": null
}
```

`camera_state`: `connected`, `reconnecting`, `disconnected`; frontend menampilkan uppercase. State connected hanya jika frame terbaru belum basi. `camera_resolution` saat disconnect dapat tetap menunjukkan resolusi terakhir; bukan bukti kamera aktif. `status`: `ready`, `processing`, `camera_unavailable`, `detector_unavailable`, atau `choose_mode` (belum ada mode dipilih; `mode` bernilai null). `last_result` berisi ringkasan terbaru tanpa array semua boxes agar polling ringan.

### POST `/api/mode/{dop|baut_mur}`

Memilih mode dan memuat modelnya bila perlu. Jawaban 200 juga diberikan jika model gagal dimuat: `detector_loaded=false` dan `detector_error` berisi sebabnya, dashboard tetap hidup. Hasil mode sebelumnya dihapus dari dashboard; pilihan AUTO on/off dipertahankan.

### Hitung otomatis dan POST `/api/auto/{on|off}`

Tidak ada endpoint hitung manual. `AutoCounter` membandingkan frame preview di dalam ROI beberapa kali per detik (`AUTO_SAMPLE_FPS`); setelah tidak ada gerakan selama `AUTO_STILL_SECONDS`, ia menghitung satu kali lalu menunggu susunan berubah (atau RESET) sebelum menghitung lagi. Field `auto` di `/api/status` berisi `enabled`, `state` (`settling`, `moving`, `counting`, `waiting_motion`, `camera_unavailable`, `off`), `still_seconds`, dan `error`. `POST /api/auto/off` menjeda dan `POST /api/auto/on` melanjutkan; 503 jika detector belum tersedia.

Setiap hitungan mengambil snapshot pada server, crop, detect, merge, filter, annotate, simpan. Hasilnya tersedia sebagai `last_result` di `/api/status` (tanpa array `detections`) dan lengkap di JSON metadata output:

```json
{
  "success": true,
  "result_id": "timestamp_utc_uuid",
  "mode": "baut_mur",
  "count": 327,
  "groups": [{"key": "baut", "label": "Baut", "color": "#ff8a5c", "count": 200}, {"key": "mur", "label": "Mur", "color": "#5cb8ff", "count": 127}],
  "unit": "PCS",
  "processing_time": 2.31,
  "image_url": "/output/result_timestamp_utc_uuid.jpg",
  "original_url": "/output/original_timestamp_utc_uuid.jpg",
  "snapshot_source": "video_stream",
  "image_resolution": {"width": 3840, "height": 2160},
  "roi": [948, 108, 2892, 2052],
  "tile_count": 9,
  "raw_detection_count": 400,
  "excluded_roi_edge_count": 0,
  "detections": [{"id": 1, "class_id": 0, "group": "baut", "label": "B1", "bbox": [1020, 150, 1060, 195], "confidence": 0.94}],
  "warnings": [],
  "timings": {"snapshot": 0.01, "inference": 2.0, "merge": 0.03, "other": 0.27, "total": 2.31}
}
```

Contoh di atas menyingkat array detections dan memakai angka ilustrasi; hasil asli berisi semua instance. `count` adalah total semua kelompok dan selalu integer, termasuk nol yang sah. Jika `SAVE_RESULT=False`, `image_url` mengarah `/api/result_image/<id>` yang melayani JPEG di memori hingga hasil diganti/reset. Jika `SAVE_ORIGINAL=False`, `original_url=null`.

Semua waktu menggunakan `time.perf_counter()` dalam detik. Snapshot mencakup fetch/copy; inference menjumlahkan waktu `detect()` per tile; merge mencakup global NMS. `other` mencakup crop, tile transform/filter, annotation, encode, dan image/debug writes. Total diukur sebelum penulisan JSON metadata/serialisasi HTTP agar nilai total bisa ditulis ke laporan yang sama. Tidak mencakup latency browser/network setelah response. Detail ini sama untuk semua hasil.

Error:

| HTTP | Kondisi |
|---|---|
| 404 | `/api/mode/...` dengan mode yang tidak dikenal. |
| 409 | RESET atau pindah mode ditolak selama counting berjalan, atau mode lain sedang dimuat. |
| 503 | `/api/auto/...` dipanggil saat mode belum dipilih atau detector belum tersedia. |

Error HTTP memiliki `{ "success": false, "detail": "..." }`. Kegagalan hitung otomatis (kamera tidak siap, inference/penyimpanan gagal) dicatat di log terminal dan muncul di `auto.error`; hitungan dicoba lagi setelah jeda diam berikutnya. Lock selalu dilepas setelah exception. Hasil lama tetap ada jika job baru gagal; dashboard tidak menggantinya dengan angka nol palsu.

### POST `/api/reset`

Tanpa body. `{ "success": true, "count": null }`. Hasil aktif dihapus, kamera/model tidak restart, file output historis tidak dihapus.

### GET `/output/<filename>` dan `/api/result_image/<id>`

Berkas hasil/original atau JPEG terakhir di memori. Memori hanya menyimpan satu hasil. Debug folder tidak di-mount sebagai static endpoint. Output directory hanya untuk artefak proyek ini, jangan menaruh file lain yang tidak hendak dilayani web di situ.

## Peralihan sumber kamera

`--cam` menerima angka string → integer webcam index, selain itu URL/path OpenCV. Detection menerima array BGR, tidak mengetahui apakah sumbernya HP atau USB. Untuk industrial camera yang memiliki SDK sendiri, implementasikan adapter dengan `start`, `stop`, `status`, `get_preview`, dan `take_snapshot` yang mengembalikan `Snapshot(image_bgr, source, warnings)`; inject ke `create_app`. SDK vendor belum disertakan, tetapi counter/detector tidak perlu diubah. Terapkan sumber/framing ROI yang konsisten.

Tidak ada login, database kompleks, cloud hosting, Docker, Kubernetes, ESP32, servo, MQTT, Blynk, tracking kontinu, atau crossing line. Penyimpanan dan state sengaja sederhana untuk workstation lokal.
