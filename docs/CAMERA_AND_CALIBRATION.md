# Kamera dan kalibrasi

## Setup fisik

Alas target **100×100 cm**, ROI efektif **90×90 cm**, margin **5 cm di masing-masing sisi**. Ukur dan tandai dengan penggaris, bukan perkiraan dari preview. Pilih permukaan matte dengan kontras terhadap benda, cahaya difus dari beberapa sisi, dan hindari bayangan tangan/stand yang kuat.

Kamera di tengah alas, sumbu optik tegak lurus permukaan (90°), tinggi awal **130 cm**, stand adjustable **100–160 cm**. Ini titik awal, bukan jaminan seluruh alas tercakup. Gunakan kamera belakang utama **1×**, tanpa digital zoom. Hindari ultrawide 0.5× bila main camera masih mencakup area. Kunci fokus/exposure/white balance jika aplikasi mendukung dan fokus sudah tajam. Pastikan stand aman dan tidak bergetar.

Coverage ditentukan FOV **horizontal dan vertikal**, orientasi sensor, crop video, dan tinggi. Hubungan geometris ideal: `coverage = 2 × height × tan(FOV/2)`. Untuk tinggi 130 cm, lebar 100 cm memerlukan FOV sekitar 42.1° pada sumbu terkait. Ukur coverage nyata di kedua sumbu; crop 16:9 bisa membuat arah vertikal menjadi pembatas. Jaga alas tampil persegi dan ukuran benda serupa di seluruh area. MVP tidak melakukan undistortion/homography otomatis; jika perspektif nyata masih besar, perbaiki pemasangan atau tambahkan kalibrasi optik sebelum memakai koordinat ini.

## HP sebagai IP Webcam

1. Jalankan aplikasi IP Webcam yang menyediakan stream HTTP yang dapat dibaca OpenCV.
2. Pilih main camera 1×, orientasi tetap, resolusi maksimum **yang stabil**. Mulai 1920×1080, coba 3840×2160 bila tersedia.
3. Pastikan HP dan PC satu jaringan. Guest Wi-Fi/client isolation bisa memblokir koneksi antarperangkat.
4. Cek URL video persis yang disediakan aplikasi, misalnya `http://192.168.1.20:8080/video`.
5. Jalankan `python app.py --cam "URL" --detector opencv`.
6. Bandingkan resolusi di `/api/status` dan snapshot tersimpan. Ini ukuran decoded frame aktual, bukan nilai yang diminta.
7. Matikan IP Webcam selama beberapa detik. Dashboard tetap hidup, status menjadi RECONNECTING, hitung otomatis berhenti. Nyalakan lagi; preview dan hitung otomatis kembali tanpa restart aplikasi.

Resolusi URL IP disetel di HP. `CAMERA_WIDTH/HEIGHT/FPS` hanya permintaan ke perangkat USB; driver boleh menolaknya. Frame 4K yang blur/terkompresi berlebihan bisa lebih buruk daripada 1080p tajam. Pastikan HP tidak overheating, aplikasi tidak ditidurkan battery saver, Wi-Fi kuat, dan suplai daya stabil.

Network capture memakai FFmpeg dengan open timeout 5 s dan read timeout 3 s, lalu retry 2 s. Retry 2 s dihitung **setelah** kegagalan/timeout, bukan janji tersambung dalam dua detik. Build OpenCV harus mendukung FFmpeg dan parameter timeout. Proyek tidak diam-diam beralih ke pembukaan network tanpa timeout. Jika backend tidak mendukungnya, periksa `cv2.getBuildInformation()` dan gunakan wheel OpenCV yang sesuai.

USB memakai backend OpenCV sesuai `CAMERA_USB_BACKEND`. Sejumlah driver USB dapat menggantung dalam native `read()`, dan timeout FFmpeg tidak berlaku untuk driver tersebut. Worker me-release capture saat `read()` kembali; aplikasi menghindari concurrent `release()` karena tidak aman. Jika driver macet permanen saat shutdown, proses mungkin perlu dihentikan dan perangkat dipasang ulang. Ini batas backend OS yang harus diuji pada hardware target.

## Kalibrasi ROI

`ROI_X1`, `ROI_Y1`, `ROI_X2`, `ROI_Y2` adalah angka **0..1 pada frame penuh**. Origin di kiri atas. Formula:

```text
ROI_X1 = batas_kiri_pixel / lebar_frame
ROI_Y1 = batas_atas_pixel / tinggi_frame
ROI_X2 = batas_kanan_pixel / lebar_frame
ROI_Y2 = batas_bawah_pixel / tinggi_frame
```

Contoh: video 1920×1080, alas persegi 100 cm terlihat dari `(420,0)` sampai `(1500,1080)`. Margin 5 cm = 54 px. ROI target berada pada `(474,54)` sampai `(1446,1026)`, sehingga config awal:

```python
ROI_X1 = 0.246875
ROI_Y1 = 0.05
ROI_X2 = 0.753125
ROI_Y2 = 0.95
```

Angka tersebut **contoh setup ideal 16:9**, bukan kalibrasi otomatis. Jika alas tidak tepat mengisi tinggi frame, ubah ke koordinat hasil pengukuran sendiri. `PHYSICAL_TRAY_CM` dan `EFFECTIVE_AREA_CM` adalah metadata target; tidak mengubah centimeter menjadi pixel secara otomatis. Nilai default `ROI_CALIBRATED=False` menampilkan peringatan.

Prosedur:

1. Letakkan tanda empat sudut area fisik 90×90 cm.
2. Ambil snapshot dan buka gambar penuh; baca koordinat tanda pada editor gambar.
3. Hitung fraksi, edit `config.py` di dalam `Settings`, restart aplikasi.
4. Pastikan garis preview berimpit dengan tanda dan ROI berbentuk persegi di alas.
5. Uji benda di dalam, di luar, dan melintasi batas.
6. Setelah benar pada resolusi/orientasi kamera yang dipakai, set `ROI_CALIBRATED=True`.

Default kebijakan batas: box yang menyentuh tepi ROI dalam toleransi `ROI_EDGE_MARGIN_PX=2` dikeluarkan. Operator harus memindahkan semua benda sepenuhnya ke dalam garis. Sistem tidak melihat piksel luar ROI; ia tidak bisa membuktikan posisi lengkap benda yang terpotong tetapi diprediksi model sebagai box di bagian dalam. Jangan gunakan objek di atas garis sebagai kasus counting operasional. `EXCLUDE_ROI_EDGE_OBJECTS=False` hanya untuk eksperimen; fragmen benda luar dapat ikut dihitung jika terlihat di crop.

## Still image resolusi tinggi (opsional)

Default `SNAPSHOT_URL=None` memakai `latest_frame.copy()` tanpa resize. Jika aplikasi HP mendukung endpoint still terpisah, isi **URL yang sudah diverifikasi**:

```python
SNAPSHOT_URL = "http://IP_HP:PORT/ENDPOINT_YANG_BENAR"
SNAPSHOT_ROI = None
```

Atau `python app.py --cam URL --snapshot-url URL_STILL`. Endpoint hanya dipanggil ketika hitungan berjalan. Timeout/invalid image/ukuran file lebih dari 32 MiB akan fallback ke frame terbaru jika `SNAPSHOT_FALLBACK_TO_STREAM=True`; sumber serta warning tampil di hasil. Set False jika hasil harus selalu still berkualitas tinggi.

Pastikan framing dan orientasi still **sama** dengan video. Resolusi lebih besar tidak berarti framing sama. Bila aspect ratio berbeda >2%, ROI video tidak dipakai otomatis: konfigurasi `SNAPSHOT_ROI=(x1,y1,x2,y2)` untuk still, atau snapshot fallback. Bila aspect ratio sama namun sensor crop berbeda, aplikasi tidak dapat mengenalinya otomatis—kalibrasikan tetap secara manual. Preview menampilkan ROI video, hasil still memakai ROI still; periksa keduanya pada tanda fisik yang sama.

Timestamp frame di backend adalah waktu frame diterima, bukan waktu exposure HP. Buffer internal aplikasi kamera/FFmpeg dapat menambah latency; `CAP_PROP_BUFFERSIZE=1` bersifat best effort. Uji latensi dengan benda bergerak, tunggu benda diam, dan periksa snapshot. Preview yang tampak hidup tidak menjamin latensi nol.

## Kalibrasi detection

Ubah **satu parameter sekali**, gunakan validation set yang sama, kemudian bandingkan MAE count dan hasil visual. Jangan memilih parameter berdasarkan test set final.

| Parameter | Awal | Efek dan cara menyetel |
|---|---:|---|
| `CONF_THRESHOLD` | 0.40 | Terlalu tinggi → miss; terlalu rendah → noise/false positive. Coba 0.25/0.35/0.40/0.50 pada validation. |
| `YOLO_IOU_THRESHOLD` | 0.60 | NMS di tiap tile. Naikkan jika box dua benda berdekatan terhapus; cek duplicate. |
| `NMS_IOU_THRESHOLD` | 0.50 | NMS setelah semua box ke koordinat ROI. Turunkan dapat membuang duplicate namun menghapus dua benda overlap. |
| `TILE_SIZE` | 1024 | Resolusi crop native. Coba 768/1024/1280 sesuai ukuran piksel benda dan VRAM. |
| `YOLO_IMAGE_SIZE` | 1024 | Letterbox input model; samakan dengan tile agar detail tidak tereduksi. Harus kelipatan 32. |
| `TILE_OVERLAP` | 0.15 | Lebar overlap harus cukup untuk objek terpanjang + konteks. Naikkan ke 0.20–0.30 jika seam sering memotong. |
| `SEAM_IOS_THRESHOLD` | 0.85 | Suppress fragment yang sebagian besar berada di box lain, hanya antar-tile dan kandidat seam. `None` mematikannya. |
| `MAX_DETECTIONS_PER_TILE` | 2000 | Jangan di bawah jumlah nyata per tile. Jika batas tercapai ada warning; turunkan ukuran tile atau naikkan batas. |
| `ROI_EDGE_MARGIN_PX` | 2 | Guard pada batas luar ROI; bukan margin fisik 5 cm. |
| `PREVIEW_MAX_WIDTH` | 1280 | Menurunkan beban preview; tidak memengaruhi snapshot/inference. |

Jangan set `TILE_SIZE=2048` dengan `YOLO_IMAGE_SIZE=640` lalu mengira resolusi dipertahankan. Jika ROI 972 px dari video 1080p, satu tile dapat mencakup seluruh ROI; ini normal. ROI yang sama pada 4K sekitar 1944 px memerlukan beberapa tile. Jumlah tile tidak harus 3×3.

Global merge memakai NMS IoU ditambah heuristic fragment seam. **Tidak ada metode bbox yang menjamin nol duplikat pada semua overlap.** Coba objek tepat di setiap seam dan perpotongan empat tile, geser kelompok beberapa piksel, ulangi counting. Jika hasil berubah saat benda yang sama hanya digeser, simpan debug lalu evaluasi overlap, kualitas box, dan data training.

## OpenCV baseline

Default HSV biru: `(90,60,40)` hingga `(135,255,255)` dengan H OpenCV 0..179. Sesuaikan rentang dengan warna benda; warna merah yang melintasi H=0 memerlukan dua rentang/mask tambahan bila Anda memilih baseline untuk merah. Set `MORPH_ITERATIONS=0` untuk mematikan opening, dan `CONTOUR_MIN_AREA/MAX_AREA` sesuai piksel objek. Parameter area berubah ketika resolusi berubah.

Baseline berjalan pada satu crop ROI; sengaja tidak di-tile agar contour tidak terpecah di seam. Nilai confidence 1.0 hanya placeholder, bukan probabilitas. Dua benda bersentuhan dapat menjadi satu contour. Lubang tidak dihitung sebagai object terpisah karena `RETR_EXTERNAL`. Gunakan YOLO untuk penggunaan rapat yang sebenarnya.

## Debug dan troubleshooting

```bash
python app.py --cam "URL" --debug
```

Per run tersimpan `debug/<timestamp_uuid>/original.jpg`, `roi.png`, `tile_*.jpg`, `tiles.json`, `raw_detections.json`, `merged_detections.json`, `annotated.jpg`, `final_result.json`. Koordinat raw/merged adalah **ROI**; final adalah **frame penuh**. Gunakan informasi ini untuk membedakan miss YOLO, salah offset, suppression berlebihan, dan kesalahan ROI.

Production: `DEBUG=False`; `SAVE_ORIGINAL/SAVE_RESULT` tetap dapat dipilih. Penyimpanan tidak memiliki auto-delete atau quota MVP. Monitor kapasitas disk, arsipkan/hapus hasil lama secara manual. RESET tidak menghapus berkas.

| Gejala | Periksa |
|---|---|
| Kamera terus RECONNECTING | IP/port/endpoint, server HP hidup, isolasi Wi-Fi, firewall, FFmpeg, URL dapat dibuka dari PC. |
| Preview freeze, tidak menghitung | Frame melewati `CAMERA_STALE_SECONDS`, stream macet, aplikasi HP tidur. |
| Tidak menghitung meski Connected | Detector belum loaded; pasang `models/best.pt`, restart, atau gunakan `--detector opencv` untuk fase kamera. |
| Hitungan nol baseline | Rentang HSV default biru, ROI/area contour, pencahayaan. |
| Hitungan mendekati batas tertentu | `max_det`, ukuran tile, dense validation, anotasi label. |
| Duplicate hanya dekat seam | Overlap terlalu kecil, box fragment, IoU/IoS, model belum belajar crop parsial. |
| Dua benda jadi satu YOLO | Kualitas/kelengkapan annotation, data touching/overlap, resolusi piksel, NMS terlalu agresif. |
| CUDA out of memory | Kurangi batch training, gunakan model lebih kecil, tile/imgsz lebih kecil atau CPU. |
| Error OpenCV di Linux | Sistem mungkin perlu libGL/libglib; gunakan varian headless dalam environment terpisah jika tidak membutuhkan GUI. Jangan memasang dua varian cv2 bersamaan. |
| Error saat menulis hasil | Ruang disk, izin folder output/debug; API mengembalikan 500 dan log terminal mencatat detail. |

Model/GPU bisa lambat; jangan mengirim request berulang. Tidak ada inference real time atau tracking. Jika tab tertutup saat menghitung, job server yang sudah mulai dapat tetap selesai; buka dashboard untuk hasil terakhir.
