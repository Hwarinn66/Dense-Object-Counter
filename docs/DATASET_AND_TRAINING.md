# Dataset, training, dan evaluasi counting

## 1. Kumpulkan kondisi yang representatif

Semua orientasi termasuk satu class **`object`**: sisi rongga, lubang, samping, berdiri, rebah, miring, berputar. Jangan membuat class per orientasi. Gunakan kamera, tinggi, alas, framing/ROI, resolusi, dan pencahayaan mendekati setup akhir.

Ambil foto kondisi **0, 1, 5, 10, 20, 50, 100, 150, 200, 300, 500+** sesuai kapasitas fisik alas. Angka-angka itu target variasi, bukan pembatas aplikasi. Dataset tanpa contoh padat tidak membuktikan kemampuan 300–500 benda.

Variasikan: posisi seluruh alas (tengah/sudut/pinggir), rotasi, semua tampilan benda, benda terpisah, saling bersentuhan, cluster rapat, overlap ringan, perubahan pencahayaan yang realistis, bayangan, frame kosong, dan benda pengganggu yang mungkin muncul. Jaga satu lapisan sebisa mungkin. Jangan menambahkan benda sepenuhnya tertutup ke label visual dengan menebak letaknya.

Ambil beberapa sesi berbeda dengan menyebarkan ulang benda, bukan ratusan frame berturut-turut dari susunan identik. Uji juga resolusi 1080p bila itu fallback operasional; tidak cukup hanya menguji 4K. Jumlah foto yang diperlukan bergantung variasi bentuk/kondisi; mulai dengan pilot teranotasi, lihat error per kepadatan, lalu tambah data pada kegagalan yang nyata.

Snapshot original dari dashboard tersimpan jika `SAVE_ORIGINAL=True`. Gunakan ini untuk pengumpulan awal. Data train dapat berupa frame penuh; inference runtime tetap crop ROI. Jika sudah memotong gambar ke ROI sebelum annotation, jangan menerapkan ROI yang sama untuk kedua kalinya saat evaluasi: gunakan `--scope full` pada dataset yang memang sudah dicrop.

## 2. Anotasi instance

Setiap benda fisik yang terlihat mempunyai **box sendiri**, sekalipun bersentuhan. Gambar dengan 147 benda terlihat idealnya memiliki 147 baris label. Periksa jumlah label terhadap hitungan manual. Label tidak boleh berupa satu box yang membungkus satu kelompok.

Box harus konsisten dan rapat mengelilingi instance. Untuk overlap ringan, tentukan pedoman annotation yang konsisten tentang extent benda yang masih dapat diketahui; jangan berganti-ganti antara box seluruh cluster dan satu object. Tandai kasus terlalu ambigu untuk ditinjau/difoto ulang. Benda tersembunyi total tidak dapat dipelajari sebagai deteksi yang pasti dari snapshot ini.

Format YOLO detection, satu baris per object:

```text
0 center_x center_y width height
```

Semua koordinat dinormalisasi terhadap ukuran **gambar yang dianotasi**, di rentang 0..1. Contoh valid:

```text
0 0.500000 0.400000 0.040000 0.060000
0 0.700000 0.600000 0.045000 0.055000
```

Gambar `tray_001.jpg` punya label `tray_001.txt` dengan nama relatif sama. Negative yang sah harus mempunyai **file `.txt` kosong**. Script sengaja menolak label hilang agar foto belum dianotasi tidak dianggap memiliki GT nol. Validator juga menolak class selain 0, format segmentation polygon, koordinat nonfinite, lebar/tinggi nol, dan box keluar frame.

Contoh struktur nyata:

```text
dataset/images/train/session01_001.jpg
dataset/labels/train/session01_001.txt
dataset/images/val/session08_001.jpg
dataset/labels/val/session08_001.txt
dataset/images/test/session10_001.jpg
dataset/labels/test/session10_001.txt
```

Subfolder per sesi juga didukung. Hindari dua file gambar dengan stem sama tetapi ekstensi berbeda dalam direktori yang sama, karena label `.txt` akan bertabrakan.

## 3. Split sebelum tile

Target awal **80% train / 10% val / 10% test**. Bagi menurut **sesi/susunan fisik**, bukan random individual video frame. Seluruh foto hampir identik dari susunan sama harus masuk split yang sama. Usahakan tiap split memiliki variasi kepadatan dan orientasi. Buat test benar-benar independen dengan sesi baru dan hitungan manual.

Tile berasal dari satu gambar, sehingga **jangan** membuat tile lalu membagi tile acak ke train/val/test. Itu membocorkan object dan latar yang hampir identik. Script `prepare_tiles.py` mempertahankan split asal dan tidak memecah test image.

`training/dataset.yaml` menggunakan `path: ../dataset`, relatif terhadap file YAML dalam script proyek ini. `train.py` membuat copy YAML dengan path absolut untuk Ultralytics agar tidak bergantung pada aturan current directory/datasets_dir library. MVP menerima folder images per split; belum menerima format list gambar `.txt` atau list beberapa direktori.

## 4. Training dasar

Instal `requirements.txt`. Gunakan GPU jika ada; pilih build PyTorch yang sesuai hardware dari dokumentasi resmi PyTorch bila perlu. Tidak ada model yang ditraining otomatis saat menjalankan dashboard.

```bash
python training/train.py
```

Default dari `config.py`: pretrained `yolo11n.pt`, `IMAGE_SIZE=1024`, `BATCH_SIZE=4`, `EPOCHS=100`, `TRAIN_WORKERS=0`, seed 42. Library mengunduh pretrained weights pada pemakaian pertama bila belum ada. Perlu koneksi internet untuk unduhan tersebut; setelah weights/dependensi tersedia, inference berjalan lokal.

Contoh override:

```bash
python training/train.py --model yolo11s.pt --imgsz 1024 --batch 4 --epochs 150 --device 0
```

CPU:

```bash
python training/train.py --device cpu --batch 2
```

Model `.yaml` ditolak agar tidak tidak sengaja training dari nol. Class dataset harus cocok dengan salah satu mode hitung: `{0: object}` untuk DOP, atau `{0: baut, 1: mur}` untuk Baut & Mur; adapter runtime juga menolak model dengan class lain (misalnya pretrained COCO). Checkpoint hasil training disimpan di folder unik `runs/train_<id>/fit/weights/`. Script menyalin best weights ke `models/best.pt` (DOP) atau `models/baut_mur.pt` (Baut & Mur); jika sudah ada, versi sebelumnya dibackup ke `<nama>_backup_<id>.pt`. Tujuan ditentukan dari class dataset, jadi training baut & mur tidak bisa menimpa model DOP.

### Baut & Mur

Letakkan dataset di `dataset_baut_mur/images/{train,val}` dan `dataset_baut_mur/labels/{train,val}`, lalu:

```bash
python training/train.py --mode baut_mur
python training/evaluate_counting.py --data training/dataset_baut_mur.yaml --split val --scope full
```

Evaluasi melaporkan selisih Baut dan Mur terpisah. Baut yang terbaca sebagai mur tetap dinilai salah walaupun totalnya benar. Bagi train/val **per foto**, dan tambahkan foto dari kamera serta tinggi yang sebenarnya dipakai.

Jika out of memory, turunkan batch terlebih dahulu. Jika object kecil, jangan sembarang menurunkan imgsz; gunakan tile training dan ukuran model yang sesuai. Menaikkan epoch tanpa menambah variasi data dapat menyebabkan overfit.

## 5. Training dengan skala tile (disarankan untuk data padat)

Training pada full 4K yang diresize ke 1024 berbeda skala object-nya dari inference tile 1024. Buat versi tile train/val agar model melihat ukuran piksel object yang mendekati deployment:

```bash
python training/prepare_tiles.py --tile-size 1024 --overlap 0.15
python training/train.py --data dataset_tiles/dataset.yaml --imgsz 1024
```

Script menulis `dataset_tiles/images/{train,val}`, labels hasil transform/clipping, `dataset.yaml`, dan `manifest.yaml`. Test merujuk **gambar original**, agar count dinilai setelah merge tile. Path output harus belum ada untuk mencegah campuran dua dataset/konfigurasi. Pilih direktori lain dengan `--output dataset_tiles_v2` untuk eksperimen baru.

Secara default semua fragment label yang terlihat dan minimal 1 pixel dipertahankan (`TRAIN_TILE_MIN_VISIBLE=0.0`). Ini mengajarkan model partial views yang akan ditemukan di seam. Tinjau annotation tile secara visual; fragment yang tak bisa dikenali dapat membuat training sulit. Jika memilih `--min-visible 0.5`, sebuah tile dengan object terpotong di bawah 50% akan **dilewati sepenuhnya**, bukan menghapus box sambil membiarkan fragment dianggap background. Di scene padat opsi tersebut dapat membuang banyak tile. Catat jumlah written/skipped dan tinjau distribusi data.

Jangan menilai count satu gambar original dengan menjumlahkan jumlah label atau prediksi semua tile training. Object overlap memang muncul di beberapa tile. Pipeline runtime melakukan global duplicate suppression setelah transform koordinat.

## 6. Inference

```bash
python app.py --cam "http://192.168.1.20:8080/video" --model models/best.pt
```

ROI asli → tile 1024 native → model imgsz 1024 → bbox tile ke bbox ROI → global suppression → filter batas ROI → bbox frame penuh → ID 1..N → hasil. `count = len(final_detections)`; tidak ada pengalian/perkiraan berdasarkan area blob.

Tuning `CONF_THRESHOLD`, NMS, dan overlap dilakukan pada **val**, bukan test. Setelah memilih model/parameter, bekukan konfigurasi untuk evaluasi test final.

## 7. Evaluasi jumlah

```bash
python training/evaluate_counting.py --split val
python training/evaluate_counting.py --split test
```

Perintah default membaca test **original** di `training/dataset.yaml`, lalu menjalankan ROI, tiled inference, merge, dan aturan batas yang sama dengan dashboard. GT diambil dari label original yang berada dalam ROI sesuai aturan batas, sehingga jumlah yang dibandingkan memiliki cakupan sama. Jika still memakai ROI terpisah:

```bash
python training/evaluate_counting.py --split test --roi-source still_endpoint
```

Seluruh gambar dalam satu evaluasi harus berasal dari framing yang cocok dengan konfigurasi. Buat evaluasi terpisah untuk framing/resolusi/aspect berbeda jika normalized ROI-nya tidak sama.

Evaluasi full frame (diagnostik, atau dataset sudah dicrop ke ROI):

```bash
python training/evaluate_counting.py --split test --scope full
```

Mode full mematikan crop dan filter batas ROI. Jangan membandingkannya langsung dengan counting produksi ROI jika gambar mengandung benda luar ROI. Untuk baseline:

```bash
python training/evaluate_counting.py --split test --detector opencv
```

Output dalam `runs/evaluation_<id>/`:

- `per_image.csv`: image, GT, prediction, signed error, absolute error, density, waktu inference/merge.
- `summary.json`: scope, config lengkap, detector, overall, dan `by_density`.

Definisi:

```text
Count Error = Prediction - Ground Truth
Absolute Count Error = abs(Prediction - Ground Truth)
Mean Absolute Count Error = sum(Absolute Count Error) / jumlah_gambar
Exact Count Accuracy = jumlah_gambar_dengan_error_0 / jumlah_gambar
Mean Signed Error = sum(Count Error) / jumlah_gambar
```

`Exact Count Accuracy` disimpan sebagai rasio 0..1 (kalikan 100 untuk persen). Contoh GT 208 dan prediksi 205 memberi error -3 dan absolute error 3. Prediksi nol pada GT nol adalah exact count yang benar, tetapi negative dilaporkan terpisah agar banyak frame kosong tidak menutupi kegagalan scene padat.

Bucket tidak overlap:

| Bucket | Ground truth |
|---|---|
| Negative | 0 |
| Ringan | 1–20 |
| Sedang | 21–50 |
| Padat | 51–100 |
| Sangat padat | 101–200 |
| 200+ operasional | 201 ke atas; 200 masuk bucket sebelumnya |

Bucket kosong memiliki `images=0`, metrik `null`, bukan akurasi 100% palsu. Evaluasi juga menolak test split tanpa gambar atau anotasi hilang. Tidak disediakan angka akurasi contoh yang bisa disalahartikan sebagai hasil model Anda.

mAP tetap berguna untuk kualitas lokasi box. Anda dapat menjalankan validasi Ultralytics memakai YAML absolut `runs/train_<id>/dataset.resolved.yaml`:

```bash
yolo detect val model=models/best.pt data=PATH_KE_DATASET_RESOLVED_YAML split=test imgsz=1024 max_det=2000
```

Ini validasi detection standard, **bukan** pipeline tiled counting produksi. Nilai mAP dan count error menjawab hal berbeda. Bahkan count yang tepat bisa terjadi karena satu miss ditutupi satu false positive; selalu periksa annotated image dan kualitas deteksi.

## 8. Uji penerimaan di meja

Siapkan hitungan manual 10, 50, 100, 200, 300, dan bila muat 500+. Untuk tiap tingkat, ulang beberapa sebaran dengan orientasi/posisi baru. Sertakan kelompok rapat yang digeser melintasi seam, negative, benda luar ROI, benda pada garis, perubahan cahaya, dan resolusi fallback 1080p.

Catat count error, jumlah miss, duplicate, false positive, durasi, dan kejadian kamera disconnect. Sepakati target berdasarkan toleransi operasional Anda—tidak ada target 99% yang otomatis dijamin oleh arsitektur. Jika kurang akurat, tambah data gagal yang sudah ditinjau ke siklus training berikutnya; simpan test baru yang tetap independen.

## 9. Kapan instance segmentation diperlukan

Pertimbangkan upgrade bila setelah optik, data, dan parameter NMS dibenahi, dua benda yang rapat/overlap masih sering digabung atau box dua instance sangat bertumpang tindih sehingga NMS membuang salah satunya. Segmentation memberi bentuk instance dan memungkinkan mask-based merging, tetapi membutuhkan annotation mask/polygon dan tetap harus belajar memisahkan instance.

`BaseDetector` memisahkan model dari kamera dan endpoint. Untuk upgrade, buat adapter segment yang menghasilkan box + mask, tambahkan transform mask dari tile ke ROI/frame, serta global merge berbasis mask. **Mengganti nama model ke `*-seg.pt` saja tidak cukup**: adapter YOLO detection saat ini sengaja menolaknya agar mask tidak diam-diam diabaikan. Kontrak API jumlah/gambar dan `CameraManager` dapat tetap dipakai.

Segmentation tetap tidak dapat menghitung dengan pasti benda yang sepenuhnya tidak terlihat. Jika tumpukan bertingkat adalah kebutuhan nyata, ubah proses penyebaran atau pertimbangkan sensor/metode pengukuran tambahan di luar MVP.
