# Kelompok-6
## Mata Kuliah: Pengenalan Pola
## Anggota Kelompok: ## 
Marsha Sabrina Alexandra (09011282429092)
Nurul A'ina Mardhiyah (09011282429093)
Pangi Tiara (09011282429098)

# Sistem Identifikasi 5 Jenis Tanaman Obat Keluarga (TOGA) Menggunakan MobileNetV2

Proyek ini merupakan aplikasi berbasis web Flask untuk mengidentifikasi lima jenis tanaman TOGA melalui citra daun.

# Sistem Identifikasi 5 Jenis TOGA (MobileNetV2) + Penolakan Objek di Luar Kelas

Web Flask: user upload foto / pakai kamera → jenis tanaman, khasiat, cara penggunaan.
Objek di luar 5 kelas (Jambu Biji, Jeruk Nipis, Kemangi, Lidah Buaya, Sirih) ditolak.

## 1. Persiapan
1. Pasang **Python 3.11 atau 3.12** (python.org; centang *Add to PATH*) dan **VS Code** + ekstensi *Python*.
2. Ekstrak zip proyek ini, buka foldernya di VS Code (File → Open Folder).
3. Ekstrak dataset sehingga strukturnya begini:
   ```
   toga-app/
   ├─ dataset_toga/
   │   ├─ Jambu Biji/  ├─ Jeruk Nipis/  ├─ Kemangi/  ├─ Lidah Buaya/  └─ Sirih/
   ├─ app.py  train.py  calibrate_ood.py  predictor.py  ood.py  data_utils.py  config.py
   ├─ data/toga_info.json   templates/index.html   static/{style.css,app.js}
   └─ requirements.txt
   ```
   (Pastikan tidak ada folder ganda `dataset_toga/dataset_toga/`.)
4. Terminal VS Code (Ctrl+`):
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
   Lalu Ctrl+Shift+P → *Python: Select Interpreter* → pilih `.venv`.

## 2. Training (butuh internet untuk mengunduh bobot ImageNet MobileNetV2)
```
python train.py
```
- Data dibagi per kelas: 70% train, 15% validasi, 15% uji (seed tetap, tersimpan di `model/split.json`).
- Tahap 1: MobileNetV2 dibekukan, latih lapisan klasifikasi. Tahap 2: fine-tuning lapisan atas.
- Keluaran: `model/toga_mobilenetv2.keras`, `model/reports/` (kurva training, confusion matrix, classification report) → dipakai untuk BAB hasil laporan.
- Di CPU ±1.750 foto butuh sekitar 15–40 menit. Jika terlalu lama, kecilkan `EPOCHS_*` di `config.py`.

## 3. Kalibrasi penolakan objek di luar kelas
```
python calibrate_ood.py
```
Menolak gambar jika **(a)** confidence softmax rendah, atau **(b)** embedding fitur (1280-dim) tidak dekat dengan prototipe kelas
terprediksi (kemiripan kosinus), atau **(c)** diprediksi sebagai kelas `Bukan_TOGA` (opsional).
Ambang dihitung otomatis dari data validasi (persentil ke-3) dan disimpan di `model/ood_config.json`.

**Sangat disarankan** membuat folder `dataset_ood/` berisi 50–100+ foto yang BUKAN 5 TOGA, terutama
**daun lain di atas kertas putih** (mangga, pisang, mawar, dll.) dan objek umum. Script otomatis melaporkan % yang berhasil ditolak
(`model/reports/hasil_penolakan.txt`). Jika penolakan masih lemah:
- naikkan `OOD_PERCENTILE` di `config.py` lalu jalankan ulang `calibrate_ood.py`, atau
- buat folder `dataset_toga/Bukan_TOGA/` (foto daun/objek lain), jalankan ulang `train.py` dan `calibrate_ood.py`
  (kelas ke-6 ini otomatis dianggap "ditolak").

## 4. Isi khasiat & cara penggunaan
Edit `data/toga_info.json`. Kuncinya harus sama persis dengan nama folder kelas. Isi bawaan hanyalah draf umum:
**cocokkan dengan referensi kelompok** (buku TOGA Kemenkes, jurnal) dan cantumkan sumbernya di laporan.

## 5. Menjalankan web
```
python app.py
```
Buka http://127.0.0.1:5000
- Tab **Upload**: pilih/seret foto. Di HP ada tombol "Ambil foto dengan kamera HP".
- Tab **Kamera**: kamera langsung (hanya jalan di `localhost` atau `https`).

## 6. Finishing
- Uji minimal: 5 foto per tanaman (foto sendiri, bukan dari dataset), 10 foto objek lain, 1 file non-gambar.
- Mode demo yang lebih stabil: `waitress-serve --port=8000 app:app`.
- Akses dari HP lewat Wi-Fi yang sama: `waitress-serve --host=0.0.0.0 --port=8000 app:app`, buka `http://IP-LAPTOP:8000`
  (tombol kamera HP tetap jalan; kamera langsung butuh https, mis. lewat ngrok).
- Catatan laporan: dataset berupa **foto satu helai daun di latar putih**, jadi model paling akurat pada kondisi serupa.
  Tulis ini sebagai batasan sistem, dan jika sempat, tambahkan foto sendiri (latar & cahaya bervariasi) ke dataset lalu training ulang.
