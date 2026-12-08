# Ruang Nilai | Automated Essay Scoring

Aplikasi Streamlit untuk implementasi penelitian Automated Essay Scoring (AES) Bahasa Indonesia. Tampilan memakai navigasi atas tanpa sidebar Streamlit, dengan landing page, autentikasi, dashboard Admin/User, alur pengerjaan esai bertahap, pemeriksaan jawaban, hasil, dan riwayat.

## Isi project

- `app.py`: aplikasi dan seluruh alur UI.
- `inferensi_aes.py`: modul inferensi yang mengikuti kode ekspor notebook gabungan S1–S3.
- `requirements.txt`: dependensi aplikasi.
- `.streamlit/config.toml`: tema aplikasi.
- `.streamlit/secrets.toml.example`: contoh konfigurasi Admin dan token GitHub opsional.
- `MODEL_SOURCE.md`: lokasi sumber model penelitian.
- `tests/smoke_test.py`: pemeriksaan sintaks, struktur project, dan kontrak inferensi tanpa encoder eksternal.

## Model penelitian

Model yang dipakai adalah `model_terbaik.pkl` dari notebook gabungan. Berdasarkan output notebook yang diunggah, model terbaik menurut QWK tuned adalah **S3 Hybrid** (BGE-M3 + IndoELECTRA), dengan QWK 0,7250. Notebook juga menyatakan bahwa perbedaan S3 terhadap S1 belum terbukti secara statistik. Karena itu aplikasi tidak mengklaim S3 secara pasti lebih unggul dari S1.

Salinan biner `model_terbaik.pkl` sudah disertakan di root project dan di ZIP (153.504 byte, sha GitHub `67aca4e2`, terverifikasi identik dengan blob repository). Jika file lokal hilang, aplikasi mengunduhnya otomatis dari lokasi hasil ekspor berikut ketika Admin membuka halaman Model atau User memulai penilaian:

- Repository: `robet31/Project-Hybrid-AES`
- File: `hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018/model_terbaik.pkl`

Jika repository publik, pengambilan model tidak memerlukan token. Jika repository privat, tambahkan token GitHub dengan izin **Contents: Read-only** pada Streamlit Secrets:

```toml
[github]
token = "GITHUB_TOKEN_ANDA"
```

Jangan masukkan token asli ke file ZIP, GitHub, atau kode aplikasi. Aplikasi memeriksa signature dasar file sebelum menyimpannya dan kemudian memvalidasi struktur paket serta skenario S3 Hybrid saat memuatnya.

> Catatan: biner `.pkl` sudah disertakan dan telah diuji langsung dengan encoder Hugging Face pada 2026-12-08. Mekanisme unduh otomatis tetap dipertahankan sebagai cadangan jika file lokal tidak ada.

## Menjalankan secara lokal

Disarankan Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\\Scripts\\activate       # Windows
pip install -r requirements.txt
```

File `.streamlit/secrets.toml` sudah disiapkan di folder proyek untuk menghilangkan peringatan "No secrets found". Kredensial Admin bawaan: username `admin`, kata sandi `AESadmin2026!`. Ganti keduanya setelah login pertama (edit `secrets.toml` lalu hapus baris admin lama dari `aes_app.db` atau gunakan username baru). Jika repository privat, isi token GitHub.

Jalankan aplikasi:

```bash
streamlit run app.py
```

Pengguna dapat membuat akun melalui halaman Daftar. Admin dibuat otomatis berdasarkan konfigurasi Secrets saat aplikasi pertama kali berjalan.

## Alur aplikasi

1. Landing page menjelaskan tujuan penelitian, model, metrik, dan alur penggunaan.
2. Pengguna masuk atau membuat akun.
3. User mengerjakan 10 soal satu per satu. Navigasi nomor soal, indikator jawaban, dan progress tersedia.
4. User memeriksa seluruh jawaban sebelum mengirim.
5. Paket S3 Hybrid memprediksi skor per soal dan total 0–100.
6. Hasil tersimpan di SQLite dan dapat dilihat kembali pada halaman Riwayat.
7. Admin dapat melihat statistik, hasil seluruh pengguna, manajemen akun, dan informasi model.

## Encoder dan kebutuhan server

File `.pkl` menyimpan parameter model dan embedding kunci, bukan bobot encoder. `inferensi_aes.py` memuat encoder dari Hugging Face:

- `BAAI/bge-m3`
- `ChristopherA08/IndoELECTRA`

S3 Hybrid memerlukan dua encoder. Server harus memiliki akses internet dan RAM yang cukup. Pengunduhan encoder pada penggunaan pertama dapat memerlukan beberapa gigabita. Lakukan uji beban pada server tujuan sebelum membuka aplikasi untuk banyak pengguna.

## Penyimpanan

Aplikasi memakai SQLite lokal (`aes_app.db`). Ini sesuai untuk pengembangan dan uji coba terbatas. Untuk penggunaan publik, gunakan database persisten, HTTPS, backup, dan pengaturan keamanan akun yang sesuai. Penyimpanan lokal pada sebagian layanan hosting dapat terhapus ketika aplikasi dibangun ulang.

## Pengujian

```bash
python -m py_compile app.py inferensi_aes.py tests/smoke_test.py
python tests/smoke_test.py
```

Selain itu, pengujian langsung terhadap `model_terbaik.pkl` asli dan encoder Hugging Face telah dilakukan (validasi paket S3 Hybrid + prediksi 10 soal) dan lolos. Mekanisme unduh otomatis dari GitHub juga tetap tersedia sebagai cadangan.
