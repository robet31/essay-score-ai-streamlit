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
- `tests/test_database.py`: pendaftaran, autentikasi, profil, status akun, dan penyimpanan hasil.
- `tests/test_inferensi.py`: fitur bentuk/kunci, validasi nomor soal, dan prediksi tanpa encoder eksternal.
- `tests/test_model_package.py`: validasi `model_terbaik.pkl` dan kecocokan metrik dengan CSV notebook.
- `tests/test_app_flows.py`: alur UI (landing, daftar, masuk, uji coba, dashboard admin) memakai `streamlit.testing`.

## Identitas penulis

- Nama: **Arraffi Abqori Nur Azizi**
- Program studi: S1 Sistem Informasi, Fakultas Teknik, Universitas Trunojoyo Madura
- LinkedIn: <https://www.linkedin.com/in/arraffi-abqori-nur-azizi>
- Headline: _Information Systems Student · NLP & Automated Essay Scoring · Python, Streamlit_

NIM ditampilkan otomatis pada landing page dan footer bila variabel lingkungan `AES_AUTHOR_NIM` diisi (atau isi langsung `AUTHOR["nim"]` pada `app.py`). Identitas dan tautan LinkedIn tidak memerlukan konfigurasi tambahan.

## Sumber angka dan kesesuaian dengan dataset

Angka di aplikasi tidak diketik ulang secara terpisah. Semuanya diambil dari satu sumber pada `app.py` (`STATIC_MODEL_RESULTS`, `BOOTSTRAP_CI`, `DATASET_INFO`) dan diuji terhadap berkas aslinya:

- Dataset: `dataset/dataset-essai-scoring-2026-11-28.xlsx`, sheet `Dataset Gabungan` pada repository `robet31/Project-Hybrid-AES`. Isinya 259 baris peserta (2 baris awal adalah header soal dan label rubrik) × 10 soal = **2.590 jawaban**. Komposisi sekolah: SMK Krian 1 Sidoarjo 135, SMAN 3 Pamekasan 103, SMAN 1 Porong 21. Rata-rata nilai total 90,87 (median 94); 81,2% skor per butir berada di 9–10.
- Metrik: `hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018/hasil_pemilihan_model.csv` dan `hasil_pemilihan_model_uji.csv`, yaitu run yang menghasilkan `model_terbaik.pkl`. QWK tuned S1 0,7202 · S2 0,7062 · S3 0,7250; AC2-q S3 0,9789; AC2-l S3 0,8969. Bootstrap: S3 belum terbukti berbeda dari S1 (CI −0,0012 s.d. 0,0115) dan berbeda dari S2 (CI 0,0060 s.d. 0,0327).
- Teks 10 soal pada aplikasi berasal dari `soal_teks` di dalam paket model dan identik dengan header soal dataset (setelah normalisasi spasi).

> Catatan: tabel pada README repository penelitian menampilkan snapshot run yang lebih baru (QWK 0,6508–0,6604). Snapshot itu bukan run yang menghasilkan `model_terbaik.pkl` yang dipakai aplikasi ini, sehingga angkanya berbeda. Halaman **Model** pada panel admin menjelaskan perbedaan ini secara eksplisit.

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
4. Untuk banyak siswa, user memilih mode **Unggah berkas** lalu mengunggah `.xlsx`/`.csv` berisi kolom `nama` dan `jawaban_1` sampai `jawaban_10`. Format dataset penelitian (S001, nama soal, dan seterusnya) juga diterima; skor guru pada dataset diabaikan. Template CSV dapat diunduh langsung dari halaman penilaian.
5. User memeriksa seluruh jawaban sebelum mengirim (mode isi manual), atau menekan **Nilai N siswa** untuk menilai satu berkas sekaligus.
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
python -m py_compile app.py inferensi_aes.py tests/*.py
python tests/smoke_test.py
python -m pytest tests -q
```

Cakupan pengujian:

1. **Basis data dan autentikasi** — pendaftaran valid/tidak valid, username ganda, kata sandi pendek, akun nonaktif, profil, admin tidak bisa dinonaktifkan, simpan/baca hasil, ekspor CSV.
2. **Inferensi** — 15 fitur bentuk, 5 fitur kunci, pembersihan spasi, batas nomor soal, rentang skor rubrik, dan total 10 soal tanpa mengunduh encoder.
3. **Paket model** — struktur `model_terbaik.pkl`, 10 soal/kunci, 32 fitur numerik, bentuk koefisien, serta kecocokan QWK/AC2/MAE dengan CSV notebook.
4. **Alur UI** — landing page (identitas penulis, LinkedIn, angka dataset), pengalihan halaman terlindungi, daftar → masuk → dashboard, uji coba tanpa akun sampai pemeriksaan jawaban, dan panel admin (dashboard, model, pengguna).

Pengujian alur memakai `streamlit.testing.v1.AppTest` sehingga tidak memerlukan browser. Prediksi dengan encoder BGE-M3/IndoELECTRA asli tetap membutuhkan unduhan model dari Hugging Face dan tidak dijalankan pada pengujian otomatis.

Selain itu, pengujian langsung terhadap `model_terbaik.pkl` asli dan encoder Hugging Face telah dilakukan (validasi paket S3 Hybrid + prediksi 10 soal) dan lolos. Mekanisme unduh otomatis dari GitHub juga tetap tersedia sebagai cadangan.

## Menjalankan aplikasi

Berkas minimal yang dibutuhkan:

- `app.py` — antarmuka Streamlit.
- `inferensi_aes.py` — modul inferensi.
- `requirements.txt` — dependensi Python.
- `.streamlit/config.toml` — tema dan konfigurasi server.
- `.streamlit/secrets.toml` — opsional, kredensial admin (jangan di-commit).
- `model_terbaik.pkl` — opsional, otomatis diunduh dari repository penelitian bila tidak ada.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buka tautan deploy satu klik: https://share.streamlit.io/deploy?repository=https://github.com/robet31/essay-score-ai-streamlit&branch=main&mainModule=app.py
2. Masuk dengan akun GitHub `robet31`, pilih repository `essay-score-ai-streamlit`, branch `main`, dan main file `app.py`.
3. Pada **Advanced settings → Secrets**, isi:

```toml
[auth]
admin_username = "admin"
admin_password = "GANTI_KATA_SANDI_KUAT"
admin_name = "Administrator"
```

4. Deploy. Model `model_terbaik.pkl` diunduh otomatis dari repository `robet31/Project-Hybrid-AES`; encoder BGE-M3 dan IndoELECTRA (sekitar 2,7 GB) diunduh saat inferensi pertama. Pastikan kuota memori paket gratis mencukupi; bila tidak, gunakan paket berbayar atau server sendiri.

## Deploy dengan Cloudflare Tunnel

Aplikasi juga bisa diakses lewat domain sendiri tanpa VPS, memakai tunnel Cloudflare yang dijalankan dari laptop ini.

- URL publik: https://ruangnilai.ravnxapii.dpdns.org
- Syarat utama: laptop harus menyala dan terhubung internet, karena Streamlit serta `cloudflared` berjalan di mesin lokal (port 8506).

Berkas bantu ada di folder `deploy/`, tetapi proses harian kini dikelola **PM2** (`ecosystem.config.cjs`):

- `start-app.ps1` — menutup proses lama di port 8506, menjalankan `streamlit run app.py`, lalu menunggu sampai `/_stcore/health` merespons `ok` (cadangan bila PM2 tidak dipakai).
- `start-tunnel.ps1` — menjalankan `cloudflared tunnel run --token-file` bila belum berjalan (cadangan).
- `start-all.ps1` — meneruskan ke PM2 (`pm2 start`/`pm2 restart` + `pm2 save`); hanya memakai skrip lama bila PM2 tidak terpasang.
- `update.ps1` — pembungkus `python tools\auto_update.py` (logika cek update ada di satu tempat, dipakai juga oleh PM2). Log di `logs/update.log`.
- `install-schedule.ps1` — **tidak dipakai lagi**; cek otomatis kini dijalankan PM2 lewat `tools/auto_update.py --loop`, sehingga tidak ada jendela PowerShell/Python yang muncul tiap 5 menit.

### PM2 (cara utama)

`ecosystem.config.cjs` menjalankan tiga proses: `ruang-nilai-app` (Streamlit port 8506), `ruang-nilai-tunnel` (`cloudflared`), dan `ruang-nilai-update` (`tools/auto_update.py --loop`, cek commit tiap 5 menit). Perintah yang dipakai:

```bash
npm i -g pm2 pm2-windows-startup
pm2 start ecosystem.config.cjs
pm2 save
pm2-startup install   # sekali saja, agar otomatis hidup saat login
pm2 list              # cek status
pm2 logs ruang-nilai-app
```

Bila PM2 belum terpasang, `deploy\start-all.ps1` otomatis memakai skrip PowerShell lama.

Dengan begitu, alur pembaruannya sama seperti Streamlit Cloud: cukup `git push` ke `robet31/essay-score-ai-streamlit`, lalu dalam maksimal 5 menit laptop menarik perubahan dan me-restart aplikasi sendiri.

Token tunnel disimpan di luar repository (`C:\Users\winar\cloudflared\ruang-nilai.token`) dan tidak pernah masuk Git. Bila token perlu diganti, buat token baru dari dashboard Cloudflare → Networks → Tunnels, lalu perbarui berkas tersebut.

## Tangkapan layar alur

Folder `screenshots/` memuat hasil pengujian tiap alur: `public_*` (landing, tentang, masuk, daftar), `guest_*` (uji coba tanpa akun), `user_*` (pengguna terdaftar), `admin_*` (panel admin), serta `ui_13_upload_mode.png`, `ui_13b_upload_preview.png`, `ui_14_batch_result.png`, dan `ui_15_batch_result_user.png` untuk mode unggah berkas.
