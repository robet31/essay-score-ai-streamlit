# Sumber model

Model yang dituju aplikasi:

- Repository: `https://github.com/robet31/Project-Hybrid-AES`
- Folder: `hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018/`
- File: `model_terbaik.pkl`
- Skenario yang dicatat notebook: S3 Hybrid
- Ukuran yang dicatat pada output notebook: sekitar 150 KB

Aplikasi mengunduh file ini melalui GitHub Contents API ketika file belum tersedia secara lokal. Bila repository privat, masukkan token baca repository melalui Streamlit Secrets `[github] token` atau environment variable `GITHUB_TOKEN`.

Log notebook gabungan mencatat upload berhasil untuk 15 file, termasuk `model_terbaik.pkl` dan `inferensi_aes.py`. Biner model sudah diunduh, diverifikasi (git blob sha `67aca4e2cf11d3265a8545d2aced97ddace1bc20`, 153.504 byte, S3 Hybrid, QWK tuned 0,7250 — lebih tinggi daripada S1 0,7202 dan S2 0,7062), lalu disertakan fisik di folder project dan ZIP pada 2026-12-08. Pengunduhan otomatis melalui GitHub Contents API tetap menjadi cadangan.
