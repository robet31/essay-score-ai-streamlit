from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import re
import sqlite3
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Tokenizer paralel bisa bertabrakan dengan thread pemuatan model di latar
# belakang; mematikannya membuat halaman lebih responsif saat model disiapkan.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# TensorFlow tidak dipakai aplikasi ini. Di Windows, pemuatan TF bersama torch
# memicu access violation pada c10.dll saat inferensi di dalam Streamlit.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


# ---------------------------------------------------------------------
# Konfigurasi aplikasi
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
APP_ICON = BASE_DIR / "assets" / "logo_ruang_nilai_ikon.png"

# Streamlit Community Cloud menaruh aplikasi di /mount/src dan hanya memberi
# CPU/RAM terbatas. Di sana pemuatan dua encoder sekaligus membuat CPU cepat
# jenuh (aplikasi bisa di-throttle), jadi mode ringan dinyalakan otomatis.
IS_CLOUD = Path("/mount/src").exists()
os.environ.setdefault("AES_TORCH_THREADS", "2")
os.environ.setdefault("AES_WARMUP_MODELS", "0" if IS_CLOUD else "1")

st.set_page_config(
    page_title="Ruang Nilai | Automated Essay Scoring",
    page_icon=str(APP_ICON) if APP_ICON.exists() else "R",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
)
MODEL_PATH = Path(os.getenv("AES_MODEL_PATH", str(BASE_DIR / "model_terbaik.pkl")))
INFERENCE_PATH = BASE_DIR / "inferensi_aes.py"
REFERENSI_SKOR_PATH = BASE_DIR / "skor_referensi.json"
SAMPLE_XLSX_PATH = BASE_DIR / "sample_12_siswa.xlsx"
MODEL_GITHUB_REPO = "robet31/Project-Hybrid-AES"
MODEL_GITHUB_PATH = "hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018/model_terbaik.pkl"
DB_PATH = Path(os.getenv("AES_DB_PATH", str(BASE_DIR / "aes_app.db")))
PBKDF2_ITERATIONS = 310_000


def _asset_data_uri(nama: str) -> str:
    """Data URI aset lokal supaya berkas HTML mandiri tanpa folder assets."""
    path = BASE_DIR / "assets" / nama
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

APP_BUILD = os.getenv("AES_APP_BUILD", "v3-uji-coba-grafik").strip()

# Identitas penulis skripsi. NIM opsional: isi AES_AUTHOR_NIM atau variabel
# AUTHOR["nim"] di bawah, dan chip NIM otomatis muncul di landing page serta footer.
AUTHOR = {
    "nama": "Arraffi Abqori Nur Azizi",
    "nim": os.getenv("AES_AUTHOR_NIM", "").strip(),
    "prodi": "S1 Sistem Informasi",
    "fakultas": "Fakultas Teknik",
    "kampus": "Universitas Trunojoyo Madura",
    "linkedin": "https://www.linkedin.com/in/arraffi-abqori-nur-azizi",
    "headline": (
        "Information Systems Student · NLP & Automated Essay Scoring · "
        "Python, Streamlit"
    ),
}

# Seluruh angka evaluasi diambil apa adanya dari run notebook gabungan S1-S3
# (hasil_pemilihan_model.csv) dan dari paket model_terbaik.pkl yang dipakai app.
METRIC_RUN = "hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018"

STATIC_MODEL_RESULTS = {
    "S1 BGE-M3": {
        "QWK": 0.7201527899006068,
        "AC2_q": 0.9783632450640064,
        "AC2_l": 0.8952504048942498,
        "MAE": 0.6202256794807549,
        "RMSE": 0.8689343873288954,
        "Pearson": 0.7390269254658348,
    },
    "S2 IndoELECTRA": {
        "QWK": 0.7061958790609169,
        "AC2_q": 0.977313367374467,
        "AC2_l": 0.8938984149943666,
        "MAE": 0.6303855094234634,
        "RMSE": 0.885109689488302,
        "Pearson": 0.7274338992961226,
    },
    "S3 Hybrid": {
        "QWK": 0.7250111359933611,
        "AC2_q": 0.9789080976024307,
        "AC2_l": 0.8968573568480199,
        "MAE": 0.6201001808560409,
        "RMSE": 0.8680273814830626,
        "Pearson": 0.7397011578230696,
    },
}

# Uji bootstrap per siswa (10.000 iterasi, koreksi Holm): S3 sebagai pembanding.
BOOTSTRAP_CI = {
    "S1 BGE-M3": {
        "delta": 0.004858346092754262,
        "bawah": -0.001172842793220305,
        "atas": 0.011512974826985403,
        "beda": False,
    },
    "S2 IndoELECTRA": {
        "delta": 0.018815256932444235,
        "bawah": 0.0060325164530596305,
        "atas": 0.032719541502663804,
        "beda": True,
    },
}

# Statistik dataset/dataset-essai-scoring-2026-11-28.xlsx (sheet Dataset Gabungan).
DATASET_INFO = {
    "peserta": 259,
    "soal": 10,
    "jawaban": 2590,
    "rata_rata": 90.87,
    "median": 94.0,
    "skor_9_10": 81.2,
    "sekolah": {
        "SMK Krian 1 Sidoarjo": 135,
        "SMAN 3 Pamekasan": 103,
        "SMAN 1 Porong": 21,
    },
}

RUBRIC_LABELS = {
    "isi": "Isi",
    "organisasi": "Organisasi",
    "tata_bahasa": "Tata bahasa",
    "mekanik": "Mekanik",
}
RUBRIC_MAX = {"isi": 4, "organisasi": 2, "tata_bahasa": 2, "mekanik": 2}
RUBRIC_HINT = {
    "isi": "Kesesuaian gagasan dengan kunci jawaban.",
    "organisasi": "Susunan paragraf dan alur ide.",
    "tata_bahasa": "Ketepatan struktur kalimat.",
    "mekanik": "Ejaan dan tanda baca.",
}
GUEST_USER = {"id": 0, "role": "guest", "full_name": "Uji coba", "username": "tamu"}

# Aksi yang hanya tersedia untuk pengguna berakun. Pengunjung mode uji coba
# diarahkan membuat akun ketika mencoba menyimpan, mengunduh, atau lanjut.
GUEST_GATE_MESSAGES = {
    "unduh": (
        "Mengunduh hasil memerlukan akun agar hasil penilaian tersimpan dan bisa "
        "dibuka kembali. Buat akun atau masuk terlebih dahulu."
    ),
    "nilai_siswa": (
        "Untuk menilai siswa berikutnya, hasil perlu disimpan ke akun. "
        "Buat akun atau masuk terlebih dahulu."
    ),
    "simpan": (
        "Menyimpan hasil ke riwayat memerlukan akun. "
        "Buat akun atau masuk terlebih dahulu."
    ),
}


# ---------------------------------------------------------------------
# Gaya visual: navigasi atas, tanpa sidebar Streamlit
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #14243a;
        --blue: #315f9f;
        --blue-dark: #234a7d;
        --muted: #68778b;
        --line: #e4eaf1;
        --line-strong: #cfd9e6;
        --paper: #ffffff;
        --canvas: #f5f7fb;
        --mint: #eaf5f1;
        --radius-sm: 10px;
        --radius-md: 14px;
        --radius-lg: 18px;
    }

    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    /* Sembunyikan bilah alat bawaan Streamlit (Fork, GitHub, Deploy, menu)
       supaya navigasi aplikasi tampil bersih tanpa lapisan ganda di atasnya. */
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"],
    #MainMenu, footer {
        display: none !important;
    }
    .stApp {
        background: var(--canvas);
        color: var(--navy);
    }
    .block-container {
        max-width: 1120px;
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    /* Rapatkan jarak antarelemen supaya halaman tidak menyisakan ruang kosong. */
    [data-testid="stVerticalBlock"] {
        gap: 0.7rem;
    }
    /* Streamlit memberi margin-bottom -16px pada kontainer markdown. Kartu
       yang tingginya 100% lalu menembus baris berikutnya dan terlihat
       bertumpuk, jadi margin negatif itu dinolkan. */
    [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }
    h1, h2, h3, h4 {
        color: var(--navy);
        letter-spacing: -0.025em;
    }
    p, li, label {
        color: #35465c;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        min-height: 40px;
        color: var(--navy);
        font-weight: 800;
        font-size: 1.08rem;
        letter-spacing: -0.03em;
    }
    .brand-logo {
        display: block;
        height: 30px;
        width: auto;
    }
    .brand-name {
        white-space: nowrap;
    }
    .topline {
        border-bottom: 1px solid var(--line);
        padding-bottom: 10px;
        margin-bottom: 16px;
    }
    .eyebrow {
        display: inline-block;
        padding: 6px 10px;
        border: 1px solid #dce6f2;
        border-radius: 999px;
        background: #f7faff;
        color: #315f9f;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    .hero {
        padding: 32px 34px;
        border-radius: var(--radius-lg);
        color: white;
        background: var(--navy);
    }
    .hero-inner {
        display: grid;
        grid-template-columns: minmax(0, 1.45fr) minmax(0, .8fr);
        align-items: center;
        gap: 28px;
    }
    .hero-copy { min-width: 0; }
    .hero-logo {
        padding: 14px;
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .16);
    }
    .hero-logo img {
        display: block;
        width: 100%;
        height: auto;
    }
    .hero h1 {
        color: white;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.1;
        max-width: 720px;
        margin: 14px 0 12px 0;
    }
    .hero h1 span {
        color: #b9d7f6;
    }
    .hero p {
        color: rgba(255,255,255,.82);
        font-size: 1rem;
        line-height: 1.65;
        max-width: 650px;
        margin-bottom: 0;
    }
    .hero .eyebrow {
        background: transparent;
        color: #d8e6f5;
        border-color: rgba(255,255,255,.24);
    }
    .section-kicker {
        color: #315f9f;
        text-transform: uppercase;
        font-size: .76rem;
        letter-spacing: .09em;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .subtle {
        color: var(--muted);
        font-size: .92rem;
        line-height: 1.65;
    }
    .surface {
        background: white;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 20px 22px;
        height: 100%;
    }
    .surface h3 {
        margin-top: 0;
    }
    .stat-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 18px 20px;
        min-height: 112px;
        height: 100%;
    }
    .stat-label {
        color: #748196;
        font-size: .82rem;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .stat-value {
        color: var(--navy);
        font-size: 1.8rem;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: -.04em;
    }
    .stat-note {
        color: #8290a2;
        font-size: .76rem;
        margin-top: 7px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 10px;
        border-radius: 999px;
        background: #edf3fb;
        color: #315f9f;
        font-size: .78rem;
        font-weight: 700;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #3e8b73;
        display: inline-block;
    }
    .status-pill.is-pending {
        background: #fff6e8;
        color: #8a5a12;
    }
    .status-pill.is-pending .status-dot {
        background: #d38b1f;
        animation: rn-pulse 1.4s ease-in-out infinite;
    }
    .status-pill.is-failed {
        background: #fdecec;
        color: #9b2c2c;
    }
    .status-pill.is-failed .status-dot { background: #c0392b; }
    @keyframes rn-pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.7); opacity: .45; }
    }
    /* Kartu rentang perkiraan skor pada halaman hasil. */
    .estimate-card {
        display: grid;
        gap: 4px;
        margin: 16px 0 6px;
        padding: 18px 20px;
        border: 1px solid #d7e5f6;
        border-left: 4px solid var(--blue);
        border-radius: var(--radius-md);
        background: #f7faff;
    }
    .estimate-label {
        color: #748196;
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .07em;
        text-transform: uppercase;
    }
    .estimate-value {
        color: var(--navy);
        font-size: 1.9rem;
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -.03em;
    }
    .estimate-value span {
        color: var(--blue);
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0;
    }
    .estimate-range {
        color: #42536a;
        font-size: .88rem;
        line-height: 1.6;
    }
    /* Kartu ringkas satu soal: skor 0–10 dan skor tiap aspek rubrik. */
    .butir-card {
        display: grid;
        gap: 12px;
        padding: 16px 18px;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        background: var(--paper);
    }
    .butir-head {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 4px 12px;
    }
    .butir-no {
        color: #315f9f;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    .butir-skor {
        color: var(--navy);
        font-size: 1.5rem;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -.03em;
    }
    .butir-skor small {
        color: #8290a2;
        font-size: .85rem;
        font-weight: 700;
        letter-spacing: 0;
    }
    .butir-range {
        color: var(--muted);
        font-size: .82rem;
    }
    .rubrik-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 150px), 1fr));
        gap: 10px 16px;
    }
    .rubrik-item { min-width: 0; }
    .rubrik-top {
        display: flex;
        justify-content: space-between;
        gap: 8px;
        color: #42536a;
        font-size: .84rem;
        font-weight: 700;
    }
    .rubrik-top strong { color: var(--navy); font-weight: 800; }
    .rubrik-top em { color: #8290a2; font-style: normal; font-weight: 600; }
    .rubrik-bar {
        height: 6px;
        margin: 5px 0 4px;
        border-radius: 999px;
        background: #edf1f7;
        overflow: hidden;
    }
    .rubrik-bar i {
        display: block;
        height: 100%;
        border-radius: inherit;
        background: var(--blue);
    }
    .rubrik-hint {
        color: #8290a2;
        font-size: .74rem;
        line-height: 1.4;
    }
    /* Pop-up animasi saat aplikasi pertama kali dibuka. Murni CSS: muncul,
       berputar, lalu memudar sendiri. pointer-events none supaya tidak
       menghalangi klik, dan hanya ditampilkan sekali per sesi. */
    .load-veil {
        position: fixed;
        inset: 0;
        z-index: 9999;
        display: grid;
        place-items: center;
        background: rgba(245, 247, 251, .93);
        backdrop-filter: blur(3px);
        pointer-events: none;
        animation: rn-veil 2.4s ease forwards;
    }
    .load-veil-card {
        display: grid;
        justify-items: center;
        gap: 12px;
        padding: 22px 28px;
        border: 1px solid var(--line);
        border-radius: var(--radius-lg);
        background: var(--paper);
        box-shadow: 0 18px 50px rgba(20, 36, 58, .12);
    }
    .load-ring {
        width: 34px;
        height: 34px;
        border: 3px solid #dce6f2;
        border-top-color: var(--blue);
        border-radius: 50%;
        animation: rn-spin .85s linear infinite;
    }
    .load-text {
        color: #35465c;
        font-size: .9rem;
        font-weight: 650;
    }
    @keyframes rn-spin { to { transform: rotate(360deg); } }
    @keyframes rn-veil {
        0%, 60% { opacity: 1; }
        100% { opacity: 0; visibility: hidden; }
    }
    @media (prefers-reduced-motion: reduce) {
        .load-ring { animation-duration: 2.4s; }
        .status-pill.is-pending .status-dot { animation: none; }
    }
    .step-number {
        width: 30px;
        height: 30px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #edf3fb;
        color: #315f9f;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .intro-panel {
        margin-top: 18px;
    }
    .intro-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
        gap: 14px;
        align-items: start;
    }
    .intro-card {
        container: intro / inline-size;
        display: grid;
        grid-template-rows: auto auto auto;
        min-inline-size: 0;
        gap: 14px;
        padding: 22px 24px;
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: var(--radius-lg);
    }
    .brand-lockup {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 14px 18px;
        padding-block-end: 14px;
        border-bottom: 1px solid var(--line);
    }
    .brand-lockup img {
        display: block;
        max-block-size: 44px;
        inline-size: auto;
    }
    .si-badge {
        display: inline-flex;
        flex-direction: column;
        justify-content: center;
        gap: 2px;
        min-block-size: 44px;
        padding: 8px 14px;
        border: 1px solid var(--line-strong);
        border-radius: var(--radius-sm);
        background: #f7f9fc;
        color: var(--navy);
        font-size: .9rem;
        font-weight: 800;
        line-height: 1.2;
        letter-spacing: -.01em;
    }
    .si-badge small {
        color: var(--muted);
        font-size: .72rem;
        font-weight: 600;
        letter-spacing: 0;
    }
    .intro-kicker {
        color: var(--blue);
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .intro-card h2 {
        margin: 0 0 12px;
        font-size: clamp(1.6rem, 5cqi, 2.35rem);
        line-height: 1.12;
    }
    .intro-copy {
        margin: 0;
        color: #35465c;
        font-size: .96rem;
        line-height: 1.7;
    }
    .intro-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 0;
        padding: 0;
        list-style: none;
    }
    .intro-tags li {
        padding: 7px 12px;
        border: 1px solid #dce6f2;
        border-radius: 999px;
        background: #f7faff;
        color: #42536a;
        font-size: .8rem;
        font-weight: 650;
    }
    /* Streamlit merender label tombol di dalam <p>; tanpa aturan ini warna
       paragraf global menimpa warna teks tombol primer. */
    div.stButton > button p,
    div.stFormSubmitButton > button p,
    div.stDownloadButton > button p {
        color: inherit;
    }
    .mini-stats {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 140px), 1fr));
        gap: 10px;
    }
    .mini-stat {
        min-inline-size: 0;
        padding: 14px 16px;
        border: 1px solid #e3ecf7;
        border-radius: 14px;
        background: #f7faff;
    }
    .mini-stat span {
        display: block;
        color: #748196;
        font-size: .8rem;
        font-weight: 650;
        margin-bottom: 7px;
    }
    .mini-stat strong {
        display: block;
        color: var(--navy);
        font-size: 1.25rem;
        line-height: 1.2;
        letter-spacing: -.03em;
    }
    /* Merek di kiri atas tampil sebagai tombol: klik logo atau teks = kembali ke beranda. */
    .st-key-nav_brand button {
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        color: var(--navy) !important;
        padding: 4px 8px 4px 2px !important;
        min-height: 0 !important;
        border-radius: 10px;
        justify-content: flex-start;
        gap: 10px;
    }
    .st-key-nav_brand button::before {
        content: "";
        width: 30px;
        height: 30px;
        flex: 0 0 30px;
        background: url("app/static/logo_ruang_nilai_ikon.png") center / contain no-repeat;
    }
    .st-key-nav_brand button p {
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        letter-spacing: -.02em;
        color: inherit;
    }
    .st-key-nav_brand button:hover {
        background: #eef3fa !important;
        border-color: var(--line) !important;
        color: var(--blue-dark) !important;
    }
    .st-key-nav_trial button {
        border-radius: 999px !important;
    }
    /* Komponen halaman Tentang */
    .about-lead {
        font-size: 1.02rem;
        line-height: 1.75;
        color: #42526a;
        max-width: 70ch;
        margin-bottom: 6px;
    }
    .about-lead strong { color: var(--navy); }
    .step-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 14px;
    }
    .step {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 18px 20px;
    }
    .step-no {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background: #e8f0fb;
        color: var(--blue-dark);
        font-size: .82rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .step h4 {
        margin: 0 0 6px;
        font-size: .98rem;
        color: var(--navy);
    }
    .step p {
        margin: 0;
        color: #5c6b80;
        font-size: .88rem;
        line-height: 1.6;
    }
    .bar-list {
        display: flex;
        flex-direction: column;
        gap: 16px;
        margin: 4px 0 2px;
    }
    .bar-meta {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 12px;
        font-size: .88rem;
        color: #42526a;
        margin-bottom: 7px;
    }
    .bar-meta strong {
        color: var(--navy);
        font-size: .95rem;
        font-variant-numeric: tabular-nums;
    }
    .bar-track {
        height: 10px;
        border-radius: 999px;
        background: #e9eef6;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #4f9bd9, #315f9f);
    }
    .bar-fill.dim { background: #b9cee6; }
    .bar-note {
        margin-top: 6px;
        color: #7a8799;
        font-size: .78rem;
    }
    .tag-best {
        display: inline-block;
        margin-left: 7px;
        padding: 1px 8px;
        border-radius: 999px;
        background: #e8f0fb;
        color: var(--blue-dark);
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .04em;
        text-transform: uppercase;
    }
    .callout {
        background: #ffffff;
        border: 1px solid var(--line);
        border-left: 3px solid var(--blue);
        border-radius: 4px 12px 12px 4px;
        padding: 16px 20px;
    }
    .callout p {
        margin: 0 0 8px;
        color: #42526a;
        font-size: .9rem;
        line-height: 1.65;
    }
    .callout p:last-child { margin-bottom: 0; }
    .callout strong { color: var(--navy); }
    /* Footer dua kolom: identitas di kiri, keterangan di kanan. */
    .footer {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-start;
        justify-content: space-between;
        gap: 14px 36px;
        border-top: 1px solid var(--line);
        margin-top: 34px;
        padding-top: 18px;
    }
    .footer-brand {
        display: flex;
        flex-direction: column;
        gap: 3px;
        min-width: 210px;
    }
    .footer-brand strong {
        color: var(--navy);
        font-size: .84rem;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .footer-brand span {
        color: #8592a4;
        font-size: .78rem;
    }
    .footer-meta {
        display: flex;
        flex-direction: column;
        gap: 4px;
        max-width: 460px;
        color: #8592a4;
        font-size: .78rem;
        line-height: 1.5;
    }
    .footer-meta a {
        color: var(--blue-dark);
        text-decoration: none;
        border-bottom: 1px solid #cfdcec;
    }
    .footer-meta a:hover { color: var(--blue); }
    .footer-disclaimer { color: #6f7d90; }
    .footer-build {
        display: inline-block;
        align-self: flex-start;
        margin-top: 4px;
        padding: 2px 8px;
        border-radius: 999px;
        border: 1px solid var(--line);
        color: #6b7a8f;
        font-weight: 600;
        letter-spacing: .04em;
        text-transform: uppercase;
        font-size: .68rem;
    }
    div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
        border-radius: var(--radius-sm);
        min-height: 42px;
        font-weight: 700;
        font-size: .9rem;
        border: 1px solid var(--line-strong);
        background: #ffffff;
        color: var(--navy);
        transition: background-color .15s ease, border-color .15s ease, color .15s ease;
        box-shadow: none;
    }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primaryFormSubmit"] {
        background: var(--blue);
        border-color: var(--blue);
        color: white;
    }
    div.stButton > button[kind="secondary"],
    div.stFormSubmitButton > button[kind="secondary"] {
        background: #ffffff;
        border-color: var(--line-strong);
        color: var(--navy);
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover,
    div.stDownloadButton > button:hover {
        border-color: var(--blue);
        background: #f4f7fb;
        color: var(--blue-dark);
    }
    div.stButton > button:focus-visible,
    div.stFormSubmitButton > button:focus-visible,
    div.stDownloadButton > button:focus-visible {
        outline: 2px solid var(--blue);
        outline-offset: 2px;
        box-shadow: none;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
        background: var(--blue-dark);
        border-color: var(--blue-dark);
        color: white;
    }
    div.stButton > button[kind="secondary"]:hover,
    div.stFormSubmitButton > button[kind="secondary"]:hover {
        background: #f4f7fb;
        border-color: var(--blue);
        color: var(--blue-dark);
    }
    div.stButton > button:disabled,
    div.stFormSubmitButton > button:disabled {
        background: #eef1f5;
        border-color: #d8e1ec;
        color: #8a97a8;
        box-shadow: none;
    }
    /* Navigasi atas: tautan tenang, butir aktif berupa pil biru padat.
       Ditulis setelah aturan tombol umum agar menimpanya. */
    .st-key-topbar div[data-testid="stHorizontalBlock"] {
        align-items: center;
        gap: 0.3rem;
        flex-wrap: wrap;
    }
    .st-key-topbar div.stButton {
        display: flex;
        justify-content: center;
        width: auto !important;
    }
    .st-key-topbar div.stButton > button {
        width: auto !important;
    }
    /* Tautan selebar isinya dan merapat ke kanan; di layar sempit baris ini
       turun sendiri tanpa menumpuk satu tautan per baris. */
    .st-key-topbar div[data-testid="stColumn"] {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 0 !important;
    }
    /* Lebar minimum agar label navigasi tidak saling menimpa di desktop. */
    @media (min-width: 701px) {
        .st-key-topbar div[data-testid="stColumn"]:not(:first-child) {
            min-width: 106px !important;
        }
    }
    .st-key-topbar div[data-testid="stColumn"]:first-child {
        margin-inline-end: auto;
    }
    .st-key-topbar div.stButton > button {
        min-height: 40px;
        padding: 0.3rem 0.9rem;
        white-space: nowrap;
        border: 1px solid transparent !important;
        border-radius: 999px;
        background: transparent !important;
        color: #35465c !important;
        font-weight: 650;
        font-size: 0.92rem;
        box-shadow: none !important;
    }
    .st-key-topbar div.stButton > button:hover {
        background: #e8f0fa !important;
        border-color: #dce6f2 !important;
        color: var(--blue-dark) !important;
    }
    .st-key-topbar div.stButton > button[kind="primary"],
    .st-key-topbar div.stButton > button[data-testid="stBaseButton-primary"] {
        background: var(--blue) !important;
        border-color: var(--blue) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(49, 95, 159, .18) !important;
    }
    .st-key-topbar div.stButton > button[kind="primary"]:hover,
    .st-key-topbar div.stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: var(--blue-dark) !important;
        border-color: var(--blue-dark) !important;
        color: #ffffff !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: var(--radius-sm);
    }
    [data-testid="stForm"] {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: var(--radius-lg);
        padding: 1rem 1.1rem .35rem;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        padding: 14px 16px;
        border-radius: var(--radius-md);
    }
    [data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: var(--radius-sm);
        overflow: hidden;
    }
    .small-label {
        color: #7b8797;
        font-size: .78rem;
        font-weight: 650;
        text-transform: uppercase;
        letter-spacing: .06em;
    }
    .author-card {
        display: grid;
        grid-template-columns: auto 1fr;
        align-items: start;
        gap: 12px 14px;
        margin-top: 16px;
        padding: 16px;
        border: 1px solid #e3ecf7;
        border-radius: 16px;
        background: #f7faff;
    }
    .author-avatar {
        width: 54px;
        height: 54px;
        margin-top: 2px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        color: white;
        background: var(--navy);
        font-weight: 800;
        letter-spacing: .02em;
        object-fit: cover;
        object-position: center 30%;
        border: 1px solid #dce6f2;
    }
    .author-body { min-inline-size: 0; }
    .author-name {
        color: var(--navy);
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: -.01em;
    }
    .author-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 7px;
    }
    .author-chip {
        padding: 4px 9px;
        border: 1px solid #dce6f2;
        border-radius: 999px;
        background: #ffffff;
        color: #42536a;
        font-size: .74rem;
        font-weight: 700;
    }
    .author-headline {
        margin: 9px 0 0;
        color: #5b6b80;
        font-size: .82rem;
        line-height: 1.5;
    }
    .author-link {
        grid-column: 1 / -1;
        display: block;
        padding: 9px 12px;
        border: 1px solid var(--line-strong);
        border-radius: var(--radius-sm);
        background: #ffffff;
        color: var(--blue-dark) !important;
        font-size: .8rem;
        font-weight: 700;
        text-align: center;
        text-decoration: none !important;
        white-space: nowrap;
    }
    .author-link:hover {
        border-color: var(--blue);
        background: #f4f7fb;
    }
    .author-link:focus-visible {
        outline: 2px solid var(--blue);
        outline-offset: 2px;
    }
    .footer-note a {
        color: #315f9f;
        font-weight: 650;
        text-decoration: none;
    }
    /* Kolom Streamlit tidak menumpuk sendiri. Tanpa batas min-width ini
       label panjang dan tabel mendorong kolom tetangganya keluar layar. */
    [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] { min-width: 0; }
    [data-testid="stColumn"] > div { min-width: 0; }
    /* Ikon tautan di samping judul markdown mengganggu tampilan kecil. */
    [data-testid="stMarkdownContainer"] h1 a,
    [data-testid="stMarkdownContainer"] h2 a,
    [data-testid="stMarkdownContainer"] h3 a,
    [data-testid="stMarkdownContainer"] h4 a { display: none; }
    [data-testid="stMetricLabel"] { font-size: .82rem; }
    [data-testid="stMetricValue"] { font-size: 1.7rem; line-height: 1.2; }
    [data-testid="stMetricDelta"] { display: none; }
    @media (max-width: 860px) {
        .hero-inner { grid-template-columns: 1fr; gap: 18px; }
        .hero-logo { max-width: 220px; }
    }
    @media (max-width: 700px) {
        .block-container {
            padding-left: .9rem;
            padding-right: .9rem;
            padding-top: .9rem;
        }
        .hero { padding: 20px 16px; }
        .hero h1 { font-size: 1.7rem; }
        .hero p { font-size: .95rem; }
        .butir-card { padding: 14px; gap: 10px; }
        .author-card { padding: 14px; }
        .intro-card { padding: 18px; }
        /* Di ponsel nama merek disembunyikan agar navigasi tetap satu baris. */
        .brand-name { display: none; }
        /* Semua baris kolom menumpuk menjadi satu kolom, kecuali navigasi atas
           dan nomor soal yang memang harus tetap sebaris. */
        [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: .5rem !important;
        }
        [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
        }
        .st-key-qnav [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
            gap: .25rem !important;
        }
        /* Navigasi ponsel jadi dua baris: logo dan tombol keluar di atas,
           tautan halaman di bawahnya. Tidak ada tautan yang keluar layar. */
        .st-key-topbar [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            align-items: center !important;
            gap: .25rem .3rem !important;
        }
        .stMain .st-key-topbar [data-testid="stColumn"] {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        .stMain .st-key-topbar [data-testid="stColumn"]:first-child {
            margin-inline-end: auto;
        }
        .stMain .st-key-qnav [data-testid="stColumn"] {
            flex: 1 1 0 !important;
            width: auto !important;
        }
        .st-key-topbar div.stButton > button {
            min-height: 34px;
            padding: .2rem .5rem;
            font-size: .78rem;
        }
        .st-key-topbar div.stButton > button p { font-size: .78rem; }
        .st-key-qnav div.stButton > button {
            min-height: 36px;
            padding: .2rem;
            font-size: .82rem;
        }
        /* Tombol selebar kartu supaya mudah ditekan dan tidak berdesakan. */
        div.stButton > button,
        div.stDownloadButton > button { width: 100%; }
        [data-testid="stMetric"] { padding: 12px 14px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Database dan autentikasi
# ---------------------------------------------------------------------
@contextmanager
def db_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def password_digest(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":", 1)
        candidate = password_digest(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


def setting_value(section: str, key: str, env_key: str) -> str | None:
    """Baca Streamlit Secrets hanya bila benar-benar tersedia, lalu environment."""
    try:
        load_fn = getattr(st.secrets, "load_if_toml_exists", None)
        ada_secrets = bool(load_fn()) if callable(load_fn) else bool(st.secrets)
        if ada_secrets:
            value = st.secrets.get(section, {}).get(key)
            if value:
                return str(value)
    except Exception:
        pass
    value = os.getenv(env_key)
    return str(value) if value else None


def init_database() -> None:
    with db_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                total_decimal REAL NOT NULL,
                total_rounded INTEGER NOT NULL,
                answer_count INTEGER NOT NULL,
                model_scenario TEXT,
                model_qwk REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id INTEGER NOT NULL,
                question_no INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                score_decimal REAL NOT NULL,
                score_rounded INTEGER NOT NULL,
                isi REAL,
                organisasi REAL,
                tata_bahasa REAL,
                mekanik REAL,
                FOREIGN KEY(attempt_id) REFERENCES attempts(id) ON DELETE CASCADE,
                UNIQUE(attempt_id, question_no)
            );
            """
        )

    # Admin pertama dibuat melalui Streamlit Secrets atau environment variable.
    admin_username = setting_value("auth", "admin_username", "AES_ADMIN_USERNAME")
    admin_password = setting_value("auth", "admin_password", "AES_ADMIN_PASSWORD")
    admin_name = setting_value("auth", "admin_name", "AES_ADMIN_NAME") or "Administrator"

    if admin_username and admin_password:
        with db_connection() as conn:
            existing = conn.execute(
                "SELECT id, role FROM users WHERE username = ?",
                (admin_username.strip().lower(),),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO users
                    (username, full_name, email, password_hash, role, is_active, created_at)
                    VALUES (?, ?, ?, ?, 'admin', 1, ?)
                    """,
                    (
                        admin_username.strip().lower(),
                        admin_name,
                        "",
                        password_digest(admin_password),
                        now_text(),
                    ),
                )


def create_user(username: str, full_name: str, email: str, password: str) -> tuple[bool, str]:
    username = username.strip().lower()
    full_name = full_name.strip()
    email = email.strip()

    if not re_full_username(username):
        return False, "Username hanya boleh berisi huruf kecil, angka, titik, garis bawah, atau tanda hubung."
    if len(full_name) < 2:
        return False, "Nama lengkap perlu diisi."
    if len(password) < 8:
        return False, "Kata sandi minimal 8 karakter."

    try:
        with db_connection() as conn:
            conn.execute(
                """
                INSERT INTO users
                (username, full_name, email, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 'user', 1, ?)
                """,
                (username, full_name, email, password_digest(password), now_text()),
            )
        return True, "Akun berhasil dibuat. Silakan masuk."
    except sqlite3.IntegrityError:
        return False, "Username sudah digunakan."


def re_full_username(value: str) -> bool:
    import re
    return bool(re.fullmatch(r"[a-z0-9._-]{3,30}", value))


def authenticate(username: str, password: str) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()

    if row is None or not row["is_active"]:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
    }


def update_profile(user_id: int, full_name: str, email: str) -> None:
    with db_connection() as conn:
        conn.execute(
            "UPDATE users SET full_name = ?, email = ? WHERE id = ?",
            (full_name.strip(), email.strip(), user_id),
        )


def list_users() -> pd.DataFrame:
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, username, full_name, email, role, is_active, created_at
            FROM users ORDER BY created_at DESC
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def set_user_active(user_id: int, active: bool) -> None:
    with db_connection() as conn:
        conn.execute(
            "UPDATE users SET is_active = ? WHERE id = ? AND role != 'admin'",
            (1 if active else 0, user_id),
        )


def save_attempt(
    user_id: int,
    result: dict[str, Any],
    responses: list[dict[str, Any]],
    model_scenario: str,
    model_qwk: float | None,
) -> int:
    with db_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO attempts
            (user_id, total_decimal, total_rounded, answer_count, model_scenario, model_qwk, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                float(result["total_desimal"]),
                int(result["total_bulat"]),
                len(responses),
                model_scenario,
                model_qwk,
                now_text(),
            ),
        )
        attempt_id = int(cur.lastrowid)

        for question_no, item in enumerate(responses, start=1):
            # inferensi_aes.prediksi() memakai kunci "skor"/"skor_bulat";
            # kunci Inggris tetap diterima agar pemanggil lama tidak rusak.
            skor = item.get("skor", item.get("score"))
            if skor is None:
                raise KeyError("Item jawaban tidak memiliki skor.")
            skor_bulat = item.get("skor_bulat", item.get("score_bulat", round(float(skor))))
            conn.execute(
                """
                INSERT INTO responses
                (attempt_id, question_no, question_text, answer_text, score_decimal,
                 score_rounded, isi, organisasi, tata_bahasa, mekanik)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    question_no,
                    item["question_text"],
                    item["answer_text"],
                    float(skor),
                    int(skor_bulat),
                    float(item.get("isi", 0)),
                    float(item.get("organisasi", 0)),
                    float(item.get("tata_bahasa", 0)),
                    float(item.get("mekanik", 0)),
                ),
            )
    return attempt_id


def user_attempts(user_id: int) -> pd.DataFrame:
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, total_decimal, total_rounded, answer_count, model_scenario, created_at
            FROM attempts WHERE user_id = ? ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def all_attempts() -> pd.DataFrame:
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.created_at, u.username, u.full_name,
                   a.total_decimal, a.total_rounded, a.answer_count,
                   a.model_scenario, a.model_qwk
            FROM attempts a
            JOIN users u ON u.id = a.user_id
            ORDER BY a.id DESC
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def attempt_record(attempt_id: int) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            """
            SELECT a.*, u.username, u.full_name
            FROM attempts a JOIN users u ON u.id = a.user_id
            WHERE a.id = ?
            """,
            (attempt_id,),
        ).fetchone()
    return dict(row) if row else None


def attempt_responses(attempt_id: int) -> pd.DataFrame:
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT question_no, question_text, answer_text, score_decimal,
                   score_rounded, isi, organisasi, tata_bahasa, mekanik
            FROM responses WHERE attempt_id = ? ORDER BY question_no
            """,
            (attempt_id,),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def admin_export_data() -> pd.DataFrame:
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT a.id AS attempt_id, a.created_at, u.username, u.full_name,
                   a.model_scenario, a.total_decimal, a.total_rounded,
                   r.question_no, r.question_text, r.answer_text,
                   r.score_decimal, r.score_rounded, r.isi, r.organisasi,
                   r.tata_bahasa, r.mekanik
            FROM attempts a
            JOIN users u ON u.id = a.user_id
            JOIN responses r ON r.attempt_id = a.id
            ORDER BY a.id DESC, r.question_no
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


# ---------------------------------------------------------------------
# Memuat paket model. Encoder bersifat lazy: bobot Hugging Face baru
# diunduh ketika jawaban pertama kali dinilai.
# ---------------------------------------------------------------------
def download_model_from_github(model_file: Path) -> str | None:
    """Ambil paket model penelitian dari folder hasil notebook yang tercatat di log ekspor."""
    if model_file.exists() and model_file.stat().st_size > 0:
        return None

    api_path = urllib.parse.quote(MODEL_GITHUB_PATH, safe="/")
    url = f"https://api.github.com/repos/{MODEL_GITHUB_REPO}/contents/{api_path}?ref=main"
    headers = {
        "Accept": "application/vnd.github.raw+json",
        "User-Agent": "RuangNilai-AES-Streamlit",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = setting_value("github", "token", "GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
        except urllib.error.HTTPError as api_exc:
            if api_exc.code == 403 and not token:
                raw_url = f"https://raw.githubusercontent.com/{MODEL_GITHUB_REPO}/main/{api_path}"
                raw_req = urllib.request.Request(raw_url, headers={"User-Agent": "RuangNilai-AES-Streamlit"}, method="GET")
                with urllib.request.urlopen(raw_req, timeout=90) as response:
                    payload = response.read()
            else:
                raise
        if not payload:
            return "GitHub mengembalikan file kosong untuk model_terbaik.pkl."
        # GitHub dapat mengirim bytes mentah atau objek JSON berisi base64.
        if payload[:1] == b"{":
            try:
                body = json.loads(payload.decode("utf-8"))
                payload = base64.b64decode(body.get("content", ""), validate=False)
            except Exception:
                return "Respons GitHub tidak berisi konten model yang dapat dibaca."
        # Pickle protocol modern diawali byte 0x80. Pemeriksaan ini mencegah
        # halaman HTML/JSON error tersimpan sebagai file model.
        if len(payload) < 1024 or payload[:1] != b"\x80":
            return "Respons GitHub bukan berkas pickle yang valid. Periksa path dan akses repository."
        model_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = model_file.with_name(model_file.name + ".download")
        temp_file.write_bytes(payload)
        temp_file.replace(model_file)
        return None
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            return (
                f"GitHub menolak akses (HTTP {exc.code}). Jika repository bersifat privat, "
                "tambahkan token dengan izin membaca repository pada Streamlit Secrets bagian [github] token. "
                "Jika repository publik, pastikan file masih berada di folder hasil-running yang tercatat."
            )
        return f"Gagal mengambil model dari GitHub (HTTP {exc.code})."
    except Exception as exc:
        return f"Tidak dapat menghubungi GitHub: {type(exc).__name__}: {exc}"


@st.cache_resource(show_spinner=False)
def _load_model_bundle_cached(model_path: str, inference_path: str, model_mtime_ns: int, model_size: int):
    model_file = Path(model_path)
    inference_file = Path(inference_path)
    import importlib.util

    spec = importlib.util.spec_from_file_location("inferensi_aes_runtime", inference_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("Modul inferensi tidak dapat dibaca.")
    aes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aes)

    paket = aes.muat_paket(str(model_file))
    required = {
        "models", "model_names", "max_len", "y_cols", "rubrik_maks",
        "nama_fitur_numerik", "scaler_mean", "scaler_scale", "fw",
        "coef", "intercept", "cutpoints", "kunci_teks", "soal_teks",
    }
    missing = required.difference(paket.keys())
    if missing:
        raise ValueError(f"Struktur paket model tidak lengkap: {', '.join(sorted(missing))}")
    if paket.get("skenario") != "S3 Hybrid":
        raise ValueError(f"Model yang ditemukan bukan S3 Hybrid, melainkan {paket.get('skenario', 'tidak diketahui')}.")
    if len(paket.get("soal_teks", [])) != 10:
        raise ValueError("Paket model tidak memuat 10 soal sesuai rancangan aplikasi.")

    encoder = aes.buat_encoder(paket, batch_size=16)
    return paket, encoder, aes


# Bobot BGE-M3 dan IndoELECTRA dimuat di latar belakang supaya halaman
# penilaian langsung terbuka. Pemuatan hanya sekali per proses; tombol kirim
# cukup menunggu proses ini selesai, bukan memuat ulang dari awal.
_MODEL_WARMUP_LOCK = threading.Lock()
_MODEL_WARMUP_SELESAI = threading.Event()
_MODEL_WARMUP_GAGAL: list[str] = []
_MODEL_WARMUP_DIMULAI = False


def siapkan_model_latar(paket: dict[str, Any], encoder) -> None:
    """Mulai memuat bobot encoder di latar belakang tanpa menahan halaman."""
    global _MODEL_WARMUP_DIMULAI
    if os.getenv("AES_WARMUP_MODELS", "1") == "0":
        return
    with _MODEL_WARMUP_LOCK:
        if _MODEL_WARMUP_DIMULAI:
            return
        _MODEL_WARMUP_DIMULAI = True
    nama_model = list(paket.get("models", []))

    def kerja() -> None:
        try:
            for nama in nama_model:
                encoder(nama, ["warmup jawaban esai"])
        except Exception as exc:
            _MODEL_WARMUP_GAGAL.append(f"{type(exc).__name__}: {exc}")
        finally:
            _MODEL_WARMUP_SELESAI.set()

    threading.Thread(target=kerja, name="aes-warmup", daemon=True).start()


def tunggu_model_siap(status=None) -> None:
    """Tunggu pemanasan selesai; `status` menerima teks progres berkala."""
    if os.getenv("AES_WARMUP_MODELS", "1") == "0":
        return
    mulai = time.monotonic()
    while not _MODEL_WARMUP_SELESAI.wait(0.5):
        if status is not None:
            status(
                "Menyiapkan mesin penilaian (memuat bobot BGE-M3 & IndoELECTRA). "
                f"Sudah {time.monotonic() - mulai:.0f} detik..."
            )


def status_model_html(paket: dict[str, Any]) -> str:
    """Pil status mesin penilaian: siap, sedang disiapkan, atau gagal."""
    skenario = paket.get("skenario", "S3 Hybrid")
    if _MODEL_WARMUP_GAGAL:
        return (
            '<span class="status-pill is-failed"><span class="status-dot"></span>'
            f'Mesin penilaian gagal disiapkan · {skenario}</span>'
        )
    if os.getenv("AES_WARMUP_MODELS", "1") == "0" or _MODEL_WARMUP_SELESAI.is_set():
        return (
            '<span class="status-pill"><span class="status-dot"></span>'
            f'Model siap · {skenario}</span>'
        )
    return (
        '<span class="status-pill is-pending"><span class="status-dot"></span>'
        f'Menyiapkan mesin penilaian di latar belakang · {skenario}</span>'
    )


def tampilkan_loading_awal() -> None:
    """Pop-up animasi sekali per sesi saat aplikasi pertama kali dibuka."""
    if st.session_state.get("_loading_awal_ditampilkan"):
        return
    st.session_state["_loading_awal_ditampilkan"] = True
    st.markdown(
        '<div class="load-veil"><div class="load-veil-card">'
        '<div class="load-ring"></div>'
        '<div class="load-text">Menyiapkan Ruang Nilai…</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def load_model_bundle(model_path: str, inference_path: str):
    model_file = Path(model_path)
    inference_file = Path(inference_path)

    if not inference_file.exists():
        return None, None, None, f"File inferensi tidak ditemukan: {inference_file.name}"

    if not model_file.exists():
        download_error = download_model_from_github(model_file)
        if download_error:
            return None, None, None, download_error

    try:
        stat = model_file.stat()
        paket, encoder, aes = _load_model_bundle_cached(
            str(model_file), str(inference_file), stat.st_mtime_ns, stat.st_size
        )
        return paket, encoder, aes, None
    except Exception as exc:
        return None, None, None, f"{type(exc).__name__}: {exc}"


def model_qwk(paket: dict[str, Any] | None) -> float | None:
    if not paket:
        return None
    value = paket.get("evaluasi_cv", {}).get("QWK")
    try:
        return float(value) if value is not None else STATIC_MODEL_RESULTS["S3 Hybrid"]["QWK"]
    except (TypeError, ValueError):
        return STATIC_MODEL_RESULTS["S3 Hybrid"]["QWK"]


def format_number(value: float, digits: int = 4, suffix: str = "") -> str:
    """Format angka dengan koma desimal gaya Indonesia."""
    return f"{float(value):.{digits}f}".replace(".", ",") + suffix


def format_integer(value: int) -> str:
    """Format ribuan dengan titik gaya Indonesia (2590 -> 2.590)."""
    return f"{int(value):,}".replace(",", ".")


# Rentang perkiraan skor diturunkan dari galat model pada data evaluasi, bukan
# angka perkiraan: MAE 0,62 poin per butir (skala 0-10) dan RMSE 0,87 poin per
# butir. Untuk total 10 butir, galat tiap butir dianggap saling bebas sehingga
# batasnya 0,87 x akar(10) = 2,7 poin pada skala 0-100.
_MAE_BUTIR = STATIC_MODEL_RESULTS["S3 Hybrid"]["MAE"]
_RMSE_BUTIR = STATIC_MODEL_RESULTS["S3 Hybrid"]["RMSE"]
MARGIN_BUTIR = round(_MAE_BUTIR, 1)
MARGIN_TOTAL = round(_RMSE_BUTIR * (10 ** 0.5), 1)


def rentang_skor(nilai: float, margin: float, maksimum: float = 100.0) -> str:
    """Teks rentang estimasi seperti '88,5–93,9' dengan batas 0 sampai `maksimum`."""
    bawah = max(0.0, float(nilai) - margin)
    atas = min(maksimum, float(nilai) + margin)
    return f"{format_number(bawah, 1)}–{format_number(atas, 1)}"


def kartu_rentang_html(nilai: float, margin: float, maksimum: float = 100.0, satuan: str = "dari 100") -> str:
    """Kartu '91,2 ± 2,7' beserta rentang dan penanda bahwa ini estimasi model."""
    return (
        '<div class="estimate-card">'
        '<div class="estimate-label">Perkiraan skor model</div>'
        f'<div class="estimate-value">{format_number(nilai, 1)} <span>± {format_number(margin, 1)}</span></div>'
        f'<div class="estimate-range">Rentang {rentang_skor(nilai, margin, maksimum)} {satuan}. '
        "Angka ini estimasi model, bukan nilai pasti.</div>"
        "</div>"
    )


def kartu_butir_html(no: int, skor: float, rubrik: dict[str, Any]) -> str:
    """Kartu satu soal: skor 0–10, rentang perkiraan, dan skor tiap aspek rubrik."""
    aspek = []
    for kunci, label in RUBRIC_LABELS.items():
        maks = RUBRIC_MAX[kunci]
        nilai = min(max(float(rubrik.get(kunci) or 0.0), 0.0), float(maks))
        aspek.append(
            f'<div class="rubrik-item" title="{RUBRIC_HINT[kunci]}">'
            f'<div class="rubrik-top"><span>{label}</span>'
            f'<strong>{format_number(nilai, 2)}<em>/{maks}</em></strong></div>'
            f'<div class="rubrik-bar"><i style="width:{nilai / maks * 100:.0f}%"></i></div>'
            f'<div class="rubrik-hint">{RUBRIC_HINT[kunci]}</div>'
            "</div>"
        )
    return (
        '<div class="butir-card">'
        f'<div class="butir-head"><span class="butir-no">Soal {no}</span>'
        f'<span class="butir-skor">{format_number(skor, 1)}<small>/10</small></span>'
        f'<span class="butir-range">perkiraan {rentang_skor(skor, MARGIN_BUTIR, 10.0)}</span></div>'
        f'<div class="rubrik-grid">{"".join(aspek)}</div>'
        "</div>"
    )


def render_keterangan_rubrik() -> None:
    """Keterangan skala dan arti empat aspek rubrik yang tampil di tiap soal."""
    st.caption(
        "Tiap soal bernilai 0–10. Nilainya gabungan empat aspek rubrik: Isi 0–4, "
        "Organisasi 0–2, Tata bahasa 0–2, dan Mekanik 0–2."
    )
    with st.expander("Arti skor tiap aspek rubrik"):
        st.markdown(
            "\n".join(
                f"- **{RUBRIC_LABELS[kunci]} (0–{RUBRIC_MAX[kunci]}):** {RUBRIC_HINT[kunci]}"
                for kunci in RUBRIC_LABELS
            )
            + "\n- **Skor soal 0–10** adalah jumlah keempat aspek. Nilai 10 berarti "
            "keempat aspek mencapai maksimum."
        )


def kolom_rentang_total(frame: pd.DataFrame) -> pd.Series:
    """Kolom teks rentang total per baris, mis. '88,5–93,9'."""
    return frame["total_decimal"].apply(
        lambda nilai: rentang_skor(float(nilai), MARGIN_TOTAL) if pd.notna(nilai) else "—"
    )


def kolom_rentang_butir(frame: pd.DataFrame) -> pd.Series:
    """Kolom teks rentang per butir (skala 0–10) per baris, mis. '8,4–9,6'."""
    return frame["score_decimal"].apply(
        lambda nilai: rentang_skor(float(nilai), MARGIN_BUTIR, 10.0) if pd.notna(nilai) else "—"
    )


def render_penjelasan_rentang() -> None:
    """Penjelasan singkat cara membaca rentang perkiraan skor di halaman hasil."""
    with st.expander("Cara membaca rentang perkiraan skor"):
        st.markdown(
            "**Angka tengah** adalah prediksi model, sedangkan **±** adalah perkiraan selisih "
            "tipikal model pada data evaluasi. Skor sebenarnya kemungkinan besar berada "
            "di dalam rentang tersebut.",
        )
        st.markdown(
            f"- **Per butir (skala 0–10):** MAE model {format_number(_MAE_BUTIR, 2)} poin, "
            f"jadi selisih tipikal terhadap nilai guru sekitar {format_number(_MAE_BUTIR, 2)} "
            f"poin dan ditampilkan sebagai ± {format_number(MARGIN_BUTIR, 1)}.\n"
            f"- **Total 10 butir (skala 0–100):** perkiraan selisih tiap butir digabung, yaitu RMSE per "
            f"butir {format_number(_RMSE_BUTIR, 2)} × √10 = ± {format_number(MARGIN_TOTAL, 1)} poin.\n"
            "- **Bukan batas mutlak.** Selisih di luar rentang masih mungkin terjadi; "
            "rentang membantu menilai seberapa besar ketidakpastian, bukan menjamin "
            "nilai guru akan sama.\n"
            f"- **Dasar kesepakatan:** QWK {format_number(STATIC_MODEL_RESULTS['S3 Hybrid']['QWK'], 4)} "
            "dengan penilai manusia, jadi hasil tetap perlu ditinjau guru."
        )


# ---------------------------------------------------------------------
# Komponen tabel & grafik aman-pyarrow + referensi skor asli dataset
# ---------------------------------------------------------------------
CHART_BIRU = "#1f5f9e"
CHART_BIRU_MUDA = "#4f9bd9"
CHART_BIRU_PUCAT = "#9ec9ea"


def tampilkan_tabel(data: Any, **kwargs: Any) -> None:
    """Tampilkan DataFrame atau Styler; otomatis fallback ke HTML rapi jika pyarrow gagal dimuat."""
    try:
        st.dataframe(data, **kwargs)
        return
    except Exception:
        pass
    try:
        if hasattr(data, "hide") and hasattr(data, "to_html"):
            tabel_html = data.hide(axis="index").to_html()
        elif isinstance(data, pd.DataFrame):
            tabel_html = data.to_html(index=False, border=0, classes="rn-fallback-table")
        else:
            raw_df = getattr(data, "data", pd.DataFrame(data))
            tabel_html = pd.DataFrame(raw_df).to_html(index=False, border=0, classes="rn-fallback-table")
    except Exception:
        raw_df = getattr(data, "data", data)
        tabel_html = pd.DataFrame(raw_df).to_html(index=False, border=0)
    gaya = (
        "<style>"
        ".rn-table-wrap{overflow-x:auto;margin:0.5rem 0 1rem 0;border:1px solid #e2e8f0;border-radius:10px;}"
        ".rn-table-wrap table{width:100%;border-collapse:collapse;font-size:0.9rem;background:#fff;}"
        ".rn-table-wrap th{background:#f8fafc;color:#1e293b;font-weight:600;text-align:left;padding:0.6rem 0.75rem;border-bottom:1px solid #e2e8f0;white-space:nowrap;}"
        ".rn-table-wrap td{padding:0.55rem 0.75rem;border-bottom:1px solid #f1f5f9;color:#334155;}"
        ".rn-table-wrap tr:last-child td{border-bottom:none;}"
        "</style>"
    )
    st.markdown(f'{gaya}<div class="rn-table-wrap">{tabel_html}</div>', unsafe_allow_html=True)


def _html_bar_fallback(frame: pd.DataFrame, warna_daftar: list[str]) -> str:
    """Render grafik batang HTML ringan saat pyarrow/vega tidak tersedia."""
    if frame.empty:
        return ""
    kolom_numerik = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if not kolom_numerik:
        return ""
    maks = max(float(frame[kolom_numerik].max().max()), 1e-6)
    if maks <= 1.05:
        atas = 1.0
    elif maks <= 10.5:
        atas = 10.0
    elif maks <= 100.5:
        atas = 100.0
    else:
        atas = maks
    baris_html: list[str] = []
    for idx_label, row in frame.iterrows():
        label = html.escape(str(idx_label))
        batang_seri = []
        for idx_c, kol in enumerate(kolom_numerik):
            val = float(row[kol] or 0.0)
            pct = max(0.0, min(100.0, (val / atas) * 100.0))
            warna = warna_daftar[idx_c % len(warna_daftar)]
            ket_seri = f"{html.escape(str(kol))}: " if len(kolom_numerik) > 1 else ""
            batang_seri.append(
                f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
                f'<div style="flex:1;background:#eef2f7;border-radius:6px;height:14px;overflow:hidden;">'
                f'<div style="width:{pct:.1f}%;background:{warna};height:100%;border-radius:6px;"></div></div>'
                f'<span style="font-size:0.8rem;color:#334155;min-width:68px;text-align:right;">{ket_seri}{val:.2f}</span>'
                f"</div>"
            )
        baris_html.append(
            f'<div style="margin-bottom:8px;">'
            f'<div style="font-size:0.82rem;font-weight:600;color:#1e293b;margin-bottom:2px;">{label}</div>'
            f'{"".join(batang_seri)}</div>'
        )
    return (
        '<div style="padding:12px 14px;border:1px solid #e2e8f0;border-radius:10px;background:#ffffff;margin-bottom:8px;">'
        + "".join(baris_html)
        + "</div>"
    )


def aman_bar_chart(frame: pd.DataFrame, height: int = 260, color: Any = None) -> None:
    """Tampilkan st.bar_chart; fallback ke grafik batang HTML jika pyarrow gagal."""
    try:
        st.bar_chart(frame, height=height, color=color)
    except Exception:
        warna = color if isinstance(color, list) else [color or CHART_BIRU]
        st.markdown(_html_bar_fallback(frame, warna), unsafe_allow_html=True)


def aman_line_chart(data: Any, height: int = 250, color: Any = None) -> None:
    """Tampilkan st.line_chart; fallback ke grafik batang HTML jika pyarrow gagal."""
    try:
        st.line_chart(data, height=height, color=color)
    except Exception:
        df = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
        st.markdown(_html_bar_fallback(df, [color or CHART_BIRU]), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def muat_skor_referensi() -> dict[str, Any]:
    """Muat peta referensi skor asli guru dari dataset penelitian (jika tersedia)."""
    if not REFERENSI_SKOR_PATH.exists():
        return {"by_hash": {}, "by_id": {}}
    try:
        return json.loads(REFERENSI_SKOR_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"by_hash": {}, "by_id": {}}


def _hash_jawaban_soal(no_soal: int, teks: str) -> str:
    bersih = re.sub(r"\s+", " ", str(teks)).strip().lower()
    return hashlib.sha1(f"{no_soal}:{bersih}".encode("utf-8")).hexdigest()[:16]


def cari_skor_asli_soal(
    no_soal: int,
    jawaban: str,
    eksplisit: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Kembalikan skor asli guru {skor, isi, organisasi, tata_bahasa, mekanik} bila tersedia."""
    if eksplisit and eksplisit.get("skor") is not None:
        try:
            return {
                "skor": float(eksplisit["skor"]),
                "isi": float(eksplisit["isi"]) if eksplisit.get("isi") is not None else None,
                "organisasi": float(eksplisit["organisasi"]) if eksplisit.get("organisasi") is not None else None,
                "tata_bahasa": float(eksplisit["tata_bahasa"]) if eksplisit.get("tata_bahasa") is not None else None,
                "mekanik": float(eksplisit["mekanik"]) if eksplisit.get("mekanik") is not None else None,
            }
        except (TypeError, ValueError):
            pass
    if not str(jawaban).strip():
        return None
    ref = muat_skor_referensi().get("by_hash", {})
    cocok = ref.get(_hash_jawaban_soal(no_soal, jawaban))
    if isinstance(cocok, dict) and cocok.get("skor") is not None:
        return {
            "skor": float(cocok["skor"]),
            "isi": float(cocok["isi"]) if cocok.get("isi") is not None else None,
            "organisasi": float(cocok["organisasi"]) if cocok.get("organisasi") is not None else None,
            "tata_bahasa": float(cocok["tata_bahasa"]) if cocok.get("tata_bahasa") is not None else None,
            "mekanik": float(cocok["mekanik"]) if cocok.get("mekanik") is not None else None,
        }
    return None


def grafik_bandingkan_model() -> None:
    """Batang QWK dan Gwet AC2 untuk tiga skenario representasi teks."""
    frame = pd.DataFrame(
        [
            {
                "Skenario": nama,
                "QWK": metrik["QWK"],
                "AC2 kuadratik": metrik["AC2_q"],
                "AC2 linear": metrik["AC2_l"],
            }
            for nama, metrik in STATIC_MODEL_RESULTS.items()
        ]
    ).set_index("Skenario")
    aman_bar_chart(frame, height=300, color=[CHART_BIRU, CHART_BIRU_MUDA, CHART_BIRU_PUCAT])
    st.caption(
        "Perbandingan QWK dan Gwet AC2 antar skenario. Semakin tinggi semakin baik; "
        "S3 Hybrid dipakai aplikasi karena QWK tuned tertinggi."
    )


def grafik_skor_butir(nomor: list[int], skor: list[float]) -> None:
    """Batang skor tiap butir soal pada skala 0-10."""
    if not nomor:
        return
    frame = pd.DataFrame({"Soal": [f"S{int(n)}" for n in nomor], "Skor": skor}).set_index("Soal")
    aman_bar_chart(frame, height=260, color=CHART_BIRU)
    st.caption(
        "Skor tiap butir pada skala 0–10. Batang yang lebih pendek menandakan butir "
        "yang perlu ditinjau ulang."
    )


def grafik_capaian_rubrik(rows: list[dict[str, Any]]) -> None:
    """Capaian rata-rata empat aspek rubrik dibanding skor maksimumnya."""
    if not rows:
        return
    frame = pd.DataFrame(
        [
            {
                "Aspek": RUBRIC_LABELS[kunci],
                "Capaian (%)": 100.0
                * sum(float(row.get(kunci) or 0) for row in rows)
                / (RUBRIC_MAX[kunci] * len(rows)),
            }
            for kunci in RUBRIC_LABELS
        ]
    ).set_index("Aspek")
    aman_bar_chart(frame, height=250, color=CHART_BIRU_MUDA)
    st.caption("Capaian rata-rata tiap aspek rubrik dibanding skor maksimumnya.")


def grafik_tren_nilai(data: pd.DataFrame) -> None:
    """Garis nilai total dari pengerjaan paling lama ke paling baru."""
    if data.empty:
        return
    frame = data.sort_values("id").copy()
    frame["Pengerjaan"] = frame["id"].apply(lambda nilai: f"#{int(nilai)}")
    aman_line_chart(frame.set_index("Pengerjaan")["total_rounded"], height=250, color=CHART_BIRU)
    st.caption("Nilai total tiap pengerjaan dari waktu ke waktu.")


def grafik_distribusi_nilai(data: pd.DataFrame) -> None:
    """Batang jumlah paket per rentang nilai total."""
    if data.empty:
        return
    batas = [0, 60, 70, 80, 90, 100.01]
    label = ["<60", "60–69", "70–79", "80–89", "90–100"]
    kelompok = pd.cut(
        data["total_rounded"].astype(float), bins=batas, labels=label, right=False
    )
    hitung = kelompok.value_counts().reindex(label, fill_value=0)
    frame = pd.DataFrame(
        {"Rentang nilai": hitung.index.astype(str), "Jumlah paket": hitung.to_numpy()}
    ).set_index("Rentang nilai")
    aman_bar_chart(frame, height=260, color=CHART_BIRU)
    st.caption("Sebaran nilai total dari seluruh pengerjaan yang tersimpan.")


def author_card_html() -> str:
    nim_chip = (
        f'<span class="author-chip">NIM {AUTHOR["nim"]}</span>' if AUTHOR["nim"] else ""
    )
    foto = _asset_data_uri("foto_arraffi.png")
    avatar = (
        f'<img class="author-avatar" src="{foto}" alt="Foto {AUTHOR["nama"]}">'
        if foto
        else '<div class="author-avatar">AA</div>'
    )
    # Sengaja satu baris: HTML multi-baris yang menjorok di dalam markdown
    # Streamlit akan dianggap blok kode, bukan elemen HTML.
    return (
        f'<div class="author-card">{avatar}'
        f'<div class="author-body"><div class="author-name">{AUTHOR["nama"]}</div>'
        f'<div class="author-meta">{nim_chip}'
        f'<span class="author-chip">{AUTHOR["prodi"]}</span>'
        f'<span class="author-chip">{AUTHOR["fakultas"]}</span>'
        '<span class="author-chip">UTM</span></div>'
        f'<p class="author-headline">“{AUTHOR["headline"]}”</p></div>'
        f'<a class="author-link" href="{AUTHOR["linkedin"]}" target="_blank" rel="noopener">LinkedIn ↗</a>'
        '</div>'
    )


# ---------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------
def go(page: str) -> None:
    st.session_state["page"] = page
    st.rerun()


def start_guest_trial() -> None:
    """Masuk mode uji coba guru: tanpa akun dan tanpa menyimpan ke database."""
    st.session_state["guest"] = True
    st.session_state.pop("trial_result", None)
    st.session_state.pop("guest_gate", None)
    st.session_state.pop("draft_answers", None)
    st.session_state.pop("assessment_question", None)
    for idx in range(1, 11):
        st.session_state.pop(f"answer_{idx}", None)
    go("assessment")


def require_account(action: str) -> None:
    """Tandai aksi yang butuh akun supaya halaman menampilkan ajakan daftar/masuk."""
    st.session_state["guest_gate"] = action
    st.rerun()


def current_user() -> dict[str, Any] | None:
    return st.session_state.get("user")


def render_topbar() -> None:
    """Bungkus navigasi dalam kontainer berkunci agar gayanya terpisah."""
    with st.container(key="topbar"):
        _render_topbar_row()


def _render_topbar_row() -> None:
    user = current_user()
    guest = bool(st.session_state.get("guest", False))
    if user is None:
        nav_items = [
            ("Tentang", "about"),
            ("Masuk", "login"),
            ("Daftar", "register"),
        ]
    elif user["role"] == "admin":
        nav_items = [
            ("Dashboard", "admin_dashboard"),
            ("Hasil", "admin_results"),
            ("Pengguna", "admin_users"),
            ("Model", "admin_model"),
        ]
    else:
        nav_items = [
            ("Dashboard", "dashboard"),
            ("Penilaian", "assessment"),
            ("Riwayat", "history"),
            ("Profil", "profile"),
        ]

    show_trial = user is None
    cols = st.columns(
        [2.3]
        + [1] * len(nav_items)
        + ([1.5] if show_trial else [])
        + ([1.15] if user or guest else [])
    )
    with cols[0]:
        if st.button("Ruang Nilai", key="nav_brand", use_container_width=True):
            go("home")

    for idx, (label, page) in enumerate(nav_items, start=1):
        with cols[idx]:
            active = st.session_state.get("page", "home") == page
            if st.button(
                label,
                key=f"nav_{page}",
                type="primary" if active else "secondary",
            ):
                go(page)

    if show_trial:
        with cols[1 + len(nav_items)]:
            if st.button(
                "Coba sekarang",
                key="nav_trial",
                type="primary",
                use_container_width=True,
            ):
                start_guest_trial()

    if user:
        with cols[-1]:
            if st.button("Keluar", key="nav_logout", use_container_width=True):
                st.session_state.pop("user", None)
                st.session_state.pop("last_attempt_id", None)
                go("home")
    elif guest:
        with cols[-1]:
            if st.button("Keluar", key="nav_guest_exit", use_container_width=True):
                st.session_state.pop("guest", None)
                st.session_state.pop("trial_result", None)
                st.session_state.pop("guest_gate", None)
                for idx in range(1, 11):
                    st.session_state.pop(f"answer_{idx}", None)
                st.session_state.pop("draft_answers", None)
                st.session_state.pop("assessment_question", None)
                go("home")

    st.markdown('<div class="topline"></div>', unsafe_allow_html=True)


def render_footer() -> None:
    nim_text = f" · NIM {AUTHOR['nim']}" if AUTHOR["nim"] else ""
    st.markdown(
        f"""
        <div class="footer">
            <div class="footer-brand">
                <strong>Ruang Nilai</strong>
                <span>Prototipe penelitian penilaian esai otomatis</span>
                <span class="footer-build">Build {APP_BUILD}</span>
            </div>
            <div class="footer-meta">
                <span>{AUTHOR["nama"]}{nim_text}</span>
                <span>{AUTHOR["prodi"]} · {AUTHOR["fakultas"]} · {AUTHOR["kampus"]}</span>
                <span class="footer-disclaimer">Skor dari sistem adalah estimasi model. Guru tetap perlu meninjau sebelum dipakai sebagai keputusan akhir.</span>
                <span><a href="{AUTHOR["linkedin"]}" target="_blank" rel="noopener">LinkedIn</a> · Tugas Akhir 2026</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing() -> None:
    logo_ruang = _asset_data_uri("logo_ruang_nilai_lengkap.png")
    brand_panel = (
        f'<div class="hero-logo"><img src="{logo_ruang}" alt="Logo Ruang Nilai — Essay Scoring Project"></div>'
        if logo_ruang
        else ""
    )
    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-inner">
                <div class="hero-copy">
                    <span class="eyebrow">Prototipe penelitian · Penilaian esai Bahasa Indonesia</span>
                    <h1>Nilai esai Bahasa Indonesia secara <span>otomatis.</span></h1>
                    <p>
                        Ruang Nilai memberi skor tiap jawaban esai pada empat aspek rubrik.
                        Model dilatih dari 2.590 jawaban yang sudah dinilai guru. Setiap skor
                        tampil dengan rentang perkiraan, jadi guru tetap bisa meninjaunya.
                    </p>
                </div>
                {brand_panel}
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    logo_utm = _asset_data_uri("logo_utm.png")
    logo_ft = _asset_data_uri("logo_fakultas_teknik.png")
    st.markdown(
        f"""
        <section class="intro-panel">
            <div class="intro-grid">
                <article class="intro-card">
                    <div class="brand-lockup">
                        <img src="{logo_utm}" alt="Logo Universitas Trunojoyo Madura">
                        <img src="{logo_ft}" alt="Logo Fakultas Teknik Universitas Trunojoyo Madura">
                        <span class="si-badge"><strong>Sistem Informasi</strong><small>Universitas Trunojoyo Madura</small></span>
                    </div>
                    <div>
                        <div class="intro-kicker">Tugas Akhir S1 Sistem Informasi · 2026</div>
                        <h2>Ruang Nilai: Penilaian Esai Otomatis Bahasa Indonesia</h2>
                        <p class="intro-copy">
                            Dikembangkan oleh <strong>{AUTHOR["nama"]}</strong> sebagai Tugas Akhir
                            {AUTHOR["prodi"]}, {AUTHOR["fakultas"]}, {AUTHOR["kampus"]}. Aplikasi ini
                            membantu guru memberi skor jawaban esai siswa. Ejaan, tanda baca, dan
                            susunan kalimat asli siswa dipakai apa adanya.
                        </p>
                        {author_card_html()}
                    </div>
                    <ul class="intro-tags">
                        <li>Embedding: BGE-M3 + IndoELECTRA</li>
                        <li>Regresi: Ridge</li>
                        <li>Keluaran: skor 0–10 per soal</li>
                    </ul>
                </article>
                <article class="intro-card">
                    <div>
                        <div class="intro-kicker">Ringkasan metode</div>
                        <h2>Dua representasi teks, satu skor rubrik</h2>
                    </div>
                    <p class="intro-copy">
                        Setiap jawaban diubah menjadi dua vektor: <strong>BGE-M3</strong> dan
                        <strong>IndoELECTRA</strong>. Model menambahkan fitur bentuk tulisan,
                        kemiripan dengan kunci jawaban, dan nomor soal. Regresi Ridge memakai semua
                        fitur itu untuk memprediksi empat aspek rubrik sekaligus skor tiap soal.
                    </p>
                    <div class="mini-stats">
                        <div class="mini-stat"><span>Jawaban</span><strong>{format_integer(DATASET_INFO["jawaban"])}</strong></div>
                        <div class="mini-stat"><span>Peserta</span><strong>{DATASET_INFO["peserta"]}</strong></div>
                        <div class="mini-stat"><span>QWK tuned</span><strong>{format_number(STATIC_MODEL_RESULTS["S3 Hybrid"]["QWK"])}</strong></div>
                        <div class="mini-stat"><span>Rubrik</span><strong>4 aspek</strong></div>
                    </div>
                </article>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        trial_left, trial_right = st.columns([1.7, 1], gap="large")
        with trial_left:
            st.markdown(
                """
                <div class="section-kicker">Untuk guru</div>
                <h3>Coba nilai 10 soal tanpa akun</h3>
                <p class="subtle">
                    Masuk sebagai penguji tamu, lalu isi jawaban 10 soal. Halaman hasil
                    menampilkan skor setiap soal, empat aspek rubrik, dan nilai total.
                    Hasil uji coba tidak disimpan. Untuk menyimpan, mengunduh, atau menilai
                    siswa berikutnya, Anda perlu akun.
                </p>
                """,
                unsafe_allow_html=True,
            )
        with trial_right:
            if st.button("Mulai uji coba guru", type="primary", use_container_width=True):
                start_guest_trial()
            st.caption("Tanpa akun · tanpa menyimpan data · 10 soal")
    left, right = st.columns(2, gap="large")
    with left:
        if st.button("Mulai menggunakan aplikasi", use_container_width=True):
            go("login")
    with right:
        if st.button("Pelajari penelitian", use_container_width=True):
            go("about")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card(
            "Jawaban penelitian",
            format_integer(DATASET_INFO["jawaban"]),
            f'{DATASET_INFO["peserta"]} peserta × {DATASET_INFO["soal"]} soal',
        )
    with c2:
        stat_card("Model terpilih", "S3 Hybrid", "BGE-M3 + IndoELECTRA")
    with c3:
        stat_card(
            "QWK tuned",
            format_number(STATIC_MODEL_RESULTS["S3 Hybrid"]["QWK"]),
            "Validasi silang bersarang 5×5",
        )
    with c4:
        stat_card("Dimensi rubrik", "4", "Isi, organisasi, bahasa, mekanik")

    st.markdown('<div class="section-kicker">Alur penggunaan</div>', unsafe_allow_html=True)
    st.subheader("Tiga langkah dari jawaban ke hasil penilaian")
    a, b, c = st.columns(3, gap="medium")
    with a:
        st.markdown(
            """
            <div class="surface">
                <div class="step-number">01</div>
                <h3>Masuk atau buat akun</h3>
                <p class="subtle">Pengguna masuk dengan akun sendiri. Admin melihat seluruh hasil yang masuk.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="surface">
                <div class="step-number">02</div>
                <h3>Isi 10 soal</h3>
                <p class="subtle">Satu soal tampil setiap kali. Jawaban tersimpan selama sesi dan bisa diperiksa sebelum dikirim.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            """
            <div class="surface">
                <div class="step-number">03</div>
                <h3>Tinjau hasil</h3>
                <p class="subtle">Tiap soal mendapat skor 0–10 dan skor empat aspek rubrik. Nilai total dihitung dari 10 soal.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-kicker">Dasar model</div>', unsafe_allow_html=True)
    st.subheader("Mengapa S3 Hybrid yang dipakai")
    st.markdown(
        """
        <div class="surface">
            <p>
                S3 Hybrid mendapat QWK 0,7250 pada evaluasi tuned. Nilai ini tertinggi di
                antara tiga skenario yang diuji. Uji bootstrap menunjukkan S3 berbeda dari
                S2, tetapi belum berbeda secara meyakinkan dari S1 BGE-M3.
            </p>
            <p class="subtle">
                S3 dipakai sebagai model utama sesuai aturan pemilihan pada notebook.
                Klaim keunggulannya dibatasi oleh hasil uji statistik tersebut.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.info(
            "Paket S3 Hybrid akan diambil otomatis dari folder hasil eksperimen GitHub saat "
            "admin membuka informasi model atau pengguna memulai penilaian."
        )


def batang_sederhana(items: list[dict[str, Any]], nilai_max: float, keterangan: str = "") -> None:
    """Batang horizontal sederhana tanpa library grafik, aman untuk nilai 0..nilai_max."""
    baris = []
    for item in items:
        nilai = float(item.get("nilai", 0) or 0)
        porsi = 0.0 if nilai_max <= 0 else max(0.0, min(100.0, 100.0 * nilai / nilai_max))
        kelas = "bar-fill" if item.get("sorot") else "bar-fill dim"
        tag = '<span class="tag-best">Dipakai</span>' if item.get("sorot") else ""
        catatan = f'<div class="bar-note">{item["catatan"]}</div>' if item.get("catatan") else ""
        baris.append(
            f'<div class="bar-row">'
            f'<div class="bar-meta"><span>{item["label"]}{tag}</span>'
            f'<strong>{item.get("tampilan", "")}</strong></div>'
            f'<div class="bar-track"><div class="{kelas}" style="width:{porsi:.1f}%"></div></div>'
            f"{catatan}</div>"
        )
    st.markdown(f'<div class="bar-list">{"".join(baris)}</div>', unsafe_allow_html=True)
    if keterangan:
        st.caption(keterangan)


def render_about() -> None:
    st.markdown('<div class="section-kicker">Tentang penelitian</div>', unsafe_allow_html=True)
    st.title("Bagaimana Ruang Nilai memberi nilai esai")
    st.markdown(
        '<p class="about-lead">Aplikasi ini membaca jawaban esai siswa, lalu menebak skor tiap aspek '
        "rubrik dan nilai totalnya. Modelnya belajar dari <strong>2.590 jawaban</strong> yang sudah "
        "dinilai guru, jadi cara kerjanya meniru pola penilaian guru — bukan menilai berdasarkan "
        "panjang tulisan saja. Di halaman ini kamu bisa melihat cara kerjanya, model mana yang "
        "dipakai, dan seberapa jauh hasilnya bisa dipercaya.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("### Tiga langkah dari jawaban ke nilai")
    st.markdown(
        """
        <div class="step-grid">
            <div class="step">
                <div class="step-no">1</div>
                <h4>Teks diubah jadi angka</h4>
                <p>Dua model bahasa, BGE-M3 dan IndoELECTRA, membaca setiap jawaban dan
                mengubahnya menjadi deretan angka yang mewakili makna kalimat.</p>
            </div>
            <div class="step">
                <div class="step-no">2</div>
                <h4>Dibandingkan dengan kunci jawaban</h4>
                <p>Sistem menambahkan petunjuk sederhana: panjang tulisan, jumlah kata, dan
                seberapa dekat isi jawaban dengan kunci jawaban soal tersebut.</p>
            </div>
            <div class="step">
                <div class="step-no">3</div>
                <h4>Model memberi skor</h4>
                <p>Ridge Regression memakai semua angka itu untuk menebak Isi (0–4),
                Organisasi, Tata Bahasa, dan Mekanik (0–2), lalu menjumlahkannya menjadi 0–100.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Tiga model yang diuji, satu yang dipakai")
    st.markdown(
        '<p class="subtle">Semakin dekat batang ke kanan, semakin sering model sepakat dengan '
        "penilaian guru. Skala 0 sampai 1; nilai 0,6 ke atas sudah tergolong baik untuk penilaian esai.</p>",
        unsafe_allow_html=True,
    )
    nama_pendek = {"S1 BGE-M3": "BGE-M3", "S2 IndoELECTRA": "IndoELECTRA", "S3 Hybrid": "Gabungan keduanya"}
    batang_sederhana(
        [
            {
                "label": nama_pendek.get(nama, nama),
                "nilai": metrik["QWK"],
                "tampilan": f'{metrik["QWK"]:.3f}',
                "sorot": nama == "S3 Hybrid",
                "catatan": "Hanya BGE-M3" if nama == "S1 BGE-M3" else (
                    "Hanya IndoELECTRA" if nama == "S2 IndoELECTRA" else "Dua model digabung — versi yang dipakai aplikasi"
                ),
            }
            for nama, metrik in STATIC_MODEL_RESULTS.items()
        ],
        1.0,
        "Ukuran: Quadratic Weighted Kappa (QWK). 1 berarti selalu sama dengan guru, 0 berarti sama acaknya dengan tebakan.",
    )

    st.markdown("### Seberapa sering meleset dari nilai guru")
    st.markdown(
        '<p class="subtle">Batang yang lebih pendek berarti tebakan model lebih rapat ke nilai guru. '
        "Angka di kanan adalah rata-rata selisih skor, pada skala 0–10 per soal.</p>",
        unsafe_allow_html=True,
    )
    batang_sederhana(
        [
            {
                "label": nama_pendek.get(nama, nama),
                "nilai": metrik["MAE"],
                "tampilan": f'{metrik["MAE"]:.3f} poin',
                "sorot": nama == "S3 Hybrid",
            }
            for nama, metrik in STATIC_MODEL_RESULTS.items()
        ],
        0.7,
        "Ukuran: Mean Absolute Error (MAE). Selisih 0,62 poin artinya tebakan model biasanya bergeser sekitar 0,6 poin dari nilai guru.",
    )

    st.markdown("### Data yang dipakai untuk belajar")
    dataset_cols = st.columns(4)
    with dataset_cols[0]:
        stat_card("Paket jawaban", format_integer(DATASET_INFO["peserta"]), "Satu paket = 10 soal")
    with dataset_cols[1]:
        stat_card(
            "Jawaban berlabel",
            format_integer(DATASET_INFO["jawaban"]),
            f'{DATASET_INFO["peserta"]} peserta × {DATASET_INFO["soal"]} soal',
        )
    with dataset_cols[2]:
        stat_card("Rata-rata nilai", format_number(DATASET_INFO["rata_rata"], 2), "Median 94 dari 100")
    with dataset_cols[3]:
        stat_card("Skor 9–10", format_number(DATASET_INFO["skor_9_10"], 1, "%"), "Bagian terbesar distribusi")

    batang_sederhana(
        [
            {
                "label": nama,
                "nilai": jumlah,
                "tampilan": f"{format_integer(jumlah)} peserta",
            }
            for nama, jumlah in DATASET_INFO["sekolah"].items()
        ],
        max(DATASET_INFO["sekolah"].values()),
        "Tiga sekolah menyumbang seluruh data penelitian. Jumlah peserta tidak seimbang, jadi hasil untuk sekolah kecil perlu dibaca hati-hati.",
    )

    st.markdown("### Yang perlu diingat sebelum memakai hasilnya")
    st.markdown(
        """
        <div class="callout">
            <p><strong>Skor ini perkiraan, bukan keputusan final.</strong> Model menebak dari pola,
            jadi tetap perlu ditinjau guru sebelum dipakai untuk nilai rapor.</p>
            <p><strong>Model lebih terbiasa pada esai bernilai tinggi.</strong> Sebagian besar data
            penelitian bernilai 9–10, sehingga tebakan untuk esai bernilai rendah kurang terlatih.</p>
            <p><strong>Aspek Isi dan Organisasi paling sulit ditebak.</strong> Kesepakatan model dengan
            guru pada dua aspek ini lebih rendah daripada pada nilai total.</p>
            <p><strong>Baru diuji pada satu set data.</strong> Belum terbukti untuk soal, sekolah, atau
            gaya menulis yang berbeda.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Detail teknis dan angka lengkap"):
        st.markdown("#### Perbandingan tiga skenario")
        comparison = pd.DataFrame(
            [
                {"Skenario": nama, **{kunci: metrik[kunci] for kunci in ("QWK", "AC2_q", "AC2_l", "MAE", "RMSE", "Pearson")}}
                for nama, metrik in STATIC_MODEL_RESULTS.items()
            ]
        )
        tampilkan_tabel(
            comparison.style.format({kunci: "{:.4f}" for kunci in ("QWK", "AC2_q", "AC2_l", "MAE", "RMSE", "Pearson")}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"Sumber: {MODEL_GITHUB_REPO}/{METRIC_RUN}/hasil_pemilihan_model.csv "
            "(QWK tuned, validasi silang bersarang 5 outer × 5 inner)."
        )
        grafik_bandingkan_model()
        st.markdown(
            """
            **Catatan metodologi**
            - QWK menjadi metrik utama; Gwet AC2 dilaporkan sebagai pendamping karena pada data
              dengan distribusi timpang AC2 juga tinggi pada baseline naif.
            - Evaluasi memakai satu seed dan belum membuktikan generalisasi ke soal atau sekolah baru.
            - Uji kalimat negasi menunjukkan model masih terbatas menangkap perubahan makna.
            - Nilai total 0–100 berasal dari 10 soal, masing-masing 0–10.
            """
        )



def render_login() -> None:
    st.markdown('<div class="section-kicker">Akses aplikasi</div>', unsafe_allow_html=True)
    st.title("Masuk ke Ruang Nilai")
    st.markdown('<p class="subtle">Gunakan akun yang telah terdaftar untuk melanjutkan.</p>', unsafe_allow_html=True)
    flash_message = st.session_state.pop("flash_message", None)
    if flash_message:
        st.success(flash_message)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="Masukkan username")
        password = st.text_input("Kata sandi", type="password", placeholder="Masukkan kata sandi")
        submitted = st.form_submit_button("Masuk", type="primary", use_container_width=True)

    if submitted:
        user = authenticate(username, password)
        if user:
            st.session_state["user"] = user
            st.session_state["page"] = "admin_dashboard" if user["role"] == "admin" else "dashboard"
            st.rerun()
        else:
            st.error("Username atau kata sandi tidak sesuai, atau akun sedang tidak aktif.")

    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("Buat akun pengguna", use_container_width=True):
            go("register")
    with c2:
        st.caption("Akun admin dibuat dari .streamlit/secrets.toml. Kata sandinya bisa diganti di berkas itu.")


def render_register() -> None:
    st.markdown('<div class="section-kicker">Pendaftaran</div>', unsafe_allow_html=True)
    st.title("Buat akun pengguna")
    st.markdown('<p class="subtle">Pendaftaran mandiri hanya memberi akses sebagai pengguna.</p>', unsafe_allow_html=True)

    with st.form("register_form", clear_on_submit=True):
        full_name = st.text_input("Nama lengkap")
        username = st.text_input("Username", help="3–30 karakter: huruf kecil, angka, titik, garis bawah, atau tanda hubung.")
        email = st.text_input("Email (opsional)")
        password = st.text_input("Kata sandi", type="password")
        confirm = st.text_input("Ulangi kata sandi", type="password")
        submitted = st.form_submit_button("Daftar", type="primary", use_container_width=True)

    if submitted:
        if password != confirm:
            st.error("Konfirmasi kata sandi belum sama.")
        else:
            ok, message = create_user(username, full_name, email, password)
            if ok:
                st.session_state["flash_message"] = message
                go("login")
            else:
                st.error(message)

    if st.button("Kembali ke masuk"):
        go("login")


def render_user_dashboard(user: dict[str, Any]) -> None:
    st.markdown('<div class="section-kicker">Ruang pengguna</div>', unsafe_allow_html=True)
    st.title(f"Selamat datang, {user['full_name']}")
    st.markdown(
        '<p class="subtle">Lihat pengerjaan esai dan hasil penilaian yang tersimpan di akun ini.</p>',
        unsafe_allow_html=True,
    )

    data = user_attempts(user["id"])
    total_attempts = len(data)
    avg_score = float(data["total_rounded"].mean()) if total_attempts else 0.0
    best_score = int(data["total_rounded"].max()) if total_attempts else 0

    a, b, c = st.columns(3)
    with a:
        stat_card("Jumlah pengerjaan", str(total_attempts), "Tersimpan pada akun ini")
    with b:
        stat_card("Rata-rata nilai", f"{avg_score:.1f}" if total_attempts else "—", "Skala 0–100")
    with c:
        stat_card("Nilai tertinggi", str(best_score) if total_attempts else "—", "Skala 0–100")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("### Mulai penilaian")
        st.markdown(
            """
            <div class="surface">
                <h3>Kerjakan satu paket esai</h3>
                <p class="subtle">
                    Isi jawaban sepuluh soal, lalu kirim. Sistem menilai setiap jawaban
                    dan menampilkan skor tiap soal beserta nilai total.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Mulai mengerjakan", type="primary", use_container_width=True):
            go("assessment")
    with right:
        st.markdown("### Catatan")
        st.info(
            "Tulis jawaban dengan bahasa sendiri dan sesuai pertanyaan. "
            "Skor otomatis tetap perlu ditinjau guru."
        )

    if total_attempts:
        st.markdown("### Tren nilai")
        grafik_tren_nilai(data)
        st.markdown("### Pengerjaan terakhir")
        latest = data.iloc[0]
        st.markdown(
            f"""
            <div class="surface">
                <div class="small-label">Pengerjaan #{int(latest['id'])}</div>
                <h3>{int(latest['total_rounded'])} / 100</h3>
                <p class="subtle">Dikirim pada {latest['created_at']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Lihat hasil terakhir"):
            st.session_state["last_attempt_id"] = int(latest["id"])
            go("result")


def _kunci_kolom(nama: Any) -> str:
    """Huruf kecil tanpa tanda baca, dipakai untuk mencocokkan nama kolom."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(nama).lower()).split())


def _nomor_soal(nama: str) -> int | None:
    """Ambil nomor pada nama kolom: 'jawaban_3' -> 3, 'Soal 2. Apa itu poster?' -> 2."""
    kunci = _kunci_kolom(nama)
    angka = ""
    for ch in reversed(kunci):
        if ch.isdigit():
            angka = ch + angka
        elif angka:
            break
    if angka:
        return int(angka)
    for bagian in kunci.split():
        if bagian.isdigit():
            return int(bagian)
    return None


def template_jawaban_csv(jumlah_soal: int) -> str:
    """Contoh berkas CSV untuk penilaian banyak siswa sekaligus."""
    kolom = ["nama", "sekolah"] + [f"jawaban_{i}" for i in range(1, jumlah_soal + 1)]
    baris = ["Contoh Siswa", "SMAN 1 Contoh"] + ["Tulis jawaban esai di sini."] * jumlah_soal
    return pd.DataFrame([baris], columns=kolom).to_csv(index=False)


def baca_berkas_jawaban(berkas: Any, jumlah_soal: int) -> tuple[pd.DataFrame | None, str | None]:
    """Baca berkas jawaban siswa menjadi kolom nama, sekolah, jawaban_1..N.

    Dua bentuk didukung: (a) dataset penelitian (blok soal berisi teks pertanyaan
    lalu kolom jawaban tepat setelahnya) dan (b) format rapi dengan kolom nama
    serta jawaban_1 sampai jawaban_N.
    """
    nama_berkas = str(getattr(berkas, "name", "berkas")).lower()
    try:
        if nama_berkas.endswith((".xlsx", ".xls")):
            frame = pd.read_excel(berkas)
        else:
            frame = pd.read_csv(berkas)
    except Exception as exc:  # noqa: BLE001 - pesannya ditampilkan ke pengguna
        return None, f"Berkas tidak bisa dibaca: {exc}"
    if frame.empty:
        return None, "Berkas tidak berisi data."

    # Dataset penelitian punya baris label subkolom (Kunci Jawaban, Jawaban, skor).
    label_pertama = frame.iloc[0].astype(str).str.strip().str.lower()
    if (label_pertama == "kunci jawaban").any() or (label_pertama == "jawaban").sum() >= 2:
        frame = frame.iloc[1:].reset_index(drop=True)

    kunci = [_kunci_kolom(kolom) for kolom in frame.columns]
    posisi_nama: int | None = None
    posisi_sekolah: int | None = None
    posisi_id: int | None = None
    for pos, nama in enumerate(kunci):
        if posisi_nama is None and "nama" in nama and "sekolah" not in nama:
            posisi_nama = pos
        if posisi_sekolah is None and "sekolah" in nama:
            posisi_sekolah = pos
        if posisi_id is None and nama in {"id", "kode", "kode siswa"}:
            posisi_id = pos

    kolom_jawaban: dict[int, int] = {}
    kolom_skor_asli: dict[int, int] = {}
    kolom_rubrik_asli: dict[int, tuple[int, int, int, int]] = {}
    mode_dataset = False
    for pos, nama in enumerate(kunci):
        if nama.startswith("jawaban"):
            nomor = _nomor_soal(nama)
            if nomor and nomor not in kolom_jawaban:
                kolom_jawaban[nomor] = pos
        elif nama.startswith(("skor_asli", "skor asli", "skor_guru", "skor guru", "subtotal")):
            nomor = _nomor_soal(nama)
            if nomor and nomor not in kolom_skor_asli:
                kolom_skor_asli[nomor] = pos
    if len(kolom_jawaban) < jumlah_soal:
        # Format dataset: kolom soal berisi teks pertanyaan, jawaban ada di kolom berikutnya (+1),
        # diikuti Isi (+2), Organisasi (+3), Tata Bahasa (+4), Mekanik (+5), Subtotal (+6).
        kolom_jawaban = {}
        mode_dataset = True
        for pos, nama in enumerate(kunci):
            if nama.startswith("soal") and pos + 1 < len(frame.columns):
                nomor = _nomor_soal(nama)
                if nomor and nomor not in kolom_jawaban:
                    kolom_jawaban[nomor] = pos + 1
                    if pos + 6 < len(frame.columns):
                        kolom_rubrik_asli[nomor] = (pos + 2, pos + 3, pos + 4, pos + 5)
                        kolom_skor_asli[nomor] = pos + 6
    if not kolom_jawaban:
        return None, (
            "Kolom jawaban tidak dikenali. Pakai template CSV di atas, atau berkas dengan "
            f"kolom nama dan jawaban_1 sampai jawaban_{jumlah_soal}."
        )

    def _angka_aman(val: Any) -> float | None:
        try:
            if pd.isna(val):
                return None
            teks_v = str(val).strip()
            if not teks_v or teks_v.lower() in {"nan", "none"}:
                return None
            return float(teks_v)
        except (TypeError, ValueError):
            return None

    data: list[dict[str, Any]] = []
    for urutan, (_, baris) in enumerate(frame.iterrows(), start=1):
        nama_mentah = str(baris.iloc[posisi_nama]).strip() if posisi_nama is not None else ""
        if (not nama_mentah or nama_mentah.lower() in {"nan", "none"}) and posisi_id is not None:
            nama_mentah = str(baris.iloc[posisi_id]).strip()
        punya_nama = bool(nama_mentah and nama_mentah.lower() not in {"nan", "none"})
        nama_siswa = nama_mentah if punya_nama else f"Siswa {urutan}"
        catatan: dict[str, Any] = {"nama": nama_siswa}
        if posisi_sekolah is not None:
            sekolah = str(baris.iloc[posisi_sekolah]).strip()
            catatan["sekolah"] = "" if sekolah.lower() == "nan" else sekolah
        terisi = 0
        for nomor in range(1, jumlah_soal + 1):
            pos = kolom_jawaban.get(nomor)
            teks = "" if pos is None else str(baris.iloc[pos]).strip()
            if teks.lower() == "nan":
                teks = ""
            catatan[f"jawaban_{nomor}"] = teks
            if teks:
                terisi += 1
            pos_skor = kolom_skor_asli.get(nomor)
            if pos_skor is not None:
                nilai_asli = _angka_aman(baris.iloc[pos_skor])
                if nilai_asli is not None:
                    catatan[f"skor_asli_{nomor}"] = nilai_asli
            if mode_dataset and nomor in kolom_rubrik_asli:
                p_isi, p_org, p_tb, p_mek = kolom_rubrik_asli[nomor]
                for k_rub, p_rub in (("isi", p_isi), ("organisasi", p_org), ("tata_bahasa", p_tb), ("mekanik", p_mek)):
                    v_rub = _angka_aman(baris.iloc[p_rub])
                    if v_rub is not None:
                        catatan[f"{k_rub}_asli_{nomor}"] = v_rub
        if not punya_nama and terisi == 0:
            continue
        catatan["terisi"] = terisi
        data.append(catatan)

    if not data:
        return None, "Tidak ada baris siswa yang bisa dibaca."

    hasil = pd.DataFrame(data)
    if "sekolah" in hasil.columns and hasil["sekolah"].eq("").all():
        hasil = hasil.drop(columns=["sekolah"])
    return hasil, None


def _muat_modul_lokal(nama: str):
    """Muat modul pendamping dari folder aplikasi tanpa bergantung pada sys.path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"ruang_nilai_{nama}", BASE_DIR / f"{nama}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Modul {nama}.py tidak dapat dibaca.")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


batch_ui = _muat_modul_lokal("batch_ui")


def pasang_css_batch() -> None:
    st.markdown(batch_ui.BATCH_CSS, unsafe_allow_html=True)


def render_rincian_soal_lengkap(
    paket: dict[str, Any] | None,
    daftar_baris: list[dict[str, Any]],
    key_prefix: str = "detail",
) -> None:
    """Kartu per soal: skor model vs guru, jawaban siswa di samping kunci, dan rubrik."""
    pasang_css_batch()
    soal_list = paket.get("soal_teks", []) if isinstance(paket, dict) else []
    kunci_list = paket.get("kunci_teks", []) if isinstance(paket, dict) else []

    for urutan, baris in enumerate(daftar_baris, start=1):
        no_soal = int(baris.get("question_no", urutan))
        skor_dec = float(baris.get("skor", baris.get("score_decimal", 0.0)))
        skor_bul = int(baris.get("skor_bulat", baris.get("score_rounded", round(skor_dec))))
        jawaban_teks = str(baris.get("answer_text", ""))
        pertanyaan_teks = str(
            baris.get("question_text")
            or (soal_list[no_soal - 1] if 1 <= no_soal <= len(soal_list) else f"Soal {no_soal}")
        )
        kunci_teks = kunci_list[no_soal - 1] if 1 <= no_soal <= len(kunci_list) else ""
        asli = baris.get("skor_asli_info")
        if asli is None:
            asli = cari_skor_asli_soal(no_soal, jawaban_teks)
        rubrik = {k: float(baris.get(k) or 0.0) for k in ("isi", "organisasi", "tata_bahasa", "mekanik")}
        st.markdown(
            batch_ui.kartu_soal_html(
                no_soal, pertanyaan_teks, jawaban_teks, kunci_teks, skor_dec, skor_bul, rubrik, asli
            ),
            unsafe_allow_html=True,
        )


def _filter_dan_render_soal(
    paket: dict[str, Any] | None,
    rows: list[dict[str, Any]],
    key_prefix: str,
) -> None:
    """Filter rapi (tanpa deretan 11 radio terpotong) lalu tampilkan kartu soal."""
    enriched: list[dict[str, Any]] = []
    ada_asli_soal = False
    for idx, r in enumerate(rows, start=1):
        no_q = int(r.get("question_no", idx))
        asli = r.get("skor_asli_info")
        if asli is None:
            asli = cari_skor_asli_soal(no_q, str(r.get("answer_text", "")))
        if asli and asli.get("skor") is not None:
            ada_asli_soal = True
        enriched.append({**r, "question_no": no_q, "skor_asli_info": asli})

    opsi_mode = ["Semua soal (1–10)", "Urutkan dari skor terendah", "Pilih satu nomor soal"]
    if ada_asli_soal:
        opsi_mode.insert(1, "Urutkan dari selisih terbesar")

    k_mode, k_nomor = st.columns([1.8, 1.2], gap="medium")
    with k_mode:
        mode_soal = st.selectbox(
            "Urutan / filter tampilan soal",
            options=opsi_mode,
            key=f"{key_prefix}_qmode",
        )
    tampil = list(enriched)
    if mode_soal == "Pilih satu nomor soal":
        with k_nomor:
            daftar_no = [int(r["question_no"]) for r in enriched]
            no_pilih = st.selectbox(
                "Nomor soal",
                options=daftar_no,
                format_func=lambda n: f"Soal {n}",
                key=f"{key_prefix}_qnum",
            )
        tampil = [r for r in enriched if int(r["question_no"]) == int(no_pilih)]
    elif mode_soal == "Urutkan dari selisih terbesar":
        tampil = sorted(
            enriched,
            key=lambda r: -abs(
                float(r.get("skor", r.get("score_decimal", 0.0)))
                - float((r.get("skor_asli_info") or {}).get("skor") or 0.0)
            ),
        )
    elif mode_soal == "Urutkan dari skor terendah":
        tampil = sorted(
            enriched,
            key=lambda r: float(r.get("skor", r.get("score_decimal", 0.0))),
        )

    render_rincian_soal_lengkap(paket, tampil, key_prefix=key_prefix)


def render_batch_upload(paket: dict[str, Any], encoder: Any, aes: Any) -> None:
    """Langkah unggah: pilih berkas, periksa pratinjau, lalu nilai."""
    pasang_css_batch()
    total_soal = len(paket.get("soal_teks", []))
    soal_list = paket.get("soal_teks", [])
    pernah_nilai = bool(st.session_state.get("batch_detail"))

    if pernah_nilai:
        b_info, b_aksi = st.columns([2.4, 1.2], gap="medium")
        with b_info:
            meta_lama = st.session_state.get("batch_meta") or {}
            st.caption(
                f"Hasil penilaian terakhir ({meta_lama.get('jumlah', len(st.session_state['batch_detail']))} siswa) masih tersimpan di sesi ini."
            )
        with b_aksi:
            if st.button("Buka hasil terakhir →", key="goto_batch_result_top", use_container_width=True):
                st.session_state["page"] = "batch_result"
                st.rerun()

    st.markdown(
        '<div class="bt-title">Nilai satu kelas sekaligus</div>'
        '<p class="bt-sub">Pilih contoh dataset 12 siswa atau unggah berkas Excel/CSV kelas Anda. '
        "Setelah dinilai, hasil rekap kelas dan rincian per siswa ditampilkan di halaman khusus.</p>",
        unsafe_allow_html=True,
    )
    slot_langkah = st.empty()
    slot_langkah.markdown(batch_ui.stepper_html(1), unsafe_allow_html=True)

    contoh_aktif = bool(st.session_state.get("batch_use_sample_active") and SAMPLE_XLSX_PATH.exists())
    kol_contoh, kol_unggah = st.columns(2, gap="medium")
    with kol_contoh:
        with st.container(border=True):
            st.markdown("**Opsi A · Gunakan contoh dataset penelitian**")
            st.caption(
                "12 siswa acak (SMAN 1 Porong, SMAN 3 Pamekasan, SMK Krian 1) lengkap dengan skor asli guru untuk menguji akurasi model."
            )
            if SAMPLE_XLSX_PATH.exists():
                if contoh_aktif:
                    st.success("Berkas contoh `sample_12_siswa.xlsx` sedang dipilih.")
                    if st.button("Lepas berkas contoh", key="batch_clear_sample", use_container_width=True):
                        st.session_state["batch_use_sample_active"] = False
                        st.rerun()
                else:
                    if st.button("Pakai contoh 12 siswa", key="batch_use_sample", use_container_width=True, type="primary"):
                        st.session_state["batch_use_sample_active"] = True
                        st.rerun()
            else:
                st.caption("Berkas contoh tidak tersedia di server.")
    with kol_unggah:
        with st.container(border=True):
            st.markdown("**Opsi B · Unggah berkas Excel / CSV sendiri**")
            berkas = st.file_uploader(
                "Berkas jawaban siswa",
                type=["xlsx", "xls", "csv"],
                key="batch_file",
                label_visibility="collapsed",
            )
            st.download_button(
                "Unduh template CSV kosong",
                data=template_jawaban_csv(total_soal),
                file_name="template_jawaban_siswa.csv",
                mime="text/csv",
                key="batch_template",
                use_container_width=True,
            )

    with st.expander("Panduan format kolom berkas (.xlsx / .csv)"):
        st.markdown(
            "1. **Template sederhana:** isi kolom `nama`, `sekolah`, serta "
            f"`jawaban_1` sampai `jawaban_{total_soal}`.\n"
            "2. **Format dataset penelitian:** berkas seperti *Dataset Gabungan … (Clean v2).xlsx* langsung dikenali; "
            "skor asli guru otomatis ikut dibandingkan dengan prediksi model.\n"
            "3. **Jawaban kosong:** bila ada soal yang dikosongkan siswa, soal tersebut otomatis dinilai `0`."
        )

    sumber_berkas: Any = berkas
    if berkas is not None:
        st.session_state["batch_use_sample_active"] = False
    elif contoh_aktif:
        sumber_berkas = SAMPLE_XLSX_PATH

    if sumber_berkas is None:
        return

    nama_sumber = str(getattr(sumber_berkas, "name", "berkas"))
    frame, pesan = baca_berkas_jawaban(sumber_berkas, total_soal)
    if pesan or frame is None:
        st.error(pesan or "Berkas tidak bisa dibaca.")
        return

    slot_langkah.markdown(batch_ui.stepper_html(2, selesai=1), unsafe_allow_html=True)
    lengkap = int((frame["terisi"] == total_soal).sum())
    sebagian = int(((frame["terisi"] > 0) & (frame["terisi"] < total_soal)).sum())
    st.markdown(f"#### Langkah 2 · Pratinjau berkas `{nama_sumber}`")
    st.caption(
        f"Terbaca **{len(frame)} siswa** ({lengkap} lengkap {total_soal} soal, {sebagian} sebagian terisi). "
        "Klik tombol penilaian di bawah untuk melihat hasil lengkap."
    )
    st.markdown(
        batch_ui.preview_tabel_html(frame.to_dict("records"), total_soal),
        unsafe_allow_html=True,
    )

    siap = frame[frame["terisi"] > 0].reset_index(drop=True)
    if siap.empty:
        st.warning("Belum ada siswa dengan jawaban terisi.")
        return
    if len(siap) > 20:
        batas_opsi = st.slider(
            "Jumlah siswa yang dinilai sekarang (geser untuk uji cepat atau pilih semua)",
            min_value=5,
            max_value=len(siap),
            value=min(15, len(siap)),
            step=1,
            key="batch_limit_slider",
        )
        siap_dinilai = siap.iloc[:batas_opsi].reset_index(drop=True)
    else:
        siap_dinilai = siap

    if st.button(f"Mulai nilai {len(siap_dinilai)} siswa sekarang →", type="primary", key="batch_run", use_container_width=True):
        slot_langkah.markdown(batch_ui.stepper_html(3, selesai=2), unsafe_allow_html=True)
        status_box = st.status("Menyiapkan penilaian…", expanded=True)
        progress = st.progress(0.0, text="Menyiapkan model dan fitur…")
        mulai_waktu = time.monotonic()

        def _lapor_progres(pecahan: float, teks_status: str) -> None:
            detik = time.monotonic() - mulai_waktu
            label_lengkap = f"{teks_status} ({detik:.0f} dtk)"
            progress.progress(max(0.0, min(1.0, float(pecahan))), text=label_lengkap)
            status_box.update(label=label_lengkap)

        try:
            catatan_records = siap_dinilai.to_dict("records")
            daftar_jawaban_siswa = [
                [str(cat.get(f"jawaban_{i}", "")) for i in range(1, total_soal + 1)]
                for cat in catatan_records
            ]
            if hasattr(aes, "total_banyak_siswa"):
                daftar_hasil = aes.total_banyak_siswa(
                    paket,
                    daftar_jawaban_siswa,
                    encoder,
                    ukuran_potongan=40,
                    callback=_lapor_progres,
                )
            else:
                daftar_hasil = []
                for pos, jwb in enumerate(daftar_jawaban_siswa, start=1):
                    _lapor_progres(pos / len(daftar_jawaban_siswa), f"Menilai siswa {pos}/{len(daftar_jawaban_siswa)}")
                    daftar_hasil.append(aes.total_siswa(paket, jwb, encoder))

            baris_hasil: list[dict[str, Any]] = []
            baris_detail: list[dict[str, Any]] = []
            ada_skor_asli = False

            for catatan, jawaban_list, hasil in zip(catatan_records, daftar_jawaban_siswa, daftar_hasil):
                total_dec = float(hasil["total_desimal"])
                total_bul = int(hasil["total_bulat"])
                asli_per_soal: list[dict[str, Any] | None] = []
                skor_asli_soal_angka: list[float] = []

                for idx_soal in range(1, total_soal + 1):
                    eksplisit = None
                    if catatan.get(f"skor_asli_{idx_soal}") is not None:
                        eksplisit = {
                            "skor": catatan.get(f"skor_asli_{idx_soal}"),
                            "isi": catatan.get(f"isi_asli_{idx_soal}"),
                            "organisasi": catatan.get(f"organisasi_asli_{idx_soal}"),
                            "tata_bahasa": catatan.get(f"tata_bahasa_asli_{idx_soal}"),
                            "mekanik": catatan.get(f"mekanik_asli_{idx_soal}"),
                        }
                    info_asli = cari_skor_asli_soal(idx_soal, jawaban_list[idx_soal - 1], eksplisit=eksplisit)
                    asli_per_soal.append(info_asli)
                    if info_asli and info_asli.get("skor") is not None:
                        skor_asli_soal_angka.append(float(info_asli["skor"]))

                total_asli = sum(skor_asli_soal_angka) if len(skor_asli_soal_angka) == total_soal else None
                if total_asli is not None:
                    ada_skor_asli = True

                entri: dict[str, Any] = {
                    "Nama": catatan.get("nama", ""),
                    "Sekolah": catatan.get("sekolah", ""),
                    "Skor Model": round(total_dec, 2),
                    "Skor Bulat": total_bul,
                }
                if total_asli is not None:
                    entri["Skor Asli (Guru)"] = round(total_asli, 2)
                    entri["Selisih"] = round(total_dec - total_asli, 2)
                entri["Perkiraan"] = rentang_skor(total_dec, MARGIN_TOTAL, 100.0)
                for idx_soal, h in enumerate(hasil["per_soal"], start=1):
                    entri[f"S{idx_soal}"] = round(float(h["skor"]), 2)
                baris_hasil.append(entri)

                rows_detail_siswa = []
                for idx_soal, h in enumerate(hasil["per_soal"], start=1):
                    rows_detail_siswa.append(
                        {
                            "question_no": idx_soal,
                            "question_text": soal_list[idx_soal - 1] if idx_soal <= len(soal_list) else f"Soal {idx_soal}",
                            "answer_text": jawaban_list[idx_soal - 1],
                            "skor_asli_info": asli_per_soal[idx_soal - 1],
                            **h,
                        }
                    )
                baris_detail.append(
                    {
                        "nama": catatan.get("nama", ""),
                        "sekolah": catatan.get("sekolah", ""),
                        "total": total_dec,
                        "total_bulat": total_bul,
                        "total_asli": total_asli,
                        "rows": rows_detail_siswa,
                    }
                )

            durasi = time.monotonic() - mulai_waktu
            progress.empty()
            status_box.update(
                label=f"Selesai menilai {len(baris_hasil)} siswa dalam {durasi:.1f} detik.",
                state="complete",
                expanded=False,
            )
            st.session_state["batch_hasil"] = pd.DataFrame(baris_hasil)
            st.session_state["batch_detail"] = baris_detail
            st.session_state["batch_ada_asli"] = ada_skor_asli
            st.session_state["batch_meta"] = {"sumber": nama_sumber, "durasi": durasi, "jumlah": len(baris_hasil)}
            st.session_state["batch_view_mode"] = "kelas"
            st.session_state.pop("batch_pick", None)
            st.session_state["page"] = "batch_result"
            st.rerun()
        except Exception as exc:
            progress.empty()
            status_box.update(label="Penilaian gagal dijalankan.", state="error", expanded=True)
            st.error(f"Terjadi kesalahan saat menilai berkas: {type(exc).__name__}: {exc}")
            return


def _urutkan_batch(detail: list[dict[str, Any]], mode: str) -> list[int]:
    """Urutan indeks siswa sesuai pilihan guru."""
    indeks = list(range(len(detail)))
    if mode == "Skor model tertinggi":
        return sorted(indeks, key=lambda i: -detail[i]["total"])
    if mode == "Skor model terendah":
        return sorted(indeks, key=lambda i: detail[i]["total"])
    if mode == "Selisih terbesar (cek dulu)":
        return sorted(
            indeks,
            key=lambda i: -abs(detail[i]["total"] - detail[i]["total_asli"]) if detail[i].get("total_asli") is not None else 0.0,
        )
    return indeks


def _geser_siswa(arah: int, daftar: list[int]) -> None:
    saat_ini = st.session_state.get("batch_pick")
    if saat_ini in daftar:
        st.session_state["batch_pick"] = daftar[(daftar.index(saat_ini) + arah) % len(daftar)]


def render_batch_result() -> None:
    """Halaman hasil batch: ringkasan kelas dan pemeriksaan per siswa, terpisah dari halaman unggah."""
    pasang_css_batch()
    hasil_frame = st.session_state.get("batch_hasil")
    detail = st.session_state.get("batch_detail") or []
    if not isinstance(hasil_frame, pd.DataFrame) or hasil_frame.empty or not detail:
        st.info("Belum ada hasil penilaian kelas pada sesi ini.")
        if st.button("← Kembali ke halaman penilaian", type="primary"):
            st.session_state["mode_input"] = "berkas"
            go("assessment")
        return

    paket, _, _, _ = load_model_bundle(str(MODEL_PATH), str(INFERENCE_PATH))
    meta = st.session_state.get("batch_meta") or {}

    kol_kembali, _, kol_unduh = st.columns([1.4, 2.2, 1.6], gap="medium")
    with kol_kembali:
        if st.button("← Nilai berkas lain", key="batch_back_upload", use_container_width=True):
            st.session_state["mode_input"] = "berkas"
            st.session_state["page"] = "assessment"
            st.rerun()
    with kol_unduh:
        st.download_button(
            "Unduh rekap lengkap (CSV)",
            data=hasil_frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_penilaian_batch.csv",
            mime="text/csv",
            key="batch_download",
            use_container_width=True,
        )

    n = len(detail)
    keterangan = [f"{n} siswa dinilai"]
    if meta.get("sumber"):
        keterangan.append(f"sumber: {meta['sumber']}")
    if meta.get("durasi") is not None:
        keterangan.append(f"waktu proses {float(meta['durasi']):.0f} detik")
    st.markdown(
        '<div class="section-kicker">Hasil penilaian kelas</div>'
        '<div class="bt-title">Rekap &amp; rincian jawaban siswa</div>'
        f'<p class="bt-sub">{batch_ui.esc(" · ".join(keterangan))}</p>',
        unsafe_allow_html=True,
    )

    total_model = [float(d["total"]) for d in detail]
    selisih = [
        float(d["total"]) - float(d["total_asli"]) for d in detail if d.get("total_asli") is not None
    ]
    ada_asli = bool(selisih)
    rata_model = sum(total_model) / n
    kartu: list[tuple[str, str, str, str, bool]] = [
        ("Siswa dinilai", str(n), "siswa", "Seluruh jawaban selesai diproses", False),
        ("Rata-rata skor model", batch_ui.fmt(rata_model, 1), "/ 100", "Prediksi model S3 Hybrid", False),
    ]
    mae = None
    n_dekat = n_cukup = n_cek = 0
    if ada_asli:
        rata_asli = sum(float(d["total_asli"]) for d in detail if d.get("total_asli") is not None) / len(selisih)
        mae = sum(abs(s) for s in selisih) / len(selisih)
        n_dekat = sum(1 for s in selisih if abs(s) <= 5.0)
        n_cukup = sum(1 for s in selisih if 5.0 < abs(s) <= 10.0)
        n_cek = sum(1 for s in selisih if abs(s) > 10.0)
        kartu.append(("Rata-rata skor guru", batch_ui.fmt(rata_asli, 1), "/ 100", "Nilai acuan dari dataset", False))
        kartu.append(("Selisih rata-rata (MAE)", batch_ui.fmt(mae, 1), "poin", "Makin kecil, makin mendekati guru", True))
    else:
        kartu.append(("Perkiraan selisih", "± " + batch_ui.fmt(MARGIN_TOTAL, 1), "poin", "Rentang toleransi evaluasi model", True))
    st.markdown(batch_ui.stat_cards_html(kartu), unsafe_allow_html=True)
    st.markdown(
        f'<div class="bt-note">{batch_ui.ringkasan_kalimat(n, mae, n_dekat, n_cukup, n_cek)}</div>',
        unsafe_allow_html=True,
    )

    # Pemilih tampilan dua tombol besar agar alur dari rekap kelas ke rincian siswa sangat jelas.
    mode_tampil = st.session_state.get("batch_view_mode", "kelas")
    if mode_tampil not in {"kelas", "siswa"}:
        mode_tampil = "kelas"
    sw1, sw2 = st.columns(2, gap="small")
    with sw1:
        if st.button(
            f"1. Rekap Nilai Kelas ({n} Siswa)",
            key="btn_view_kelas",
            type="primary" if mode_tampil == "kelas" else "secondary",
            use_container_width=True,
        ):
            st.session_state["batch_view_mode"] = "kelas"
            st.rerun()
    with sw2:
        if st.button(
            "2. Periksa Jawaban & Kunci per Siswa",
            key="btn_view_siswa",
            type="primary" if mode_tampil == "siswa" else "secondary",
            use_container_width=True,
        ):
            st.session_state["batch_view_mode"] = "siswa"
            st.rerun()

    if mode_tampil == "kelas":
        opsi_urut = ["Urutan berkas", "Skor model tertinggi", "Skor model terendah"]
        if ada_asli:
            opsi_urut.insert(1, "Selisih terbesar (cek dulu)")
        k_urut, k_loncat, k_btn_loncat = st.columns([1.3, 1.8, 1.1], gap="small", vertical_alignment="bottom")
        with k_urut:
            urut = st.selectbox("Urutkan tabel kelas", opsi_urut, key="batch_sort_kelas")
        urutan = _urutkan_batch(detail, urut)
        with k_loncat:
            idx_loncat = st.selectbox(
                "Langsung periksa jawaban siswa",
                options=urutan,
                format_func=lambda i: (
                    f"{detail[i]['nama']} ({detail[i].get('sekolah', '')}) — Model {batch_ui.fmt(detail[i]['total'], 1)}"
                    if detail[i].get("sekolah")
                    else f"{detail[i]['nama']} — Model {batch_ui.fmt(detail[i]['total'], 1)}"
                ),
                key="batch_quick_jump_select",
            )
        with k_btn_loncat:
            if st.button("Buka rincian siswa →", key="batch_quick_jump_btn", type="primary", use_container_width=True):
                st.session_state["batch_pick"] = int(idx_loncat)
                st.session_state["batch_view_mode"] = "siswa"
                st.rerun()

        st.markdown(batch_ui.legenda_tabel_html(ada_asli), unsafe_allow_html=True)
        st.markdown(
            batch_ui.tabel_kelas_html(
                [
                    {
                        "nama": detail[i]["nama"],
                        "sekolah": detail[i].get("sekolah", ""),
                        "model": detail[i]["total"],
                        "asli": detail[i].get("total_asli"),
                    }
                    for i in urutan
                ]
            ),
            unsafe_allow_html=True,
        )
        with st.expander("Peta skor tiap soal untuk seluruh siswa (S1–S10)", expanded=True):
            st.markdown(
                batch_ui.tabel_per_soal_html(
                    [
                        {
                            "nama": detail[i]["nama"],
                            "soal": [float(r.get("skor", 0.0)) for r in detail[i]["rows"]],
                        }
                        for i in urutan
                    ],
                    jumlah_soal=len(detail[0]["rows"]),
                ),
                unsafe_allow_html=True,
            )
        if ada_asli:
            with st.expander("Grafik batang perbandingan skor model vs skor guru"):
                kol_model = "Skor Model" if "Skor Model" in hasil_frame.columns else "Total"
                grafik_df = hasil_frame[["Nama", kol_model, "Skor Asli (Guru)"]].set_index("Nama")
                aman_bar_chart(grafik_df, height=260, color=[CHART_BIRU, CHART_BIRU_MUDA])

    else:
        kol_daftar, kol_detail = st.columns([1.05, 2.55], gap="large")
        with kol_daftar:
            st.markdown('<div class="bt-sec-hdr">1 · Daftar siswa</div>', unsafe_allow_html=True)
            cari = st.text_input(
                "Cari siswa",
                placeholder="Ketik kode/nama atau sekolah...",
                key="batch_search_student",
                label_visibility="collapsed",
            ).strip().lower()
            opsi_urut_s = ["Urutan berkas", "Skor model tertinggi", "Skor model terendah"]
            if ada_asli:
                opsi_urut_s.insert(1, "Selisih terbesar (cek dulu)")
            urut_s = st.selectbox("Urutkan daftar", opsi_urut_s, key="batch_sort_siswa", label_visibility="collapsed")
            indeks_terfilter = [
                i
                for i in _urutkan_batch(detail, urut_s)
                if not cari
                or cari in str(detail[i].get("nama", "")).lower()
                or cari in str(detail[i].get("sekolah", "")).lower()
            ]
            if not indeks_terfilter:
                st.warning("Tidak ada siswa yang cocok.")
            else:
                if st.session_state.get("batch_pick") not in indeks_terfilter:
                    st.session_state["batch_pick"] = indeks_terfilter[0]

                def _label_siswa(i: int) -> str:
                    d = detail[i]
                    teks = f"{d['nama']} · {batch_ui.fmt(d['total'], 1)}"
                    if d.get("total_asli") is not None:
                        teks += f" ({batch_ui.fmt_selisih(d['total'] - d['total_asli'], 1)})"
                    return teks

                tinggi_kotak = min(430, max(120, 33 * len(indeks_terfilter) + 28))
                with st.container(height=tinggi_kotak, border=True):
                    st.radio(
                        "Daftar siswa",
                        options=indeks_terfilter,
                        format_func=_label_siswa,
                        key="batch_pick",
                        label_visibility="collapsed",
                    )
                if ada_asli:
                    st.caption("Angka dalam kurung = selisih skor model terhadap skor guru.")
                tombol_a, tombol_b = st.columns(2, gap="small")
                tombol_a.button(
                    "← Sebelum",
                    key="batch_prev",
                    on_click=_geser_siswa,
                    args=(-1, indeks_terfilter),
                    use_container_width=True,
                )
                tombol_b.button(
                    "Sesudah →",
                    key="batch_next",
                    on_click=_geser_siswa,
                    args=(1, indeks_terfilter),
                    use_container_width=True,
                )

        with kol_detail:
            if not indeks_terfilter:
                st.info("Ubah kata pencarian di sebelah kiri untuk memilih siswa.")
            else:
                pilih = int(st.session_state["batch_pick"])
                d = detail[pilih]
                rows = d["rows"]
                st.markdown('<div class="bt-sec-hdr">2 · Ringkasan nilai siswa</div>', unsafe_allow_html=True)
                st.markdown(
                    batch_ui.header_siswa_html(
                        str(d["nama"]),
                        str(d.get("sekolah", "")),
                        float(d["total"]),
                        d.get("total_asli"),
                        [
                            {
                                "no": int(r["question_no"]),
                                "model": float(r.get("skor", 0.0)),
                                "asli": (r.get("skor_asli_info") or {}).get("skor"),
                            }
                            for r in rows
                        ],
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="bt-sec-hdr">3 · Perbandingan jawaban siswa &amp; kunci acuan</div>', unsafe_allow_html=True)
                _filter_dan_render_soal(paket, rows, key_prefix=f"batch_s_{pilih}")

    if st.session_state.get("guest"):
        st.caption(
            "Mode uji coba: seluruh hasil di atas dapat diperiksa dan diunduh langsung. "
            "Buat akun bila Anda ingin menyimpan riwayat penilaian ke akun pribadi."
        )


@st.cache_resource(show_spinner=False)
def _contoh_siswa_manual() -> list[dict[str, Any]]:
    """Ambil beberapa siswa contoh dari sample_12_siswa.xlsx untuk uji cepat mode manual."""
    if not SAMPLE_XLSX_PATH.exists():
        return []
    try:
        df = pd.read_excel(SAMPLE_XLSX_PATH)
        keluar = []
        for _, r in df.head(4).iterrows():
            keluar.append(
                {
                    "label": f"{r.get('nama', 'Siswa')} — {r.get('sekolah', '')}".strip(" —"),
                    "jawaban": {i: str(r.get(f"jawaban_{i}", "")) for i in range(1, 11)},
                }
            )
        return keluar
    except Exception:
        return []


def render_assessment(user: dict[str, Any]) -> None:
    pasang_css_batch()
    st.markdown('<div class="section-kicker">Lembar penilaian</div>', unsafe_allow_html=True)
    st.title("Penilaian esai otomatis")

    paket, encoder, aes, error = load_model_bundle(str(MODEL_PATH), str(INFERENCE_PATH))
    if error:
        st.error("Mesin penilaian belum siap.")
        st.write(error)
        st.caption(
            "Aplikasi mengambil model_terbaik.pkl dari repository GitHub penelitian. "
            "Jika repository privat, atur [github] token di Streamlit Secrets."
        )
        if st.button("Coba muat ulang model"):
            _load_model_bundle_cached.clear()
            st.rerun()
        return

    soal = paket.get("soal_teks", [])
    if len(soal) != 10:
        st.error(f"Paket model memuat {len(soal)} soal. Aplikasi mengharapkan 10 soal.")
        return

    siapkan_model_latar(paket, encoder)
    bar_status, bar_ket = st.columns([1.2, 2.8], gap="medium")
    with bar_status:
        st.markdown(status_model_html(paket), unsafe_allow_html=True)
    with bar_ket:
        if st.session_state.get("guest"):
            st.caption("Mode uji coba aktif: Anda bebas mencoba penilaian manual maupun unggah berkas kelas serta mengunduh hasilnya.")
        else:
            st.caption("Pemuatan pertama menyiapkan bobot model (±2,7 GB); penilaian berikutnya berjalan cepat.")

    # Sinkronkan mode_input bila sebelumnya disetel lewat kunci lama assessment_mode.
    if "mode_input" not in st.session_state:
        lama = st.session_state.get("assessment_mode")
        st.session_state["mode_input"] = "berkas" if lama == "Unggah berkas" else "manual"
    mode_aktif = st.session_state.get("mode_input", "manual")

    m1, m2 = st.columns(2, gap="small")
    with m1:
        if st.button(
            "Isi Manual (1 Siswa · 10 Soal)",
            key="switch_mode_manual",
            type="primary" if mode_aktif == "manual" else "secondary",
            use_container_width=True,
        ):
            st.session_state["mode_input"] = "manual"
            st.rerun()
    with m2:
        if st.button(
            "Unggah Berkas / Kelas (Banyak Siswa)",
            key="switch_mode_berkas",
            type="primary" if mode_aktif == "berkas" else "secondary",
            use_container_width=True,
        ):
            st.session_state["mode_input"] = "berkas"
            st.rerun()

    st.divider()
    if mode_aktif == "berkas":
        render_batch_upload(paket, encoder, aes)
        return

    total_soal = len(soal)
    draft_answers = st.session_state.setdefault("draft_answers", {})
    for idx in range(1, total_soal + 1):
        draft_answers.setdefault(idx, "")
    st.session_state.setdefault("assessment_question", 1)
    current = max(1, min(int(st.session_state["assessment_question"]), total_soal))

    daftar_contoh = _contoh_siswa_manual()
    if daftar_contoh:
        with st.expander("Ingin uji cepat? Isi otomatis 10 soal dengan contoh jawaban siswa dari dataset"):
            c_pilih, c_isi, c_hapus = st.columns([2.0, 1.1, 0.9], gap="small")
            with c_pilih:
                idx_c = st.selectbox(
                    "Pilih contoh siswa",
                    options=list(range(len(daftar_contoh))),
                    format_func=lambda i: daftar_contoh[i]["label"],
                    key="manual_sample_pick",
                    label_visibility="collapsed",
                )
            with c_isi:
                if st.button("Isi 10 jawaban contoh", key="manual_fill_sample", type="primary", use_container_width=True):
                    for q_i, teks_c in daftar_contoh[idx_c]["jawaban"].items():
                        draft_answers[q_i] = teks_c
                        st.session_state[f"answer_{q_i}"] = teks_c
                    st.rerun()
            with c_hapus:
                if st.button("Kosongkan semua", key="manual_clear_all", use_container_width=True):
                    for q_i in range(1, total_soal + 1):
                        draft_answers[q_i] = ""
                        st.session_state[f"answer_{q_i}"] = ""
                    st.rerun()

    if f"answer_{current}" not in st.session_state:
        st.session_state[f"answer_{current}"] = draft_answers.get(current, "")
    answered_count = sum(bool(str(draft_answers.get(idx, "")).strip()) for idx in range(1, total_soal + 1))

    st.progress(answered_count / total_soal, text=f"{answered_count} dari {total_soal} soal sudah diisi")
    st.markdown("#### Navigasi nomor soal")
    with st.container(key="qnav"):
        for row_start in (1, 6):
            cols = st.columns(5, gap="small")
            for offset, col in enumerate(cols):
                qno = row_start + offset
                with col:
                    is_answered = bool(str(draft_answers.get(qno, "")).strip())
                    label = ("✓ " if is_answered else "○ ") + str(qno)
                    if st.button(
                        label,
                        key=f"assessment_jump_{qno}",
                        type="primary" if qno == current else "secondary",
                        use_container_width=True,
                    ):
                        draft_answers[current] = st.session_state.get(f"answer_{current}", "")
                        st.session_state["assessment_question"] = qno
                        st.rerun()

    with st.container(border=True):
        st.markdown(f'<div class="section-kicker">Soal {current} dari {total_soal}</div>', unsafe_allow_html=True)
        st.markdown(f"### {soal[current - 1]}")
        st.text_area(
            "Jawaban siswa",
            key=f"answer_{current}",
            height=220,
            placeholder="Tulis jawaban esai di sini (bila dikosongkan akan dinilai 0).",
            on_change=lambda q=current: st.session_state["draft_answers"].__setitem__(q, st.session_state.get(f"answer_{q}", "")),
        )

    nav_left, nav_right, nav_review = st.columns([1, 1, 1.6])
    with nav_left:
        if st.button("← Soal sebelumnya", disabled=current == 1, use_container_width=True):
            draft_answers[current] = st.session_state.get(f"answer_{current}", "")
            st.session_state["assessment_question"] = current - 1
            st.rerun()
    with nav_right:
        if st.button("Soal selanjutnya →", disabled=current == total_soal, type="secondary", use_container_width=True):
            draft_answers[current] = st.session_state.get(f"answer_{current}", "")
            st.session_state["assessment_question"] = current + 1
            st.rerun()
    with nav_review:
        if st.button("Periksa & kirim jawaban →", type="primary", use_container_width=True):
            draft_answers[current] = st.session_state.get(f"answer_{current}", "")
            st.session_state["page"] = "assessment_review"
            st.rerun()


def render_assessment_review(user: dict[str, Any]) -> None:
    pasang_css_batch()
    st.markdown('<div class="section-kicker">Pemeriksaan akhir</div>', unsafe_allow_html=True)
    st.title("Periksa jawaban sebelum dinilai")
    paket, encoder, aes, error = load_model_bundle(str(MODEL_PATH), str(INFERENCE_PATH))
    if error:
        st.error(error)
        return
    siapkan_model_latar(paket, encoder)

    soal = paket.get("soal_teks", [])
    draft_answers = st.session_state.get("draft_answers", {})
    answers = [str(draft_answers.get(idx, st.session_state.get(f"answer_{idx}", ""))) for idx in range(1, len(soal) + 1)]
    missing = [idx for idx, answer in enumerate(answers, start=1) if not answer.strip()]
    if missing:
        st.warning(
            "Masih ada jawaban kosong pada soal nomor: "
            + ", ".join(map(str, missing))
            + ". Soal yang kosong otomatis dinilai 0."
        )
    else:
        st.success("Kesepuluh jawaban sudah terisi dan siap dinilai.")

    for idx, (question_text, answer) in enumerate(zip(soal, answers), start=1):
        ringkas = (answer.strip()[:80] + "…") if len(answer.strip()) > 80 else (answer.strip() or "Kosong (dinilai 0)")
        with st.expander(f"Soal {idx} — {ringkas}", expanded=idx in missing[:1]):
            st.markdown(f"**Pertanyaan**\n\n{question_text}")
            st.write(answer if answer.strip() else "*(Kosong — akan dinilai 0)*")
            if st.button("Ubah jawaban soal ini", key=f"review_edit_{idx}"):
                st.session_state["assessment_question"] = idx
                st.session_state["page"] = "assessment"
                st.rerun()

    left, right = st.columns([1, 1.4])
    with left:
        if st.button("← Kembali mengedit jawaban", use_container_width=True):
            st.session_state["assessment_question"] = missing[0] if missing else 1
            st.session_state["page"] = "assessment"
            st.rerun()
    with right:
        submitted = st.button(
            "Kirim dan nilai 10 jawaban sekarang →",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        status = st.status("Menyiapkan mesin penilaian...", expanded=True)
        try:
            tunggu_model_siap(lambda pesan: status.update(label=pesan))
            status.update(label="Menghitung skor rubrik 10 jawaban...")
            result = aes.total_siswa(paket, answers, encoder)
            status.update(label="Penilaian selesai.", state="complete", expanded=False)

            response_rows = []
            for idx, item in enumerate(result["per_soal"], start=1):
                response_rows.append(
                    {
                        "question_no": idx,
                        "question_text": str(soal[idx - 1]),
                        "answer_text": answers[idx - 1],
                        **item,
                    }
                )

            if st.session_state.get("guest", False):
                st.session_state["trial_result"] = {
                    "result": result,
                    "responses": response_rows,
                    "model_scenario": str(paket.get("skenario", "S3 Hybrid")),
                    "model_qwk": model_qwk(paket),
                }
                st.session_state["single_result_tab"] = "detail"
                target_page = "trial_result"
            else:
                attempt_id = save_attempt(
                    user_id=user["id"],
                    result=result,
                    responses=response_rows,
                    model_scenario=str(paket.get("skenario", "S3 Hybrid")),
                    model_qwk=model_qwk(paket),
                )
                st.session_state["last_attempt_id"] = attempt_id
                st.session_state["single_result_tab"] = "detail"
                target_page = "result"
            for idx in range(1, len(soal) + 1):
                st.session_state.pop(f"answer_{idx}", None)
            st.session_state.pop("draft_answers", None)
            st.session_state.pop("assessment_question", None)
            st.session_state["page"] = target_page
            st.rerun()
        except Exception as exc:
            status.update(label="Penilaian gagal dijalankan.", state="error", expanded=True)
            st.error(f"Penilaian gagal dijalankan: {type(exc).__name__}: {exc}")
            st.caption("Periksa koneksi internet, ketersediaan memori, dan kesesuaian versi pustaka model.")


def tabel_skor_butir(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Tabel ringkas satu baris per soal: skor model, skor asli (bila tersedia), rentang, dan empat aspek rubrik."""
    asli_list = []
    for nomor, item in enumerate(rows, start=1):
        no_soal = int(item.get("question_no", nomor))
        info = item.get("skor_asli_info")
        if info is None and item.get("answer_text") is not None:
            info = cari_skor_asli_soal(no_soal, str(item.get("answer_text", "")))
        asli_list.append(info)
    tampilkan_asli = any(a and a.get("skor") is not None for a in asli_list)

    data = []
    for nomor, (item, info_asli) in enumerate(zip(rows, asli_list), start=1):
        no_soal = int(item.get("question_no", nomor))
        skor = float(item.get("skor", item.get("score_decimal", 0.0)))
        bulat = int(item.get("skor_bulat", item.get("score_rounded", round(skor))))
        baris_tabel: dict[str, Any] = {
            "Soal": f"Soal {no_soal}",
            "Skor Model": round(skor, 2),
            "Skor Bulat": bulat,
        }
        if tampilkan_asli:
            skor_guru = float(info_asli["skor"]) if (info_asli and info_asli.get("skor") is not None) else None
            baris_tabel["Skor Asli (Guru)"] = round(skor_guru, 2) if skor_guru is not None else None
            baris_tabel["Selisih"] = round(skor - skor_guru, 2) if skor_guru is not None else None
        baris_tabel.update(
            {
                "Perkiraan": rentang_skor(skor, MARGIN_BUTIR, 10.0),
                "Isi": round(float(item.get("isi", 0.0)), 2),
                "Organisasi": round(float(item.get("organisasi", 0.0)), 2),
                "Tata bahasa": round(float(item.get("tata_bahasa", 0.0)), 2),
                "Mekanik": round(float(item.get("mekanik", 0.0)), 2),
            }
        )
        data.append(baris_tabel)
    return pd.DataFrame(data)


def panel_ringkasan_skor(
    total_bulat: float,
    total_desimal: float,
    jumlah: int,
    judul: str = "Total skor",
    catatan: str = "jawaban dinilai",
) -> None:
    """Metrik total di kiri dan kartu rentang perkiraan di kanan, satu baris."""
    nilai = float(total_desimal)
    kiri, kanan = st.columns([1.0, 1.8], gap="large")
    with kiri:
        st.metric(judul, f"{format_number(nilai, 1)} / 100")
        st.caption(f"Setara {int(round(nilai))} dari 100 · {jumlah} {catatan}")
    with kanan:
        st.markdown(
            kartu_rentang_html(float(total_desimal), MARGIN_TOTAL),
            unsafe_allow_html=True,
        )


def peringatan_nilai_estimasi() -> None:
    """Catatan ringkas bahwa skor model adalah estimasi pendamping guru."""
    st.markdown(
        f'<div class="bt-note"><b>Catatan penilaian:</b> skor di atas merupakan estimasi model '
        f'(toleransi sekitar <b>±{format_number(MARGIN_TOTAL, 1)} poin</b> pada skala 0–100). '
        "Tinjau kembali jawaban berskor rendah atau yang berbeda jauh dari ekspektasi guru.</div>",
        unsafe_allow_html=True,
    )


def _render_isi_hasil_tunggal(
    nama_label: str,
    sub_label: str,
    total_dec: float,
    rows: list[dict[str, Any]],
    key_prefix: str,
) -> pd.DataFrame:
    """Tampilan terpadu hasil penilaian 1 siswa (dipakai mode uji coba & akun login)."""
    pasang_css_batch()
    paket_aktif, _, _, _ = load_model_bundle(str(MODEL_PATH), str(INFERENCE_PATH))

    enriched = []
    asli_angka = []
    for idx, r in enumerate(rows, start=1):
        no_q = int(r.get("question_no", idx))
        skor_q = float(r.get("skor", r.get("score_decimal", 0.0)))
        info_asli = cari_skor_asli_soal(no_q, str(r.get("answer_text", "")))
        if info_asli and info_asli.get("skor") is not None:
            asli_angka.append(float(info_asli["skor"]))
        enriched.append({**r, "question_no": no_q, "skor": skor_q, "skor_asli_info": info_asli})

    total_asli = sum(asli_angka) if len(asli_angka) == len(enriched) and enriched else None
    st.markdown(
        batch_ui.header_siswa_html(
            nama_label,
            sub_label,
            total_dec,
            total_asli,
            [
                {
                    "no": int(r["question_no"]),
                    "model": float(r["skor"]),
                    "asli": (r.get("skor_asli_info") or {}).get("skor"),
                }
                for r in enriched
            ],
            margin_estimasi=MARGIN_TOTAL,
        ),
        unsafe_allow_html=True,
    )
    peringatan_nilai_estimasi()

    tab_aktif = st.session_state.get("single_result_tab", "detail")
    if tab_aktif not in {"detail", "grafik"}:
        tab_aktif = "detail"
    t1, t2 = st.columns(2, gap="small")
    with t1:
        if st.button(
            "1. Rincian Jawaban Siswa & Kunci Acuan (Soal 1–10)",
            key=f"{key_prefix}_tab_detail",
            type="primary" if tab_aktif == "detail" else "secondary",
            use_container_width=True,
        ):
            st.session_state["single_result_tab"] = "detail"
            st.rerun()
    with t2:
        if st.button(
            "2. Tabel Ringkasan & Grafik Rubrik",
            key=f"{key_prefix}_tab_grafik",
            type="primary" if tab_aktif == "grafik" else "secondary",
            use_container_width=True,
        ):
            st.session_state["single_result_tab"] = "grafik"
            st.rerun()

    tabel_df = tabel_skor_butir(enriched)
    if tab_aktif == "detail":
        _filter_dan_render_soal(paket_aktif, enriched, key_prefix=key_prefix)
    else:
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            grafik_skor_butir(
                [int(r["question_no"]) for r in enriched],
                [float(r["skor"]) for r in enriched],
            )
        with kanan:
            grafik_capaian_rubrik(enriched)
        tampilkan_tabel(tabel_df, hide_index=True, use_container_width=True)
        render_keterangan_rubrik()
        render_penjelasan_rentang()

    return tabel_df


def render_attempt_result(attempt_id: int, viewer: dict[str, Any]) -> None:
    pasang_css_batch()
    record = attempt_record(attempt_id)
    if record is None:
        st.error("Data pengerjaan tidak ditemukan.")
        return
    if viewer["role"] != "admin" and record["user_id"] != viewer["id"]:
        st.error("Kamu tidak memiliki akses ke hasil ini.")
        return

    detail = attempt_responses(attempt_id)
    csv_frame = detail.copy()
    if not csv_frame.empty:
        csv_frame.insert(
            csv_frame.columns.get_loc("score_decimal") + 1,
            "perkiraan_rentang_skor",
            kolom_rentang_butir(csv_frame),
        )

    nav_a, nav_b, nav_c = st.columns([1.3, 1.3, 1.4], gap="small")
    with nav_a:
        if viewer["role"] == "admin":
            if st.button("← Daftar hasil", use_container_width=True):
                go("admin_results")
        else:
            if st.button("← Dashboard", use_container_width=True):
                go("dashboard")
    with nav_b:
        if viewer["role"] == "user":
            if st.button("Nilai siswa baru", type="primary", use_container_width=True):
                st.session_state["mode_input"] = "manual"
                go("assessment")
    with nav_c:
        if not csv_frame.empty:
            st.download_button(
                "Unduh hasil (CSV)",
                data=csv_frame.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"hasil_penilaian_{attempt_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.markdown('<div class="section-kicker">Hasil penilaian</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="bt-title">Hasil pengerjaan #{attempt_id}</div>', unsafe_allow_html=True)

    if not detail.empty:
        _render_isi_hasil_tunggal(
            str(record["full_name"]),
            f"{record['username']} · {record['created_at']}",
            float(record["total_decimal"]),
            detail.to_dict("records"),
            key_prefix=f"attempt_{attempt_id}",
        )


def render_trial_result() -> None:
    pasang_css_batch()
    trial = st.session_state.get("trial_result")
    if not trial:
        st.info("Belum ada hasil uji coba pada sesi ini.")
        if st.button("Mulai penilaian uji coba", type="primary"):
            start_guest_trial()
        return

    result = trial["result"]
    responses = trial["responses"]
    rows_trial = [{"question_no": idx, **resp} for idx, resp in enumerate(responses, start=1)]
    tabel_unduh = tabel_skor_butir(rows_trial).copy()
    tabel_unduh["Jawaban Siswa"] = [str(r.get("answer_text", "")) for r in rows_trial]

    top_a, top_b, top_c = st.columns([1.4, 1.4, 1.4], gap="small")
    with top_a:
        if st.button("← Nilai siswa lain", type="primary", use_container_width=True):
            st.session_state["mode_input"] = "manual"
            start_guest_trial()
    with top_b:
        if st.button("Coba unggah berkas kelas", use_container_width=True):
            st.session_state["mode_input"] = "berkas"
            go("assessment")
    with top_c:
        st.download_button(
            "Unduh rincian hasil (CSV)",
            data=tabel_unduh.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_uji_coba_esai.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown('<div class="section-kicker">Hasil penilaian uji coba</div>', unsafe_allow_html=True)
    st.markdown('<div class="bt-title">Rincian nilai &amp; perbandingan jawaban</div>', unsafe_allow_html=True)

    _render_isi_hasil_tunggal(
        "Siswa Uji Coba",
        f"Model {trial.get('model_scenario', 'S3 Hybrid')} · 10 butir esai",
        float(result["total_desimal"]),
        rows_trial,
        key_prefix="trial_detail",
    )

    st.divider()
    k_info, k_daftar, k_masuk = st.columns([2.2, 1.0, 0.8], gap="small")
    with k_info:
        st.caption(
            "Mode uji coba: Anda bebas menilai ulang atau mengunduh CSV. "
            "Buat akun bila ingin menyimpan seluruh riwayat penilaian ke database."
        )
    with k_daftar:
        if st.button("Buat akun guru", key="trial_res_register", use_container_width=True):
            go("register")
    with k_masuk:
        if st.button("Masuk", key="trial_res_login", use_container_width=True):
            go("login")


def render_history(user: dict[str, Any]) -> None:
    st.markdown('<div class="section-kicker">Riwayat pengguna</div>', unsafe_allow_html=True)
    st.title("Riwayat penilaian")
    data = user_attempts(user["id"])
    if data.empty:
        st.info("Belum ada pengerjaan yang tersimpan.")
        if st.button("Mulai penilaian", type="primary"):
            go("assessment")
        return

    display = data.rename(
        columns={
            "id": "ID",
            "created_at": "Waktu",
            "total_decimal": "Nilai desimal",
            "total_rounded": "Nilai / 100",
            "answer_count": "Jawaban",
            "model_scenario": "Model",
        }
    )
    display.insert(
        display.columns.get_loc("Nilai desimal") + 1,
        "Perkiraan rentang",
        kolom_rentang_total(data),
    )
    tampilkan_tabel(
        display[
            ["ID", "Waktu", "Nilai / 100", "Nilai desimal", "Perkiraan rentang", "Jawaban", "Model"]
        ].style.format({"Nilai desimal": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Tren nilai")
    grafik_tren_nilai(data)

    st.markdown("### Buka rincian")
    choices = {
        f"#{int(row['id'])} · {int(row['total_rounded'])}/100 · {row['created_at']}": int(row["id"])
        for _, row in data.iterrows()
    }
    selected_label = st.selectbox("Pilih pengerjaan", list(choices.keys()))
    if st.button("Lihat hasil", type="primary"):
        st.session_state["last_attempt_id"] = choices[selected_label]
        go("result")


def render_profile(user: dict[str, Any]) -> None:
    st.markdown('<div class="section-kicker">Akun pengguna</div>', unsafe_allow_html=True)
    st.title("Profil")
    with st.form("profile_form"):
        st.text_input("Username", value=user["username"], disabled=True)
        full_name = st.text_input("Nama lengkap", value=user["full_name"])
        email = st.text_input("Email", value=user.get("email") or "")
        submitted = st.form_submit_button("Simpan perubahan", type="primary")

    if submitted:
        if len(full_name.strip()) < 2:
            st.error("Nama lengkap perlu diisi.")
        else:
            update_profile(user["id"], full_name, email)
            st.session_state["user"]["full_name"] = full_name.strip()
            st.session_state["user"]["email"] = email.strip()
            st.success("Profil berhasil diperbarui.")


def render_admin_dashboard() -> None:
    st.markdown('<div class="section-kicker">Panel administrator</div>', unsafe_allow_html=True)
    st.title("Ringkasan aplikasi")
    users = list_users()
    attempts = all_attempts()

    n_users = int((users["role"] == "user").sum()) if not users.empty else 0
    n_attempts = len(attempts)
    avg_score = float(attempts["total_rounded"].mean()) if n_attempts else 0.0
    active_users = int(((users["role"] == "user") & (users["is_active"] == 1)).sum()) if not users.empty else 0

    a, b, c, d = st.columns(4)
    with a:
        stat_card("Pengguna terdaftar", str(n_users), "Tidak termasuk admin")
    with b:
        stat_card("Akun aktif", str(active_users), "Pengguna yang dapat masuk")
    with c:
        stat_card("Paket dinilai", str(n_attempts), "Seluruh akun")
    with d:
        stat_card("Rata-rata nilai", f"{avg_score:.1f}" if n_attempts else "—", "Skala 0–100")

    if n_attempts:
        st.markdown("### Sebaran nilai")
        grafik_distribusi_nilai(attempts)

    st.markdown("### Aktivitas terbaru")
    if attempts.empty:
        st.info("Belum ada penilaian yang masuk.")
    else:
        tampilkan_tabel(
            attempts.head(10)[
                ["id", "created_at", "username", "full_name", "total_rounded", "model_scenario"]
            ].rename(
                columns={
                    "id": "ID",
                    "created_at": "Waktu",
                    "username": "Username",
                    "full_name": "Nama",
                    "total_rounded": "Nilai / 100",
                    "model_scenario": "Model",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Buka seluruh hasil penilaian", type="primary"):
        go("admin_results")


def render_admin_results() -> None:
    st.markdown('<div class="section-kicker">Panel administrator</div>', unsafe_allow_html=True)
    st.title("Seluruh hasil penilaian")
    data = all_attempts()

    if data.empty:
        st.info("Belum ada hasil penilaian.")
        return

    search = st.text_input("Cari berdasarkan username atau nama")
    if search.strip():
        mask = (
            data["username"].str.contains(search.strip(), case=False, na=False)
            | data["full_name"].str.contains(search.strip(), case=False, na=False)
        )
        filtered = data[mask].copy()
    else:
        filtered = data.copy()

    st.caption(f"{len(filtered)} pengerjaan ditampilkan.")
    view = filtered.rename(
        columns={
            "id": "ID",
            "created_at": "Waktu",
            "username": "Username",
            "full_name": "Nama",
            "total_decimal": "Nilai desimal",
            "total_rounded": "Nilai / 100",
            "answer_count": "Jawaban",
            "model_scenario": "Model",
        }
    )
    view.insert(
        view.columns.get_loc("Nilai desimal") + 1,
        "Perkiraan rentang",
        kolom_rentang_total(filtered),
    )
    tampilkan_tabel(
        view[
            [
                "ID", "Waktu", "Username", "Nama", "Nilai / 100", "Nilai desimal",
                "Perkiraan rentang", "Jawaban", "Model",
            ]
        ].style.format({"Nilai desimal": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    csv_frame = admin_export_data()
    if not csv_frame.empty:
        csv_frame.insert(
            csv_frame.columns.get_loc("total_decimal") + 1,
            "perkiraan_rentang_total",
            kolom_rentang_total(csv_frame),
        )
        csv_frame.insert(
            csv_frame.columns.get_loc("score_decimal") + 1,
            "perkiraan_rentang_skor",
            kolom_rentang_butir(csv_frame),
        )
    st.download_button(
        "Unduh seluruh data penilaian (CSV)",
        data=csv_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="data_penilaian_esai.csv",
        mime="text/csv",
    )

    st.markdown("### Lihat rincian pengerjaan")
    if not filtered.empty:
        choices = {
            f"#{int(row['id'])} · {row['username']} · {int(row['total_rounded'])}/100": int(row["id"])
            for _, row in filtered.iterrows()
        }
        selected = st.selectbox("Pilih pengerjaan", list(choices.keys()))
        if st.button("Buka rincian", type="primary"):
            st.session_state["last_attempt_id"] = choices[selected]
            go("result")


def render_admin_users(current: dict[str, Any]) -> None:
    st.markdown('<div class="section-kicker">Panel administrator</div>', unsafe_allow_html=True)
    st.title("Manajemen pengguna")
    users = list_users()
    if users.empty:
        st.info("Belum ada akun pengguna.")
        return

    tampilkan_tabel(
        users[["username", "full_name", "email", "role", "is_active", "created_at"]].rename(
            columns={
                "username": "Username",
                "full_name": "Nama",
                "email": "Email",
                "role": "Peran",
                "is_active": "Aktif",
                "created_at": "Terdaftar",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Ubah status akun")
    non_admin = users[users["role"] == "user"]
    if non_admin.empty:
        st.caption("Belum ada akun pengguna yang dapat dikelola.")
        return

    options = {
        f"{row['username']} · {row['full_name']}": int(row["id"])
        for _, row in non_admin.iterrows()
    }
    label = st.selectbox("Pilih akun", list(options.keys()))
    selected_id = options[label]
    selected_row = non_admin[non_admin["id"] == selected_id].iloc[0]
    is_active = bool(selected_row["is_active"])

    st.caption("Status saat ini: " + ("Aktif" if is_active else "Nonaktif"))
    button_label = "Nonaktifkan akun" if is_active else "Aktifkan akun"
    if st.button(button_label, type="primary"):
        set_user_active(selected_id, not is_active)
        st.success("Status akun diperbarui.")
        st.rerun()


def render_admin_model() -> None:
    st.markdown('<div class="section-kicker">Panel administrator</div>', unsafe_allow_html=True)
    st.title("Informasi model penelitian")

    paket, encoder, aes, error = load_model_bundle(str(MODEL_PATH), str(INFERENCE_PATH))
    if error:
        st.warning("Paket model belum terpasang atau belum dapat dibaca.")
        st.write(error)
        st.caption("Model diambil otomatis dari repository GitHub penelitian. Jika repository privat, isi token baca pada Streamlit Secrets.")
    else:
        st.success(f"Paket aktif: {paket.get('skenario', 'Tidak diketahui')}")
        alpha_paket = paket.get("alpha")
        alpha_text = format_number(float(alpha_paket), 4) if alpha_paket is not None else "—"
        st.caption(
            f"Versi paket {paket.get('versi', '—')} · alpha Ridge {alpha_text} · "
            f"sumber {MODEL_GITHUB_REPO}/{METRIC_RUN}/model_terbaik.pkl"
        )
        st.write("Model embedding:", ", ".join(paket.get("model_names", {}).values()))
        st.write("Panjang token maksimum:", paket.get("max_len", "—"))
        st.write("Jumlah soal:", len(paket.get("soal_teks", [])))
        st.write("Jumlah fitur numerik:", len(paket.get("nama_fitur_numerik", [])))

        evaluation = paket.get("evaluasi_cv", {})
        if evaluation:
            cols = st.columns(4)
            for col, key, label in zip(
                cols,
                ("QWK", "AC2_q", "AC2_l", "MAE"),
                ("QWK", "Gwet AC2-q", "Gwet AC2-l", "MAE"),
            ):
                with col:
                    value = evaluation.get(key)
                    st.metric(label, f"{float(value):.4f}" if value is not None else "—")

    st.markdown("### Perbandingan tiga skenario")
    baris = []
    for nama, metrik in STATIC_MODEL_RESULTS.items():
        ci = BOOTSTRAP_CI.get(nama)
        baris.append(
            {
                "Skenario": nama,
                "QWK tuned": metrik["QWK"],
                "MAE": metrik["MAE"],
                "RMSE": metrik["RMSE"],
                "ΔQWK (S3 − pembanding)": None if ci is None else ci["delta"],
                "CI 95% bawah": None if ci is None else ci["bawah"],
                "CI 95% atas": None if ci is None else ci["atas"],
                "Beda terbukti (Holm)": "—" if ci is None else ("Ya" if ci["beda"] else "Belum"),
            }
        )
    table = pd.DataFrame(baris)
    tampilkan_tabel(
        table.style.format(
            {
                "QWK tuned": "{:.4f}",
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "ΔQWK (S3 − pembanding)": "{:.4f}",
                "CI 95% bawah": "{:.4f}",
                "CI 95% atas": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"Sumber: {MODEL_GITHUB_REPO}/{METRIC_RUN}/hasil_pemilihan_model.csv dan "
        "hasil_pemilihan_model_uji.csv. Snapshot terbaru pada README repository berasal dari "
        "run eksperimen lain, sehingga angkanya berbeda; aplikasi ini memakai paket "
        "model_terbaik.pkl dari run di atas."
    )
    st.info(
        "S3 dipilih karena QWK tuned tertinggi. Bootstrap menunjukkan S3 setara dengan S1 "
        "dan berbeda dari S2 pada data evaluasi ini. Hasil satu seed belum membuktikan "
        "keunggulan yang stabil pada pembagian data lain."
    )
    st.markdown(
        """
        **Catatan infrastruktur:** paket `.pkl` hanya menyimpan parameter Ridge, scaler,
        cutpoint, teks soal/kunci, dan embedding kunci. Bobot BGE-M3 serta IndoELECTRA
        diunduh dari Hugging Face ketika inferensi pertama kali dijalankan.
        """
    )


# ---------------------------------------------------------------------
# Router aplikasi
# ---------------------------------------------------------------------
init_database()

if "page" not in st.session_state:
    st.session_state["page"] = "home"

user = current_user()
guest = bool(st.session_state.get("guest", False))
if user is not None and guest:
    guest = False
    st.session_state.pop("guest", None)
    st.session_state.pop("trial_result", None)
    st.session_state.pop("guest_gate", None)
page = st.session_state.get("page", "home")

if guest and page not in {"home", "about", "login", "register", "assessment", "assessment_review", "trial_result", "batch_result"}:
    page = "assessment"
    st.session_state["page"] = page
elif user is None and page not in {"home", "about", "login", "register"} and not guest:
    page = "login"
    st.session_state["page"] = page
elif user is not None and page in {"login", "register"}:
    page = "admin_dashboard" if user["role"] == "admin" else "dashboard"
    st.session_state["page"] = page
elif user is not None and user["role"] == "user" and page.startswith("admin_"):
    page = "dashboard"
    st.session_state["page"] = page
elif user is not None and user["role"] == "admin" and page in {"dashboard", "assessment", "assessment_review", "history", "profile"}:
    page = "admin_dashboard"
    st.session_state["page"] = page

render_topbar()
tampilkan_loading_awal()

if page == "home":
    render_landing()
elif page == "about":
    render_about()
elif page == "login":
    render_login()
elif page == "register":
    render_register()
elif page == "dashboard" and user:
    render_user_dashboard(user)
elif page == "assessment" and ((user and user["role"] == "user") or guest):
    render_assessment(GUEST_USER if guest else user)
elif page == "assessment_review" and ((user and user["role"] == "user") or guest):
    render_assessment_review(GUEST_USER if guest else user)
elif page == "trial_result" and guest:
    render_trial_result()
elif page == "batch_result" and ((user and user["role"] == "user") or guest):
    render_batch_result()
elif page == "history" and user and user["role"] == "user":
    render_history(user)
elif page == "profile" and user and user["role"] == "user":
    render_profile(user)
elif page == "result" and user:
    attempt_id = st.session_state.get("last_attempt_id")
    if attempt_id is None:
        go("dashboard" if user["role"] == "user" else "admin_dashboard")
    else:
        render_attempt_result(int(attempt_id), user)
elif page == "admin_dashboard" and user and user["role"] == "admin":
    render_admin_dashboard()
elif page == "admin_results" and user and user["role"] == "admin":
    render_admin_results()
elif page == "admin_users" and user and user["role"] == "admin":
    render_admin_users(user)
elif page == "admin_model" and user and user["role"] == "admin":
    render_admin_model()
else:
    render_landing()

render_footer()
