from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


@pytest.fixture()
def app_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("AES_DB_PATH", str(tmp_path / "flow.db"))
    monkeypatch.setenv("AES_MODEL_PATH", str(ROOT / "model_terbaik.pkl"))
    monkeypatch.setenv("AES_WARMUP_MODELS", "0")
    return APP


def fresh() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def click(at: AppTest, teks: str) -> AppTest:
    cocok = [tombol for tombol in at.button if teks in tombol.label]
    assert cocok, f"Tombol '{teks}' tidak ada. Tombol tersedia: {[b.label for b in at.button]}"
    cocok[-1].click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def teks_halaman(at: AppTest) -> str:
    bagian = []
    for nama in ("markdown", "title", "header", "subheader", "caption", "success", "info", "warning"):
        for item in getattr(at, nama):
            bagian.append(str(item.value))
    return " ".join(bagian)


def test_landing_menampilkan_identitas_penulis_dan_data_penelitian(app_ready):
    at = fresh()
    isi = teks_halaman(at)

    assert "Ruang Nilai" in isi
    assert "Arraffi Abqori Nur Azizi" in isi
    assert "S1 Sistem Informasi" in isi
    assert "Universitas Trunojoyo Madura" in isi
    assert "linkedin.com/in/arraffi-abqori-nur-azizi" in isi
    assert "Information Systems Student" in isi
    assert "2.590" in isi

    assert "Untuk guru" in isi
    assert "tanpa menyimpan data" in isi

    label = [tombol.label for tombol in at.button]
    assert any("Mulai uji coba guru" in teks for teks in label)
    assert any("Mulai menggunakan aplikasi" in teks for teks in label)


def test_halaman_terlindungi_dialihkan_ke_login(app_ready):
    at = fresh()
    at.session_state["page"] = "admin_dashboard"
    at.run()
    assert not at.exception
    assert at.session_state["page"] == "login"
    assert "Masuk ke Ruang Nilai" in teks_halaman(at)


def test_alur_daftar_lalu_masuk(app_ready):
    at = fresh()
    at = click(at, "Daftar")
    assert at.session_state["page"] == "register"
    assert len(at.text_input) == 5

    at.text_input[0].set_value("Arraffi Abqori Nur Azizi")
    at.text_input[1].set_value("arraffi.a")
    at.text_input[2].set_value("arraffi@example.com")
    at.text_input[3].set_value("rahasia123")
    at.text_input[4].set_value("rahasia123")
    at = click(at, "Daftar")

    assert at.session_state["page"] == "login"
    assert any("Akun berhasil dibuat" in item.value for item in at.success)

    at.text_input[0].set_value("arraffi.a")
    at.text_input[1].set_value("rahasia123")
    at = click(at, "Masuk")

    assert at.session_state["user"]["username"] == "arraffi.a"
    assert at.session_state["page"] == "dashboard"
    assert "Selamat datang, Arraffi Abqori Nur Azizi" in teks_halaman(at)


def test_alur_uji_coba_tanpa_akun_sampai_pemeriksaan_jawaban(app_ready):
    at = fresh()
    at = click(at, "Mulai uji coba guru")

    assert at.session_state["guest"] is True
    assert at.session_state["page"] == "assessment"
    assert "Penilaian esai" in teks_halaman(at)
    assert len(at.text_area) == 1

    at.text_area[0].set_value("Poster adalah media publikasi yang berisi gambar dan tulisan.")
    at.run()
    assert not at.exception
    assert at.session_state["draft_answers"][1].startswith("Poster adalah media publikasi")

    at = click(at, "Selanjutnya")
    assert at.session_state["assessment_question"] == 2
    assert at.session_state["draft_answers"][1].startswith("Poster adalah media publikasi")

    at = click(at, "10")
    assert at.session_state["assessment_question"] == 10

    at = click(at, "Periksa jawaban")
    assert at.session_state["page"] == "assessment_review"
    assert any("kosong" in item.value for item in at.warning)

    simpan = [tombol for tombol in at.button if "Kirim dan nilai" in tombol.label]
    assert simpan
    nonaktif = getattr(simpan[0], "disabled", None)
    if nonaktif is None:
        nonaktif = simpan[0].proto.disabled
    assert nonaktif is True
    assert "Poster adalah media publikasi" in teks_halaman(at)


def _trial_state() -> dict:
    per_soal = [
        {
            "isi": 3.5,
            "organisasi": 1.9,
            "tata_bahasa": 1.9,
            "mekanik": 1.9,
            "skor": 9.2,
            "skor_bulat": 9,
        }
        for _ in range(10)
    ]
    responses = [
        {"question_text": f"Pertanyaan {nomor}", "answer_text": "Jawaban uji.", **item}
        for nomor, item in enumerate(per_soal, start=1)
    ]
    return {
        "result": {"total_desimal": 92.0, "total_bulat": 90, "per_soal": per_soal},
        "responses": responses,
        "model_scenario": "S3 Hybrid",
        "model_qwk": 0.725,
    }


def test_hasil_uji_coba_meminta_akun_untuk_unduh_dan_lanjut(app_ready, tmp_path):
    import sqlite3

    at = fresh()
    at.session_state["guest"] = True
    at.session_state["trial_result"] = _trial_state()
    at.session_state["page"] = "trial_result"
    at.run()
    assert not at.exception
    assert at.session_state["page"] == "trial_result"
    assert "Hasil penilaian uji coba" in teks_halaman(at)
    assert any("belum disimpan" in item.value for item in at.info)

    at = click(at, "Unduh hasil (CSV)")
    assert at.session_state["guest_gate"] == "unduh"
    assert any("Mengunduh hasil memerlukan akun" in item.value for item in at.warning)
    assert at.session_state["page"] == "trial_result"

    at = click(at, "Nilai siswa berikutnya")
    assert at.session_state["guest_gate"] == "nilai_siswa"
    assert any("menilai siswa berikutnya" in item.value for item in at.warning)

    with sqlite3.connect(tmp_path / "flow.db") as conn:
        jumlah = conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        tamu = conn.execute("SELECT COUNT(*) FROM users WHERE username = 'tamu'").fetchone()[0]
    assert jumlah == 0, "hasil uji coba tidak boleh masuk database"
    assert tamu == 0, "uji coba tidak boleh membuat baris pengguna"

    at = click(at, "Buat akun")
    assert at.session_state["page"] == "register"


def test_admin_masuk_dan_melihat_hasil_serta_model(app_ready, tmp_path):
    # Daftarkan akun lewat UI, lalu naikkan perannya menjadi admin di database
    # agar pengujian tidak bergantung pada isi .streamlit/secrets.toml lokal.
    at = fresh()
    at = click(at, "Daftar")
    at.text_input[0].set_value("Admin Penguji")
    at.text_input[1].set_value("admin.uji")
    at.text_input[2].set_value("admin@example.com")
    at.text_input[3].set_value("rahasia123")
    at.text_input[4].set_value("rahasia123")
    at = click(at, "Daftar")
    assert at.session_state["page"] == "login"

    import sqlite3

    with sqlite3.connect(tmp_path / "flow.db") as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE username = 'admin.uji'")

    at = fresh()
    at = click(at, "Masuk")
    at.text_input[0].set_value("admin.uji")
    at.text_input[1].set_value("rahasia123")
    at = click(at, "Masuk")

    assert at.session_state["user"]["role"] == "admin"
    assert at.session_state["page"] == "admin_dashboard"
    assert "Ringkasan aplikasi" in teks_halaman(at)

    at = click(at, "Model")
    assert at.session_state["page"] == "admin_model"
    assert "Informasi model penelitian" in teks_halaman(at)
    assert any("S3 Hybrid" in item.value for item in at.success)
    assert any("QWK tuned" in str(tabel.value) for tabel in at.dataframe)
    assert any("hasil_pemilihan_model" in item.value for item in at.caption)

    at = click(at, "Pengguna")
    assert at.session_state["page"] == "admin_users"
    assert "Manajemen pengguna" in teks_halaman(at)
