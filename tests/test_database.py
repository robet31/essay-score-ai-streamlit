from __future__ import annotations

import pytest


def _attempt_payload() -> tuple[dict, list[dict]]:
    per_soal = [
        {
            "isi": 3.2,
            "organisasi": 1.5,
            "tata_bahasa": 1.8,
            "mekanik": 1.9,
            "skor": 8.4,
            "skor_bulat": 8,
        }
        for _ in range(10)
    ]
    result = {"total_desimal": 84.0, "total_bulat": 80, "per_soal": per_soal}
    responses = [
        {
            "question_text": f"Pertanyaan {nomor}",
            "answer_text": f"Jawaban peserta untuk soal {nomor}",
            **item,
        }
        for nomor, item in enumerate(per_soal, start=1)
    ]
    return result, responses


def test_daftar_dan_masuk_pengguna(aes_app):
    ok, pesan = aes_app.create_user(
        "Arraffi.A", "Arraffi Abqori Nur Azizi", "arraffi@example.com", "rahasia123"
    )
    assert ok, pesan

    user = aes_app.authenticate("ARRAFFI.A", "rahasia123")
    assert user is not None
    assert user["role"] == "user"
    assert user["full_name"] == "Arraffi Abqori Nur Azizi"
    assert user["email"] == "arraffi@example.com"

    assert aes_app.authenticate("arraffi.a", "kata-sandi-salah") is None
    assert aes_app.authenticate("tidak-ada", "rahasia123") is None


def test_pendaftaran_menolak_input_tidak_valid(aes_app):
    ok, pesan = aes_app.create_user("ab", "Nama Uji", "", "rahasia123")
    assert not ok and "Username" in pesan

    ok, pesan = aes_app.create_user("nama spasi", "Nama Uji", "", "rahasia123")
    assert not ok and "Username" in pesan

    ok, pesan = aes_app.create_user("pengguna.satu", "N", "", "rahasia123")
    assert not ok and "Nama lengkap" in pesan

    ok, pesan = aes_app.create_user("pengguna.dua", "Nama Uji", "", "pendek")
    assert not ok and "minimal 8" in pesan

    assert aes_app.create_user("pengguna.satu", "Nama Uji", "", "rahasia123")[0]
    ok, pesan = aes_app.create_user("pengguna.satu", "Nama Lain", "", "rahasia123")
    assert not ok and "sudah digunakan" in pesan


def test_akun_nonaktif_tidak_bisa_masuk(aes_app):
    aes_app.create_user("pengguna.aktif", "Nama Uji", "", "rahasia123")
    user = aes_app.authenticate("pengguna.aktif", "rahasia123")
    assert user is not None

    aes_app.set_user_active(user["id"], False)
    assert aes_app.authenticate("pengguna.aktif", "rahasia123") is None

    aes_app.set_user_active(user["id"], True)
    assert aes_app.authenticate("pengguna.aktif", "rahasia123") is not None


def test_admin_tidak_bisa_dinonaktifkan(tmp_path, monkeypatch):
    from conftest import load_app

    monkeypatch.setenv("AES_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("AES_ADMIN_PASSWORD", "adminpass123")
    app = load_app(tmp_path, monkeypatch)

    admin = app.authenticate("admin", "adminpass123")
    assert admin is not None and admin["role"] == "admin"

    app.set_user_active(admin["id"], False)
    assert app.authenticate("admin", "adminpass123") is not None


def test_profil_diperbarui(aes_app):
    aes_app.create_user("pengguna.profil", "Nama Awal", "", "rahasia123")
    user = aes_app.authenticate("pengguna.profil", "rahasia123")
    assert user is not None

    aes_app.update_profile(user["id"], "Nama Baru", "baru@example.com")
    updated = aes_app.authenticate("pengguna.profil", "rahasia123")
    assert updated is not None
    assert updated["full_name"] == "Nama Baru"
    assert updated["email"] == "baru@example.com"

    users = aes_app.list_users()
    assert {"username", "full_name", "email", "role", "is_active"}.issubset(users.columns)
    assert "pengguna.profil" in users["username"].tolist()


def test_simpan_dan_baca_hasil_penilaian(aes_app):
    aes_app.create_user("pengguna.hasil", "Nama Uji", "", "rahasia123")
    user = aes_app.authenticate("pengguna.hasil", "rahasia123")
    assert user is not None

    result, responses = _attempt_payload()
    attempt_id = aes_app.save_attempt(
        user_id=user["id"],
        result=result,
        responses=responses,
        model_scenario="S3 Hybrid",
        model_qwk=0.725,
    )

    riwayat = aes_app.user_attempts(user["id"])
    assert len(riwayat) == 1
    assert int(riwayat.iloc[0]["total_rounded"]) == 80
    assert int(riwayat.iloc[0]["answer_count"]) == 10

    record = aes_app.attempt_record(attempt_id)
    assert record is not None
    assert record["username"] == "pengguna.hasil"
    assert record["model_scenario"] == "S3 Hybrid"
    assert record["total_decimal"] == pytest.approx(84.0)

    detail = aes_app.attempt_responses(attempt_id)
    assert len(detail) == 10
    assert list(detail["question_no"]) == list(range(1, 11))
    assert detail["isi"].iloc[0] == pytest.approx(3.2)
    assert detail["mekanik"].iloc[-1] == pytest.approx(1.9)

    semua = aes_app.all_attempts()
    assert attempt_id in semua["id"].tolist()

    ekspor = aes_app.admin_export_data()
    assert len(ekspor) == 10
    assert ekspor["answer_text"].iloc[0].startswith("Jawaban peserta")

    assert aes_app.attempt_record(9999) is None
    assert aes_app.attempt_responses(9999).empty
