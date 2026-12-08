from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def aes():
    spec = importlib.util.spec_from_file_location("inferensi_aes_unit", ROOT / "inferensi_aes.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_fitur_bentuk_lima_belas_kolom(aes):
    fitur = aes.fitur_bentuk("Poster adalah media publikasi. Tujuannya mengajak orang membaca!")
    assert len(fitur) == 15
    assert fitur["awal_kapital"] == 1.0
    assert fitur["akhir_tanda_baca"] == 1.0
    assert 0 <= fitur["variasi_kata"] <= 1
    assert 0 <= fitur["rasio_kapital"] <= 1
    assert fitur["rata_panjang_kata"] > 0
    assert all(np.isfinite(list(fitur.values())))


def test_fitur_bentuk_menangkap_kualitas_tulisan(aes):
    rapi = aes.fitur_bentuk("Poster ditempel di dinding kelas. Siswa membacanya dengan teliti.")
    berantakan = aes.fitur_bentuk("poster yg bagus tuh gk ush pke tanda baca,kata nya nyambung")
    assert rapi["awal_kapital"] == 1.0
    assert berantakan["awal_kapital"] == 0.0
    assert berantakan["jumlah_singkatan"] >= 2
    assert rapi["akhir_tanda_baca"] == 1.0
    assert berantakan["akhir_tanda_baca"] == 0.0
    assert aes.fitur_bentuk("")["rata_panjang_kata"] == 0.0


def test_fitur_kunci_mengukur_kemiripan(aes):
    kunci = "poster adalah media publikasi berisi gambar dan tulisan"
    sama = aes.fitur_kunci(kunci, kunci)
    assert sama["kunci_recall"] == pytest.approx(1.0)
    assert sama["kunci_presisi"] == pytest.approx(1.0)
    assert sama["kunci_jaccard"] == pytest.approx(1.0)
    assert sama["rasio_panjang_kunci"] == pytest.approx(1.0)
    assert sama["selisih_panjang_kunci"] == pytest.approx(0.0)

    beda = aes.fitur_kunci("cuaca hari ini cerah sekali", kunci)
    assert beda["kunci_recall"] == pytest.approx(0.0)
    assert beda["kunci_presisi"] == pytest.approx(0.0)
    assert beda["kunci_jaccard"] == pytest.approx(0.0)


def test_bersihkan_menyeragamkan_spasi(aes):
    assert aes.bersihkan("  poster   adalah\nmedia  ") == "poster adalah media"
    assert aes.bersihkan(123) == "123"


def _paket_uji(jumlah_soal: int = 10) -> dict:
    soal = [f"Pertanyaan {i}" for i in range(1, jumlah_soal + 1)]
    kunci = [f"kunci konsep soal {i}" for i in range(1, jumlah_soal + 1)]
    nama_fitur = list(aes_fitur_bentuk_keys())
    nama_fitur += list(aes_fitur_kunci_keys())
    nama_fitur += [f"soal_{i}" for i in range(1, jumlah_soal + 1)]
    nama_fitur += ["cos_kunci_bge", "cos_kunci_indo"]
    dimensi = 2
    return {
        "models": ["bge", "indo"],
        "model_names": {"bge": "BAAI/bge-m3", "indo": "ChristopherA08/IndoELECTRA"},
        "max_len": 512,
        "y_cols": ["isi", "organisasi", "tata_bahasa", "mekanik", "skor"],
        "rubrik_maks": {"isi": 4, "organisasi": 2, "tata_bahasa": 2, "mekanik": 2, "skor": 10},
        "nama_fitur_numerik": nama_fitur,
        "scaler_mean": np.zeros(len(nama_fitur), dtype=float),
        "scaler_scale": np.ones(len(nama_fitur), dtype=float),
        "fw": 0.5,
        "coef": np.zeros((5, 2 * dimensi + len(nama_fitur)), dtype=float),
        "intercept": np.array([2.0, 1.0, 1.0, 1.0, 5.0], dtype=float),
        "cutpoints": np.linspace(0.5, 9.5, 10),
        "kunci_teks": kunci,
        "soal_teks": soal,
        "kunci_emb": {
            "bge": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (jumlah_soal, 1)),
            "indo": np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (jumlah_soal, 1)),
        },
        "skenario": "S3 Hybrid",
    }


def aes_fitur_bentuk_keys():
    return (
        "log_kata",
        "log_karakter",
        "log_kalimat",
        "kata_per_kalimat",
        "variasi_kata",
        "rasio_kapital",
        "rasio_tanda_baca",
        "rasio_angka",
        "awal_kapital",
        "akhir_tanda_baca",
        "kalimat_tanpa_kapital",
        "tanda_baca_tanpa_spasi",
        "rata_panjang_kata",
        "jumlah_singkatan",
        "kapital_berderet",
    )


def aes_fitur_kunci_keys():
    return (
        "kunci_recall",
        "kunci_presisi",
        "kunci_jaccard",
        "rasio_panjang_kunci",
        "selisih_panjang_kunci",
    )


def _encoder_palsu(nama_model: str, teks: list[str]) -> np.ndarray:
    if nama_model == "bge":
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(teks), 1))
    return np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (len(teks), 1))


def test_prediksi_mengembalikan_skor_dalam_rentang(aes):
    paket = _paket_uji()
    jawaban = [f"Jawaban contoh untuk soal nomor {i}." for i in range(1, 11)]

    hasil = aes.prediksi(paket, jawaban, list(range(1, 11)), _encoder_palsu)
    assert len(hasil) == 10
    for item in hasil:
        assert set(item) == {"isi", "organisasi", "tata_bahasa", "mekanik", "skor", "skor_bulat"}
        assert 0 <= item["isi"] <= 4
        assert 0 <= item["organisasi"] <= 2
        assert 0 <= item["tata_bahasa"] <= 2
        assert 0 <= item["mekanik"] <= 2
        assert 0 <= item["skor"] <= 10
        assert 0 <= item["skor_bulat"] <= 10
        assert isinstance(item["skor_bulat"], int)


def test_prediksi_menolak_nomor_soal_di_luar_rentang(aes):
    paket = _paket_uji()
    with pytest.raises(ValueError):
        aes.prediksi(paket, ["jawaban"], [0], _encoder_palsu)
    with pytest.raises(ValueError):
        aes.prediksi(paket, ["jawaban"], [11], _encoder_palsu)


def test_total_siswa_menjumlahkan_sepuluh_soal(aes):
    paket = _paket_uji()
    jawaban = [f"Jawaban nomor {i}" for i in range(1, 11)]
    total = aes.total_siswa(paket, jawaban, _encoder_palsu)

    assert len(total["per_soal"]) == 10
    assert total["total_desimal"] == pytest.approx(
        sum(item["skor"] for item in total["per_soal"])
    )
    assert total["total_bulat"] == sum(item["skor_bulat"] for item in total["per_soal"])
    assert 0 <= total["total_bulat"] <= 100


def test_encoder_menolak_nama_model_tidak_dikenal(aes):
    encode = aes.buat_encoder(_paket_uji())
    with pytest.raises(ValueError):
        encode("model-lain", ["teks"])
