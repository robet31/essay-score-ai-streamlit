from __future__ import annotations

import pickle
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model_terbaik.pkl"

# Nilai acuan dari hasil-running/Gabungan_S1_S2_S3/2026-12-07_1018/
# hasil_pemilihan_model.csv (run yang menghasilkan model_terbaik.pkl).
REFERENSI_NOTEBOOK = {
    "S1 BGE-M3": {
        "QWK": 0.7201527899006068,
        "AC2_q": 0.9783632450640064,
        "AC2_l": 0.8952504048942498,
        "MAE": 0.6202256794807549,
        "RMSE": 0.8689343873288954,
    },
    "S2 IndoELECTRA": {
        "QWK": 0.7061958790609169,
        "AC2_q": 0.977313367374467,
        "AC2_l": 0.8938984149943666,
        "MAE": 0.6303855094234634,
        "RMSE": 0.885109689488302,
    },
    "S3 Hybrid": {
        "QWK": 0.7250111359933611,
        "AC2_q": 0.9789080976024307,
        "AC2_l": 0.8968573568480199,
        "MAE": 0.6201001808560409,
        "RMSE": 0.8680273814830626,
    },
}

perlu_paket = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="model_terbaik.pkl tidak tersedia di project"
)


@pytest.fixture(scope="module")
def paket():
    with MODEL_PATH.open("rb") as berkas:
        return pickle.load(berkas)


@perlu_paket
def test_paket_model_sesuai_notebook(paket):
    assert paket["skenario"] == "S3 Hybrid"
    assert paket["versi"] == 1
    assert paket["dipilih_sebagai"] == "terbaik"
    assert paket["models"] == ["bge", "indo"]
    assert paket["model_names"] == {
        "bge": "BAAI/bge-m3",
        "indo": "ChristopherA08/IndoELECTRA",
    }
    assert paket["max_len"] == 512
    assert paket["y_cols"] == ["isi", "organisasi", "tata_bahasa", "mekanik", "skor"]
    assert paket["rubrik_maks"] == {
        "isi": 4,
        "organisasi": 2,
        "tata_bahasa": 2,
        "mekanik": 2,
    }
    assert len(paket["nama_fitur_numerik"]) == 32
    assert paket["coef"].shape == (5, 1024 + 768 + 32)


@perlu_paket
def test_paket_memuat_sepuluh_soal_dan_kunci(paket):
    soal = paket["soal_teks"]
    kunci = paket["kunci_teks"]
    assert len(soal) == 10
    assert len(kunci) == 10
    assert all(isinstance(item, str) and len(item.strip()) > 20 for item in soal)
    assert all(isinstance(item, str) and len(item.strip()) > 20 for item in kunci)
    assert len(set(soal)) == 10
    assert soal[0].startswith("Soal 1.")
    assert soal[9].startswith("Soal 10.")
    assert paket["kunci_emb"]["bge"].shape[0] == 10
    assert paket["kunci_emb"]["indo"].shape[0] == 10


@perlu_paket
def test_metrik_paket_sama_dengan_notebook(paket):
    evaluasi = paket["evaluasi_cv"]
    acuan = REFERENSI_NOTEBOOK["S3 Hybrid"]
    for kunci, nilai in acuan.items():
        assert evaluasi[kunci] == pytest.approx(nilai, abs=1e-12)
    assert evaluasi["QWK_setelan_tetap"] == pytest.approx(0.7108762943768339, abs=1e-12)


def test_angka_di_aplikasi_sama_dengan_notebook(aes_app):
    for nama, acuan in REFERENSI_NOTEBOOK.items():
        metrik = aes_app.STATIC_MODEL_RESULTS[nama]
        for kunci, nilai in acuan.items():
            assert metrik[kunci] == pytest.approx(nilai, abs=1e-12), f"{nama} {kunci}"


def test_angka_dataset_konsisten(aes_app):
    info = aes_app.DATASET_INFO
    assert info["jawaban"] == info["peserta"] * info["soal"]
    assert sum(info["sekolah"].values()) == info["peserta"]
    assert info["rata_rata"] == pytest.approx(90.87)
    assert info["skor_9_10"] == pytest.approx(81.2)
