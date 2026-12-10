"""Uji alur lengkap: daftar, masuk, nilai 10 soal, simpan, dan unduh CSV.

Encoder diganti stub numpy supaya pengujian tidak mengunduh bobot BGE-M3 dan
IndoELECTRA. Perhitungan Ridge di inferensi_aes.py tetap berjalan asli, tetapi
skornya bukan keluaran model penelitian.
"""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")

JAWABAN = [
    "Poster adalah media publikasi yang berisi gambar dan tulisan. Poster dipasang di tempat umum.",
    "Slogan adalah kalimat pendek yang mudah diingat untuk menyampaikan ajakan.",
    "Langkah pertama adalah menentukan tema poster agar gambar dan kata saling sesuai.",
    "Kalimat persuasif berisi ajakan kepada pembaca, misalnya mari membuang sampah.",
    "Poster pendidikan memuat informasi belajar dan biasa dipasang di sekolah.",
    "Warna cerah membuat poster mudah dilihat dan memisahkan gambar dari tulisan.",
    "Huruf pada poster harus besar dan mudah dibaca oleh orang yang lewat.",
    "Poster niaga menawarkan barang atau jasa dengan gambar produk dan harga.",
    "Ejaan dan tanda baca harus benar supaya pesan poster mudah dipahami.",
    "Contoh poster yang baik adalah poster hemat air: gambar jelas dan kalimat singkat.",
]


def _vektor(teks: str, dimensi: int) -> np.ndarray:
    seed = int(hashlib.sha256(teks.encode("utf-8")).hexdigest()[:8], 16)
    nilai = np.random.default_rng(seed).random(dimensi).astype(np.float32)
    return nilai / max(float(np.linalg.norm(nilai)), 1e-12)


class _Arr:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __ge__(self, other):
        return self.data >= other

    def __mul__(self, other):
        return _Arr(self.data * (other.data if isinstance(other, _Arr) else other))

    def __truediv__(self, other):
        return _Arr(self.data / (other.data if isinstance(other, _Arr) else other))

    def unsqueeze(self, axis):
        return _Arr(np.expand_dims(self.data, axis))

    def float(self):
        return _Arr(self.data.astype(np.float32))

    def sum(self, axis):
        return _Arr(self.data.sum(axis=axis))

    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.data, dtype=np.float32)


class _SentenceTransformer:
    def __init__(self, nama, *args, **kwargs):
        self.max_seq_length = 512

    def eval(self):
        return self

    def half(self):
        return self

    def encode(self, teks, batch_size=16, normalize_embeddings=True, show_progress_bar=False):
        return np.vstack([_vektor(str(t), 1024) for t in teks])


class _Tokenizer:
    unk_token_id = 100

    def __call__(self, teks, **kwargs):
        return {
            "input_ids": _Arr(np.ones((len(teks), 8), dtype=np.int64)),
            "attention_mask": _Arr(np.ones((len(teks), 8), dtype=np.int64)),
        }


class _Keluaran:
    def __init__(self, teks):
        self.last_hidden_state = _Arr(
            np.vstack([_vektor(str(t), 768)[None, None, :] for t in teks])
        )


class _Model:
    def __init__(self):
        self._embedding = types.SimpleNamespace(num_embeddings=30_000)

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_input_embeddings(self):
        return self._embedding

    def __call__(self, input_ids=None, attention_mask=None, **kwargs):
        jumlah = np.asarray(input_ids.data).shape[0]
        return _Keluaran([f"indo-{i}" for i in range(jumlah)])


@pytest.fixture()
def encoder_stub(monkeypatch):
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda jumlah: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.inference_mode = contextlib.nullcontext
    torch.where = lambda kondisi, a, b: a
    torch.full_like = lambda a, nilai: a

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: _Tokenizer()
    )
    transformers.AutoModel = types.SimpleNamespace(from_pretrained=lambda *a, **k: _Model())

    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = _SentenceTransformer

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)


@pytest.fixture()
def app_siap(tmp_path, monkeypatch, encoder_stub):
    monkeypatch.setenv("AES_DB_PATH", str(tmp_path / "alur.db"))
    monkeypatch.setenv("AES_WARMUP_MODELS", "0")
    monkeypatch.setenv("AES_MODEL_PATH", str(ROOT / "model_terbaik.pkl"))
    return tmp_path / "alur.db"


def jalankan() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def klik(at: AppTest, teks: str, scope: str | None = None) -> AppTest:
    kandidat = [t for t in at.button if teks in t.label]
    assert kandidat, f"Tombol '{teks}' tidak ada: {[b.label for b in at.button]}"
    kandidat[-1].click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def isi_semua_soal(at: AppTest) -> AppTest:
    for nomor, jawaban in enumerate(JAWABAN, start=1):
        assert len(at.text_area) == 1
        at.text_area[0].set_value(jawaban)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        if nomor < 10:
            at = klik(at, "Selanjutnya")
    assert at.session_state["assessment_question"] == 10
    return at


def test_guru_menilai_10_soal_lalu_hasil_tersimpan(app_siap):
    at = jalankan()

    # Daftar akun lalu masuk sebagai guru.
    at = klik(at, "Daftar")
    for nilai, kolom in zip(
        ("Guru Penguji", "guru.alur", "guru@example.com", "rahasia123", "rahasia123"),
        at.text_input,
    ):
        kolom.set_value(nilai)
    at = klik(at, "Daftar")
    assert at.session_state["page"] == "login"

    at.text_input[0].set_value("guru.alur")
    at.text_input[1].set_value("rahasia123")
    at = klik(at, "Masuk")
    assert at.session_state["page"] == "dashboard"

    # Nilai 10 soal.
    at = klik(at, "Mulai mengerjakan")
    assert at.session_state["page"] == "assessment"
    at = isi_semua_soal(at)

    at = klik(at, "Periksa jawaban")
    assert at.session_state["page"] == "assessment_review"
    assert not [w for w in at.warning if "kosong" in w.value]

    at = klik(at, "Kirim dan nilai jawaban")
    assert at.session_state["page"] == "result"
    attempt_id = at.session_state["last_attempt_id"]

    # Hasil: tabel ringkas 10 soal, tanpa 10 kartu rubrik panjang, tombol CSV tersedia.
    teks = " ".join(str(item.value) for item in at.markdown)
    assert 'class="butir-card"' not in teks
    assert len(at.dataframe) == 1
    tabel = at.dataframe[0].value
    assert list(tabel["Soal"])[:2] == ["Soal 1", "Soal 2"]
    assert len(tabel) == 10
    assert "Perkiraan" in tabel.columns
    unduhan = at.get("download_button")
    assert unduhan, "Tombol unduh CSV tidak muncul"

    # Database: satu pengerjaan, 10 jawaban, skor tiap aspek terisi.
    with sqlite3.connect(app_siap) as conn:
        percobaan = conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        jawaban = conn.execute(
            "SELECT COUNT(*), MIN(score_decimal), MAX(score_decimal) FROM responses WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        rubrik = conn.execute(
            "SELECT COUNT(*) FROM responses WHERE attempt_id = ? AND isi >= 0 AND organisasi >= 0 "
            "AND tata_bahasa >= 0 AND mekanik >= 0",
            (attempt_id,),
        ).fetchone()[0]
    assert percobaan == 1
    assert jawaban[0] == 10
    assert 0 <= jawaban[1] <= jawaban[2] <= 10
    assert rubrik == 10

    # Riwayat memuat pengerjaan itu.
    at = klik(at, "Riwayat")
    assert at.session_state["page"] == "history"
    assert len(at.dataframe) == 1
