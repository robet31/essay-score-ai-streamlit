from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_inference():
    spec = importlib.util.spec_from_file_location("inferensi_aes_test", ROOT / "inferensi_aes.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_inference_contract():
    aes = load_inference()
    n_questions = 10
    models = ["bge", "indo"]
    answers = [f"Jawaban contoh untuk soal nomor {i}." for i in range(1, n_questions + 1)]
    keys = [f"kunci konsep untuk soal {i}" for i in range(1, n_questions + 1)]
    feature_names = list(aes.fitur_bentuk(answers[0]).keys())
    feature_names += list(aes.fitur_kunci(answers[0], keys[0]).keys())
    feature_names += [f"soal_{i}" for i in range(1, n_questions + 1)]
    feature_names += [f"cos_kunci_{name}" for name in models]

    embedding_dim = 2
    n_features = len(feature_names)
    package = {
        "models": models,
        "model_names": {"bge": "BAAI/bge-m3", "indo": "ChristopherA08/IndoELECTRA"},
        "max_len": 512,
        "y_cols": ["isi", "organisasi", "tata_bahasa", "mekanik", "skor"],
        "rubrik_maks": {"isi": 4, "organisasi": 2, "tata_bahasa": 2, "mekanik": 2, "skor": 10},
        "nama_fitur_numerik": feature_names,
        "scaler_mean": np.zeros(n_features, dtype=float),
        "scaler_scale": np.ones(n_features, dtype=float),
        "fw": 0.5,
        "coef": np.zeros((5, 2 * embedding_dim + n_features), dtype=float),
        "intercept": np.array([2.0, 1.0, 1.0, 1.0, 5.0], dtype=float),
        "cutpoints": np.linspace(0.5, 9.5, 10),
        "kunci_teks": keys,
        "soal_teks": [f"Pertanyaan {i}" for i in range(1, n_questions + 1)],
        "kunci_emb": {
            "bge": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n_questions, 1)),
            "indo": np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (n_questions, 1)),
        },
        "skenario": "S3 Hybrid",
    }

    def fake_encode(model_name, texts):
        if model_name == "bge":
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))
        return np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (len(texts), 1))

    result = aes.total_siswa(package, answers, fake_encode)
    assert len(result["per_soal"]) == 10
    assert 0 <= result["total_desimal"] <= 100
    assert 0 <= result["total_bulat"] <= 100
    for item in result["per_soal"]:
        assert set(["isi", "organisasi", "tata_bahasa", "mekanik", "skor", "skor_bulat"]).issubset(item)
        assert 0 <= item["skor"] <= 10



class _FakeColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {}
        self.secrets = {}

    def cache_resource(self, *args, **kwargs):
        def decorate(fn):
            return fn
        return decorate

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeColumn() for _ in range(count)]

    def container(self, *args, **kwargs):
        return _FakeColumn()

    def button(self, *args, **kwargs):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_app_import_smoke():
    fake = _FakeStreamlit()
    old_streamlit = sys.modules.get("streamlit")
    sys.modules["streamlit"] = fake
    try:
        with tempfile.TemporaryDirectory() as tmp:
            import os
            old_db = os.environ.get("AES_DB_PATH")
            os.environ["AES_DB_PATH"] = str(Path(tmp) / "smoke.sqlite")
            try:
                spec = importlib.util.spec_from_file_location("ruang_nilai_app_smoke", ROOT / "app.py")
                module = importlib.util.module_from_spec(spec)
                assert spec and spec.loader
                spec.loader.exec_module(module)
                assert module.MODEL_GITHUB_REPO == "robet31/Project-Hybrid-AES"
                assert module.MODEL_GITHUB_PATH.endswith("model_terbaik.pkl")
            finally:
                if old_db is None:
                    os.environ.pop("AES_DB_PATH", None)
                else:
                    os.environ["AES_DB_PATH"] = old_db
    finally:
        if old_streamlit is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = old_streamlit


def main():
    for filename in ("app.py", "inferensi_aes.py"):
        source = (ROOT / filename).read_text(encoding="utf-8")
        compile(source, filename, "exec")
    test_inference_contract()
    test_app_import_smoke()
    print("SMOKE TEST LULUS: sintaks, kontrak inferensi, dan import aplikasi lolos.")
    print("Catatan: pengujian ini tidak memuat PKL penelitian atau encoder Hugging Face asli.")


if __name__ == "__main__":
    main()
