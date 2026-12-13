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

    # Jawaban kosong harus menghasilkan skor 0 penuh
    mixed_answers = [""] + answers[1:]
    mixed_res = aes.total_siswa(package, mixed_answers, fake_encode)
    assert mixed_res["per_soal"][0]["skor"] == 0.0
    assert mixed_res["per_soal"][0]["skor_bulat"] == 0
    assert mixed_res["per_soal"][0]["isi"] == 0.0

    # total_banyak_siswa harus identik dengan total_siswa satu per satu
    progress_events = []
    batch_res = aes.total_banyak_siswa(
        package,
        [answers, mixed_answers],
        fake_encode,
        ukuran_potongan=7,
        callback=lambda frac, msg: progress_events.append((frac, msg)),
    )
    assert len(batch_res) == 2
    assert np.isclose(batch_res[0]["total_desimal"], result["total_desimal"])
    assert np.isclose(batch_res[1]["total_desimal"], mixed_res["total_desimal"])
    assert len(progress_events) >= 3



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

                # Simulasikan kegagalan pyarrow seperti di Python 3.14 Streamlit Cloud
                import pandas as pd
                rendered_markdown = []
                fake.markdown = lambda body, **kw: rendered_markdown.append(str(body))
                def _raise_pyarrow(*args, **kwargs):
                    raise ImportError("pyarrow.lib failed to initialize")
                fake.dataframe = _raise_pyarrow
                fake.table = _raise_pyarrow
                fake.bar_chart = _raise_pyarrow
                fake.line_chart = _raise_pyarrow

                df_test = pd.DataFrame({"Nama": ["S010", "S007"], "Skor": [76.2, 84.67]})
                module.tampilkan_tabel(df_test, hide_index=True, use_container_width=True)
                module.tampilkan_tabel(df_test.style.format({"Skor": "{:.2f}"}), hide_index=True)
                module.aman_bar_chart(df_test.set_index("Nama"))
                module.aman_line_chart(df_test.set_index("Nama")["Skor"])
                assert any("<table" in m for m in rendered_markdown)

                # Uji pembacaan sample_12_siswa.xlsx & pencocokan skor asli guru
                sample_xlsx = ROOT / "sample_12_siswa.xlsx"
                if sample_xlsx.exists():
                    parsed_df, err_msg = module.baca_berkas_jawaban(sample_xlsx, 10)
                    assert err_msg is None and parsed_df is not None
                    assert len(parsed_df) == 12
                    matched = 0
                    for _, r in parsed_df.iterrows():
                        for q in range(1, 11):
                            info = module.cari_skor_asli_soal(q, r[f"jawaban_{q}"])
                            if info and info.get("skor") is not None:
                                matched += 1
                    assert matched == 120, f"Expected 120 matched ground-truth answers, got {matched}"

                    # Uji tabel_skor_butir dengan skor asli vs jawaban baru
                    rows_with_gt = [
                        {
                            "question_no": q,
                            "answer_text": parsed_df.iloc[0][f"jawaban_{q}"],
                            "skor": 8.5,
                            "skor_bulat": 9,
                            "isi": 3.4,
                            "organisasi": 1.7,
                            "tata_bahasa": 1.7,
                            "mekanik": 1.7,
                        }
                        for q in range(1, 11)
                    ]
                    tbl_gt = module.tabel_skor_butir(rows_with_gt)
                    assert "Skor Asli (Guru)" in tbl_gt.columns
                    assert "Selisih" in tbl_gt.columns

                rows_custom = [
                    {
                        "question_no": q,
                        "answer_text": f"Jawaban karangan baru untuk pengujian nomor {q}.",
                        "skor": 7.0,
                        "skor_bulat": 7,
                        "isi": 2.8,
                        "organisasi": 1.4,
                        "tata_bahasa": 1.4,
                        "mekanik": 1.4,
                    }
                    for q in range(1, 11)
                ]
                tbl_custom = module.tabel_skor_butir(rows_custom)
                assert "Skor Model" in tbl_custom.columns
                assert "Skor Asli (Guru)" not in tbl_custom.columns
                module.render_rincian_soal_lengkap(
                    {"soal_teks": [f"Soal {i}" for i in range(1, 11)], "kunci_teks": [f"Kunci {i}" for i in range(1, 11)]},
                    rows_custom,
                )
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


def test_batch_ui_components():
    spec = importlib.util.spec_from_file_location("batch_ui_test", ROOT / "batch_ui.py")
    ui = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(ui)

    assert ui.tingkat_kedekatan(2.0, 100.0)[0] == "good"
    assert ui.tingkat_kedekatan(8.0, 100.0)[0] == "mid"
    assert ui.tingkat_kedekatan(20.0, 100.0)[0] == "bad"
    assert ui.tingkat_kedekatan(None, 100.0)[0] == "na"
    # Skala butir 0-10 terkalibrasi terhadap RMSE/MAE model
    assert ui.tingkat_kedekatan(0.6, 10.0)[0] == "good"
    assert ui.tingkat_kedekatan(1.3, 10.0)[0] == "mid"
    assert ui.tingkat_kedekatan(2.0, 10.0)[0] == "bad"
    assert ui.fmt(88.66, 1) == "88,7"
    assert ui.fmt_selisih(-3.41, 1) == "−3,4"

    # Jawaban multi-baris (dengan baris kosong & indentasi) tidak boleh menyisakan \n mentah
    jawaban_multibaris = "Poster adalah media publikasi <script>x</script>\n\n    * dipasang di tempat umum\n    - menarik perhatian"
    html_sorot, cocok, total = ui.sorot_kata_kunci(
        jawaban_multibaris, "Poster adalah media publikasi bergambar menarik di tempat umum"
    )
    assert "<mark>" in html_sorot and "<script>" not in html_sorot and "<br>" in html_sorot
    assert "\n" not in html_sorot and cocok >= 3 and total >= 4
    kosong, c0, _ = ui.sorot_kata_kunci("   ", "kunci apa saja")
    assert kosong == "" and c0 == 0

    baris = [
        {"nama": "S001", "sekolah": "SMA A", "model": 88.0, "asli": 90.0},
        {"nama": "S002", "sekolah": "SMA B", "model": 60.0, "asli": 80.0},
        {"nama": "S003", "sekolah": "SMA C", "model": 70.0, "asli": None},
    ]
    tabel = ui.tabel_kelas_html(baris)
    assert "Sangat dekat" in tabel and "Perlu dicek guru" in tabel and "Tanpa skor guru" in tabel
    kartu = ui.kartu_soal_html(
        1, "Apa itu poster?\nJelaskan!", jawaban_multibaris, "Poster adalah media publikasi\nbergambar", 7.5, 8,
        {"isi": 3.0, "organisasi": 1.5, "tata_bahasa": 1.5, "mekanik": 1.5},
        {"skor": 8.0, "isi": 3.0, "organisasi": 2.0, "tata_bahasa": 2.0, "mekanik": 1.0},
    )
    header = ui.header_siswa_html(
        "S001", "SMA A", 88.0, 90.0, [{"no": i, "model": 8.5, "asli": 9.0} for i in range(1, 11)]
    )
    header_tanpa_guru = ui.header_siswa_html(
        "Siswa Uji", "Mode Manual", 81.4, None, [{"no": i, "model": 8.1, "asli": None} for i in range(1, 11)], margin_estimasi=2.7
    )
    peta = ui.tabel_per_soal_html([{"nama": "S001", "soal": [8.0] * 10}])
    prev = ui.preview_tabel_html([{"nama": "S001", "sekolah": "A", "terisi": 7}], 10)
    ringkas = ui.ringkasan_kalimat(12, 3.4, 8, 3, 1)
    # Markdown Streamlit menganggap baris berindentasi sebagai kode, jadi HTML tidak boleh berbaris baru.
    for potongan in (ui.BATCH_CSS, tabel, kartu, header, header_tanpa_guru, peta, prev, ringkas, ui.stepper_html(2, 1)):
        assert "\n" not in potongan


def main():
    for filename in ("app.py", "batch_ui.py", "inferensi_aes.py"):
        source = (ROOT / filename).read_text(encoding="utf-8")
        compile(source, filename, "exec")
    test_inference_contract()
    test_app_import_smoke()
    test_batch_ui_components()
    print("SMOKE TEST LULUS: sintaks, kontrak inferensi, komponen UI, dan import aplikasi lolos.")
    print("Catatan: pengujian ini tidak memuat PKL penelitian atau encoder Hugging Face asli.")


if __name__ == "__main__":
    main()
