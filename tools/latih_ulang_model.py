"""Latih ulang model ridge dengan pembobotan kelas, evaluasi jujur per siswa.

Masukan: cache_fitur/fitur.npz hasil `tools/siapkan_fitur_latih.py`.
Keluaran: tabel perbandingan (baseline vs bobot kelas vs ordinal) dengan
GroupKFold per siswa, plus opsi menyimpan paket model baru.

Contoh:
    python tools/latih_ulang_model.py            # evaluasi saja
    python tools/latih_ulang_model.py --simpan   # simpan kalau lebih baik
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache_fitur"
TARGET = ["isi", "organisasi", "tata_bahasa", "mekanik", "subtotal"]
MAKS = np.array([4.0, 2.0, 2.0, 2.0, 10.0])


def muat():
    berkas = np.load(CACHE / "fitur.npz", allow_pickle=True)
    paket = pickle.loads((ROOT / "model_terbaik.pkl").read_bytes())
    return berkas, paket


def susun_x(berkas, paket, idx: np.ndarray, skala_numerik):
    """X = [embedding bge, embedding indo, fw * numerik terstandardisasi]."""
    num = berkas["numerik"][idx]
    z = (num - skala_numerik[0]) / skala_numerik[1]
    return np.hstack([berkas["bge"][idx], berkas["indo"][idx], paket["fw"] * z])


def bobot_kelas(y_sub: np.ndarray) -> np.ndarray:
    """Bobot berbanding terbalik dengan frekuensi nilai (skor jarang = bobot besar)."""
    bulat = np.clip(np.rint(y_sub), 0, 10).astype(int)
    freq = np.bincount(bulat, minlength=11).astype(float)
    per_contoh = 1.0 / np.sqrt(np.maximum(freq[bulat], 1.0))
    return per_contoh / per_contoh.mean()


def latih_ridge(x_tr, y_tr, w, alpha):
    model = Ridge(alpha=alpha)
    model.fit(x_tr, y_tr, sample_weight=w)
    return model


def prediksi_paket(model, x, paket) -> tuple[np.ndarray, np.ndarray]:
    mentah = np.clip(model.predict(x), 0, MAKS)
    bulat = np.array([np.digitize(baris[4], paket["cutpoints"]) for baris in mentah])
    return mentah, np.clip(bulat, 0, 10)


def evaluasi(y_true, mentah, bulat, grup) -> dict:
    skor_benar = y_true[:, 4]
    total_benar = np.array([skor_benar[grup == g].sum() for g in np.unique(grup)])
    total_tebak = np.array([mentah[grup == g, 4].sum() for g in np.unique(grup)])
    return {
        "qwk_butir": float(cohen_kappa_score(skor_benar, bulat, weights="quadratic")),
        "mae_butir": float(mean_absolute_error(skor_benar, mentah[:, 4])),
        "mae_total_siswa": float(mean_absolute_error(total_benar, total_tebak)),
        "bias_total_siswa": float(np.mean(total_tebak - total_benar)),
        "rata_total_benar": float(total_benar.mean()),
        "rata_total_tebak": float(total_tebak.mean()),
    }


def jalankan_ordinal(x_tr, y_tr, x_te, ambang=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)):
    """Model ordinal: P(skor >= k) untuk tiap ambang, jumlahkan jadi skor harapan."""
    proba = np.zeros(len(x_te))
    for k in ambang:
        biner = (y_tr >= k).astype(int)
        if biner.min() == biner.max():
            proba += float(biner[0])
            continue
        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        clf.fit(x_tr, biner)
        proba += clf.predict_proba(x_te)[:, 1]
    return proba


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simpan", action="store_true", help="Simpan model_kalibrasi.pkl bila lebih baik")
    args = parser.parse_args()

    berkas, paket = muat()
    y = berkas["y"]
    grup = berkas["id"]
    idx_semua = np.arange(len(y))
    skala = (berkas["numerik"].mean(axis=0), berkas["numerik"].std(axis=0) + 1e-9)

    kfold = GroupKFold(n_splits=5)
    variasi = {
        "baseline (alpha=%.2f)" % paket["alpha"]: dict(bobot=False, alpha=paket["alpha"]),
        "bobot kelas (alpha=%.2f)" % paket["alpha"]: dict(bobot=True, alpha=paket["alpha"]),
        "bobot kelas (alpha=8)": dict(bobot=True, alpha=8.0),
        "bobot kelas (alpha=16)": dict(bobot=True, alpha=16.0),
    }

    hasil: dict[str, dict] = {}
    for nama, opsi in variasi.items():
        mentah_semua = np.zeros_like(y)
        bulat_semua = np.zeros(len(y))
        for tr, te in kfold.split(idx_semua, groups=grup):
            x_tr = susun_x(berkas, paket, tr, skala)
            x_te = susun_x(berkas, paket, te, skala)
            w = bobot_kelas(y[tr, 4]) if opsi["bobot"] else None
            model = latih_ridge(x_tr, y[tr], w, opsi["alpha"])
            mentah, bulat = prediksi_paket(model, x_te, paket)
            mentah_semua[te] = mentah
            bulat_semua[te] = bulat
        hasil[nama] = evaluasi(y, mentah_semua, bulat_semua, grup)

    # Ordinal: dikerjakan terpisah karena butuh 10 classifier per fold.
    mentah_ord = np.zeros_like(y)
    for tr, te in kfold.split(idx_semua, groups=grup):
        x_tr = susun_x(berkas, paket, tr, skala)
        x_te = susun_x(berkas, paket, te, skala)
        skor = jalankan_ordinal(x_tr, y[tr, 4], x_te)
        mentah_ord[te] = mentah_ord[te].copy()
        mentah_ord[te, 4] = skor
    bulat_ord = np.clip(np.array([np.digitize(v, paket["cutpoints"]) for v in mentah_ord[:, 4]]), 0, 10)
    hasil["ordinal (logistik kumulatif)"] = evaluasi(y, mentah_ord, bulat_ord, grup)

    print(f"{'variasi':34s} {'QWK':>6s} {'MAE/butir':>10s} {'MAE total':>10s} {'bias':>7s}")
    for nama, m in hasil.items():
        print(
            f"{nama:34s} {m['qwk_butir']:6.3f} {m['mae_butir']:10.3f} "
            f"{m['mae_total_siswa']:10.2f} {m['bias_total_siswa']:+7.2f}"
        )
    contoh = next(iter(hasil.values()))
    print(
        f"\nAcuan: total guru rata-rata {contoh['rata_total_benar']:.1f}, "
        f"tebakan baseline {contoh['rata_total_tebak']:.1f}"
    )

    laporan = ROOT / "tools" / "laporan_latih_ulang.json"
    laporan.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Laporan: {laporan}")

    terbaik = max(hasil, key=lambda n: (hasil[n]["qwk_butir"], -hasil[n]["mae_total_siswa"]))
    print(f"Paling baik menurut QWK: {terbaik}")
    if args.simpan:
        opsi = variasi.get(terbaik)
        if opsi is None:
            print("Ordinal belum didukung sebagai paket aplikasi; tidak disimpan.")
            return
        x_all = susun_x(berkas, paket, idx_semua, skala)
        w = bobot_kelas(y[:, 4]) if opsi["bobot"] else None
        model = latih_ridge(x_all, y, w, opsi["alpha"])
        baru = dict(paket)
        baru.update(
            versi=2,
            skenario="S3 Hybrid + bobot kelas",
            scaler_mean=skala[0],
            scaler_scale=skala[1],
            alpha=float(opsi["alpha"]),
            coef=model.coef_,
            intercept=model.intercept_,
            evaluasi_cv=hasil[terbaik],
            catatan=(
                "Dilatih ulang dengan sample weight 1/sqrt(frekuensi skor). "
                "Evaluasi GroupKFold per siswa, bukan CV acak."
            ),
        )
        keluar = ROOT / "model_kalibrasi.pkl"
        keluar.write_bytes(pickle.dumps(baru))
        print(f"Tersimpan: {keluar} ({keluar.stat().st_size:,} byte)")


if __name__ == "__main__":
    main()
