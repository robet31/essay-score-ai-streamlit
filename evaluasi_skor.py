"""Evaluasi kesesuaian skor model dengan skor guru dari berkas CSV.

Pemakaian:
    py -3 evaluasi_skor.py data.csv
    py -3 evaluasi_skor.py data.csv --guru nilai_guru --model nilai_model --kelompok soal
    py -3 evaluasi_skor.py data.csv --skala 10 --json ringkasan.json

Berkas CSV minimal memuat satu kolom skor guru dan satu kolom skor model per
esai. Nama kolom dikenali otomatis (mis. `skor_guru`, `nilai_guru`, `guru`,
`skor_model`, `prediksi`, `nilai_model`); gunakan --guru/--model bila namanya
berbeda. Skala nilai (0-10 atau 0-100) dideteksi otomatis, bisa dipaksa dengan
--skala.

Keluaran: bias, MAE, RMSE, korelasi, sebaran selisih, pola selisih per rentang
nilai/per kelompok, hasil kalibrasi linear, dan kesimpulan apakah data ini
menunjukkan bias sistematis (cukup dikalibrasi) atau galat acak (perlu data
latih/model yang lebih baik).

Hanya memakai pandas dan numpy, tanpa mengubah aplikasi maupun model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOLOM_GURU = ("skor_guru", "nilai_guru", "guru", "human", "human_score", "rater", "skor_asli", "nilai_asli")
KOLOM_MODEL = ("skor_model", "nilai_model", "model", "prediksi", "prediction", "skor_prediksi", "prediksi_model")
KOLOM_ID = ("id", "esai_id", "nomor", "no", "kode", "kode_esai", "siswa", "siswa_id")
KOLOM_KELOMPOK = ("soal", "soal_no", "question_no", "topik", "kelas", "kelompok", "kategori", "tingkat")

BOOTSTRAP = 5000
RNG = np.random.default_rng(2026)


def _normal(nama: str) -> str:
    return nama.strip().lower().replace(" ", "_").replace("-", "_")


def cari_kolom(frame: pd.DataFrame, kandidat: tuple[str, ...]) -> str | None:
    peta = {_normal(kolom): kolom for kolom in frame.columns}
    for nama in kandidat:
        if nama in peta:
            return peta[nama]
    for kunci, asli in peta.items():
        if any(nama in kunci for nama in kandidat):
            return asli
    return None


def teks_angka(seri: pd.Series) -> pd.Series:
    """Ubah kolom angka yang mungkin ditulis dengan koma desimal menjadi float."""
    if seri.dtype.kind in "if":
        return seri.astype(float)
    bersih = (
        seri.astype(str)
        .str.strip()
        .str.replace("%", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(bersih, errors="coerce")


def statistik(selisih: np.ndarray) -> dict[str, float]:
    return {
        "bias": float(np.mean(selisih)),
        "mae": float(np.mean(np.abs(selisih))),
        "rmse": float(np.sqrt(np.mean(selisih**2))),
        "sd": float(np.std(selisih, ddof=1)) if len(selisih) > 1 else 0.0,
        "median": float(np.median(selisih)),
    }


def bootstrap_ci(selisih: np.ndarray, statistik_fn, batas: float = 95.0) -> tuple[float, float]:
    if len(selisih) < 3:
        return (float("nan"), float("nan"))
    contoh = RNG.choice(selisih, size=(BOOTSTRAP, len(selisih)), replace=True)
    nilai = np.array([statistik_fn(baris) for baris in contoh])
    batas_bawah = (100.0 - batas) / 2.0
    return (
        float(np.percentile(nilai, batas_bawah)),
        float(np.percentile(nilai, 100.0 - batas_bawah)),
    )


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Kembalikan (slope, intercept) regresi linear y terhadap x."""
    a = np.column_stack([x, np.ones_like(x)])
    slope, intersep = np.linalg.lstsq(a, y, rcond=None)[0]
    return float(slope), float(intersep)


def muat(path: Path, kolom_guru: str | None, kolom_model: str | None) -> tuple[pd.DataFrame, str, str]:
    if not path.exists():
        sys.exit(f"Berkas tidak ditemukan: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        frame = None
        for pemisah in (",", ";", "\t"):
            try:
                calon = pd.read_csv(path, sep=pemisah)
            except Exception:
                continue
            if calon.shape[1] > 1:
                frame = calon
                break
        if frame is None:
            frame = pd.read_csv(path)
    if frame.empty:
        sys.exit("CSV kosong.")

    guru = kolom_guru or cari_kolom(frame, KOLOM_GURU)
    model = kolom_model or cari_kolom(frame, KOLOM_MODEL)
    if not guru or not model:
        sys.exit(
            "Kolom skor guru/model tidak ditemukan.\n"
            f"Kolom terbaca: {list(frame.columns)}\n"
            "Tentukan manual: --guru NAMA_KOLOM --model NAMA_KOLOM"
        )
    if guru == model:
        sys.exit("Kolom guru dan model tidak boleh sama.")

    frame = frame.copy()
    frame[guru] = teks_angka(frame[guru])
    frame[model] = teks_angka(frame[model])
    return frame, guru, model


def format_angka(nilai: float, digit: int = 2) -> str:
    return f"{nilai:.{digit}f}".replace(".", ",")


def cetak_judul(teks: str) -> None:
    print(f"\n{teks}")
    print("-" * len(teks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi skor model vs skor guru per esai.")
    parser.add_argument("csv", type=Path, help="Berkas CSV berisi skor guru dan skor model per esai")
    parser.add_argument("--guru", help="Nama kolom skor guru")
    parser.add_argument("--model", help="Nama kolom skor model")
    parser.add_argument(
        "--kelompok",
        help=f"Kolom untuk analisis per kelompok ({', '.join(KOLOM_KELOMPOK)}). Default: otomatis bila ada.",
    )
    parser.add_argument(
        "--skala",
        choices=("10", "100", "auto"),
        default="auto",
        help="Skala nilai: 10 (per butir), 100 (total), atau auto (default).",
    )
    parser.add_argument("--json", type=Path, help="Simpan ringkasan sebagai JSON ke path ini")
    parser.add_argument("--tampilkan-baris", type=int, default=10, help="Jumlah selisih terbesar yang dicetak")
    args = parser.parse_args()

    frame, kolom_guru, kolom_model = muat(args.csv, args.guru, args.model)
    total_awal = len(frame)
    frame = frame.dropna(subset=[kolom_guru, kolom_model])
    dibuang = total_awal - len(frame)
    if len(frame) < 3:
        sys.exit("Minimal butuh 3 baris dengan skor guru dan model yang valid.")

    nilai_guru = frame[kolom_guru].to_numpy(dtype=float)
    nilai_model = frame[kolom_model].to_numpy(dtype=float)

    if args.skala == "auto":
        skala = 10.0 if max(nilai_guru.max(), nilai_model.max()) <= 10.5 else 100.0
    else:
        skala = float(args.skala)

    kolom_id = cari_kolom(frame, KOLOM_ID)
    kolom_kelompok = args.kelompok or cari_kolom(frame, KOLOM_KELOMPOK)

    selisih = nilai_model - nilai_guru
    dasar = statistik(selisih)
    bias_ci = bootstrap_ci(selisih, np.mean)
    mae_ci = bootstrap_ci(selisih, lambda b: float(np.mean(np.abs(b))))

    print("=" * 66)
    print("EVALUASI SKOR MODEL TERHADAP SKOR GURU")
    print("=" * 66)
    print(f"Berkas          : {args.csv}")
    print(f"Kolom guru/model: {kolom_guru} / {kolom_model}")
    print(f"Baris dipakai   : {len(frame)}" + (f" (dibuang {dibuang} baris kosong)" if dibuang else ""))
    print(f"Skala nilai     : 0-{int(skala)}")

    cetak_judul("1. Ringkasan galat")
    print(f"Bias               : {format_angka(dasar['bias'])} poin  (CI 95% {format_angka(bias_ci[0])} s.d. {format_angka(bias_ci[1])})")
    print("                     positif = model lebih tinggi dari guru")
    print(f"MAE                : {format_angka(dasar['mae'])} poin  (CI 95% {format_angka(mae_ci[0])} s.d. {format_angka(mae_ci[1])})")
    print(f"RMSE               : {format_angka(dasar['rmse'])} poin")
    print(f"Simpangan baku     : {format_angka(dasar['sd'])} poin")
    print(f"Median selisih     : {format_angka(dasar['median'])} poin")

    if np.std(nilai_guru) > 0 and np.std(nilai_model) > 0:
        korelasi = float(np.corrcoef(nilai_guru, nilai_model)[0, 1])
        spearman = float(pd.Series(nilai_guru).corr(pd.Series(nilai_model), method="spearman"))
        print(f"Korelasi Pearson   : {format_angka(korelasi, 3)}")
        print(f"Korelasi Spearman  : {format_angka(spearman, 3)}")

    cetak_judul("2. Sebaran selisih (model - guru)")
    kuantil = np.percentile(selisih, [5, 25, 50, 75, 95])
    for label, nilai in zip(("5%", "25%", "median", "75%", "95%"), kuantil):
        print(f"{label:>7} : {format_angka(float(nilai))}")
    for batas in (0.5, 1.0, 2.0):
        proporsi = 100.0 * float(np.mean(np.abs(selisih) <= batas))
        print(f"|selisih| <= {format_angka(batas, 1):>4} : {format_angka(proporsi, 1)}% esai")

    cetak_judul("3. Pola sistematis (regresi ke rata-rata)")
    slope_selisih, _ = ols(nilai_guru, selisih)
    print(f"Kemiringan selisih terhadap skor guru: {format_angka(slope_selisih, 4)}")
    if slope_selisih < -0.05:
        print("Model cenderung MENINGGIKAN esai bernilai rendah dan MENURUNKAN esai bernilai tinggi.")
    elif slope_selisih > 0.05:
        print("Model melebih-lebihkan esai bernilai tinggi dan terlalu keras pada esai bernilai rendah.")
    else:
        print("Selisih cukup merata di seluruh rentang nilai (tidak ada pola regresi ke rata-rata).")

    if kolom_kelompok and kolom_kelompok in frame.columns:
        cetak_judul(f"4. Selisih per kelompok ({kolom_kelompok})")
        grup = frame.assign(_selisih=selisih).groupby(kolom_kelompok, dropna=False)
        ringkas = grup["_selisih"].agg(jumlah="count", bias="mean", mae=lambda s: float(np.mean(np.abs(s))))
        ringkas = ringkas.sort_values("bias")
        print(f"{'kelompok':<16}{'n':>5}{'bias':>10}{'MAE':>10}")
        for nama, baris in ringkas.iterrows():
            print(f"{str(nama):<16}{int(baris['jumlah']):>5}{format_angka(float(baris['bias'])):>10}{format_angka(float(baris['mae'])):>10}")

    cetak_judul("5. Kalibrasi linear (guru = a x model + b)")
    a, b = ols(nilai_model, nilai_guru)
    terkalibrasi = a * nilai_model + b
    galat_kalibrasi = terkalibrasi - nilai_guru
    print(f"a = {format_angka(a, 4)}   b = {format_angka(b, 3)}")
    print(f"MAE setelah kalibrasi : {format_angka(float(np.mean(np.abs(galat_kalibrasi))))} poin (sebelum: {format_angka(dasar['mae'])})")
    print(f"RMSE setelah kalibrasi: {format_angka(float(np.sqrt(np.mean(galat_kalibrasi**2))))} poin (sebelum: {format_angka(dasar['rmse'])})")
    mae_baru = float(np.mean(np.abs(galat_kalibrasi)))
    perbaikan = 100.0 * (dasar["mae"] - mae_baru) / dasar["mae"] if dasar["mae"] else 0.0
    print(f"Perbaikan MAE         : {format_angka(perbaikan, 1)}%")
    print("Catatan: a dan b dihitung dari data ini sendiri, jadi angka di atas adalah batas atas.")
    print("Untuk penggunaan nyata, hitung a dan b dari prediksi out-of-fold data latih.")

    if args.tampilkan_baris > 0:
        cetak_judul(f"6. {args.tampilkan_baris} selisih terbesar")
        urut = np.argsort(-np.abs(selisih))[: args.tampilkan_baris]
        label_id = frame[kolom_id].astype(str).to_numpy() if kolom_id else np.arange(len(frame)).astype(str)
        print(f"{'id':<12}{'guru':>8}{'model':>8}{'selisih':>10}")
        for idx in urut:
            print(f"{label_id[idx]:<12}{format_angka(nilai_guru[idx]):>8}{format_angka(nilai_model[idx]):>8}{format_angka(float(selisih[idx])):>10}")

    cetak_judul("7. Kesimpulan")
    bias_besar = abs(dasar["bias"]) >= 0.2 * dasar["mae"] if dasar["mae"] else False
    signifikan = not (bias_ci[0] <= 0.0 <= bias_ci[1])
    toleransi = 0.1 * skala
    if signifikan and bias_besar:
        print("Ada bias SISTEMATIS: model konsisten terlalu tinggi/rendah dari guru.")
        print("=> Kalibrasi (linear/isotonic) pada prediksi out-of-fold adalah langkah pertama yang paling murah.")
    elif dasar["mae"] > toleransi:
        print("Bias kecil, tetapi galat acak per esai masih besar dibanding skala nilai.")
        print("=> Kalibrasi tidak banyak menolong; perlu data berlabel guru yang lebih banyak/representatif")
        print("   atau fitur/model yang lebih baik.")
    else:
        print("Bias dan galat acak keduanya masih dalam batas wajar untuk data ini.")
        print("=> Tidak perlu melatih ulang; cukup pantau dengan data baru secara berkala.")
    if signifikan and not bias_besar:
        print("Bias terdeteksi tetapi kecil; kalibrasi sederhana masih bisa menurunkan MAE sedikit.")

    ringkasan = {
        "berkas": str(args.csv),
        "baris": int(len(frame)),
        "skala": skala,
        "kolom_guru": kolom_guru,
        "kolom_model": kolom_model,
        "bias": dasar["bias"],
        "bias_ci95": list(bias_ci),
        "mae": dasar["mae"],
        "mae_ci95": list(mae_ci),
        "rmse": dasar["rmse"],
        "sd": dasar["sd"],
        "median": dasar["median"],
        "kuantil_selisih": {k: float(v) for k, v in zip(("p05", "p25", "p50", "p75", "p95"), kuantil)},
        "slope_selisih_vs_guru": slope_selisih,
        "kalibrasi": {"a": a, "b": b, "mae_setelah": mae_baru,
                      "rmse_setelah": float(np.sqrt(np.mean(galat_kalibrasi**2)))},
        "bias_sistematis": bool(signifikan and bias_besar),
    }
    if args.json:
        args.json.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nRingkasan JSON disimpan di {args.json}")


if __name__ == "__main__":
    main()
