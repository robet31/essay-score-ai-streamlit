r"""Ekstrak fitur latih dari dataset penelitian (untuk latihan ulang model).

Dipakai sekali saja: membaca dataset Excel, mengubah tiap jawaban menjadi
embedding BGE-M3 + IndoELECTRA dan fitur numerik yang sama seperti
inferensi_aes.siapkan_fitur, lalu menyimpannya ke cache_fitur/fitur.npz.
Proses bisa dilanjutkan (resume) kalau terhenti karena setiap 100 teks unik
embedding disimpan ke cache.

Contoh:
    python tools/siapkan_fitur_latih.py --dataset "D:\path\Dataset Gabungan ....xlsx"
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("AES_TORCH_THREADS", "6")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inferensi_aes as aes  # noqa: E402

CACHE = ROOT / "cache_fitur"
LABEL_ISI, LABEL_ORG, LABEL_TB, LABEL_MEK, LABEL_SUB = (
    "isi",
    "organisasi",
    "tata_bahasa",
    "mekanik",
    "subtotal",
)


def muat_dataset(path: Path) -> pd.DataFrame:
    """Ubah Excel lebar (10 blok soal x 7 kolom) menjadi satu baris per jawaban."""
    mentah = pd.read_excel(path)
    data = mentah.iloc[1:].reset_index(drop=True)  # baris 0 = subjudul kolom
    baris = []
    for no in range(1, 11):
        dasar = 3 + 7 * (no - 1)
        jawaban = data.iloc[:, dasar + 1]
        nilai = data.iloc[:, dasar + 2 : dasar + 6].apply(pd.to_numeric, errors="coerce")
        subtotal = pd.to_numeric(data.iloc[:, dasar + 6], errors="coerce")
        for idx in range(len(data)):
            teks = str(jawaban.iloc[idx]).strip()
            if not teks or teks.lower() in {"nan", "none"}:
                continue
            item = {
                "id": str(data.iloc[idx, 1]).strip(),
                "sekolah": str(data.iloc[idx, 2]).strip(),
                "soal": no,
                "jawaban": teks,
                LABEL_ISI: nilai.iloc[idx, 0],
                LABEL_ORG: nilai.iloc[idx, 1],
                LABEL_TB: nilai.iloc[idx, 2],
                LABEL_MEK: nilai.iloc[idx, 3],
                LABEL_SUB: subtotal.iloc[idx],
            }
            if pd.isna(item[LABEL_SUB]):
                continue
            baris.append(item)
    return pd.DataFrame(baris)


def encode_unik(paket, unik: list[str], nama: str, enc) -> np.ndarray:
    """Encode daftar teks unik per model, simpan bertahap supaya bisa resume."""
    berkas = CACHE / f"emb_{nama}.npz"
    selesai: dict[str, np.ndarray] = {}
    if berkas.exists():
        lama = np.load(berkas, allow_pickle=True)
        for teks, vektor in zip(lama["teks"], lama["vektor"]):
            selesai[str(teks)] = vektor
        print(f"{nama}: lanjut dari {len(selesai)} teks tersimpan", flush=True)

    sisa = [t for t in unik if t not in selesai]
    print(f"{nama}: {len(sisa)} teks perlu di-encode", flush=True)
    mulai = time.time()
    for i in range(0, len(sisa), 100):
        potong = sisa[i : i + 100]
        vektor = enc(nama, potong)
        for teks, vec in zip(potong, vektor):
            selesai[teks] = vec
        np.savez_compressed(
            berkas,
            teks=np.array(list(selesai.keys())),
            vektor=np.stack(list(selesai.values())),
        )
        selesai_n = len(unik) - len(sisa) + i + len(potong)
        laju = (time.time() - mulai) / max(1, i + len(potong))
        print(
            f"{nama}: {selesai_n}/{len(unik)} ({laju:.2f} detik/teks, "
            f"sisa ~{laju * (len(sisa) - i - len(potong)) / 60:.0f} menit)",
            flush=True,
        )
    return np.stack([selesai[t] for t in unik])


def susun_numerik(paket, jawaban: list[str], no_soal: np.ndarray, emb: dict[str, np.ndarray]) -> np.ndarray:
    """Fitur numerik 32 kolom, sama seperti inferensi_aes.siapkan_fitur."""
    bersih = [aes.bersihkan(j) for j in jawaban]
    kolom: dict[str, np.ndarray] = {}
    bentuk = [aes.fitur_bentuk(j) for j in bersih]
    for nama in bentuk[0]:
        kolom[nama] = np.array([b[nama] for b in bentuk], dtype=float)
    kunci = [aes.fitur_kunci(j, paket["kunci_teks"][n - 1]) for j, n in zip(bersih, no_soal)]
    for nama in kunci[0]:
        kolom[nama] = np.array([k[nama] for k in kunci], dtype=float)
    for k in range(1, len(paket["kunci_teks"]) + 1):
        kolom[f"soal_{k}"] = (no_soal == k).astype(float)
    for m in paket["models"]:
        kolom[f"cos_kunci_{m}"] = (emb[m] * paket["kunci_emb"][m][no_soal - 1]).sum(axis=1)
    return np.column_stack([kolom[n] for n in paket["nama_fitur_numerik"]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path file Dataset Gabungan ....xlsx")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    CACHE.mkdir(exist_ok=True)
    paket = pickle.loads((ROOT / "model_terbaik.pkl").read_bytes())
    data = muat_dataset(Path(args.dataset))
    print(f"Jumlah jawaban berlabel: {len(data)} dari {data['id'].nunique()} siswa", flush=True)

    enc = aes.buat_encoder(paket, batch_size=args.batch_size)
    unik = sorted(set(data["jawaban"]))
    print(f"Teks unik: {len(unik)}", flush=True)

    emb_unik: dict[str, np.ndarray] = {}
    for model in paket["models"]:
        emb_unik[model] = encode_unik(paket, unik, model, enc)

    indeks = {teks: i for i, teks in enumerate(unik)}
    urut = np.array([indeks[t] for t in data["jawaban"]])
    emb = {model: emb_unik[model][urut] for model in paket["models"]}

    no_soal = data["soal"].to_numpy(dtype=int)
    numerik = susun_numerik(paket, data["jawaban"].tolist(), no_soal, emb)
    y = data[[LABEL_ISI, LABEL_ORG, LABEL_TB, LABEL_MEK, LABEL_SUB]].to_numpy(dtype=float)

    np.savez_compressed(
        CACHE / "fitur.npz",
        bge=emb["bge"],
        indo=emb["indo"],
        numerik=numerik,
        y=y,
        id=data["id"].to_numpy(),
        soal=no_soal,
        sekolah=data["sekolah"].to_numpy(),
    )
    print(f"Tersimpan: {CACHE / 'fitur.npz'} bentuk bge={emb['bge'].shape} y={y.shape}", flush=True)


if __name__ == "__main__":
    main()
