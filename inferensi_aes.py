"""Inferensi Automated Essay Scoring (AES): memuat paket model (.pkl) dan memprediksi skor jawaban baru.

File ini dibuat otomatis oleh notebook dan dipakai bersama file .pkl, misalnya di Streamlit.

Contoh pemakaian:
    import inferensi_aes as aes

    paket = aes.muat_paket("model_terbaik.pkl")
    encode = aes.buat_encoder(paket)                       # memuat BGE-M3 dan/atau IndoELECTRA sesuai isi paket
    hasil = aes.prediksi(paket, ["jawaban siswa ..."], [3], encode)
    print(hasil[0])                                        # isi, organisasi, tata_bahasa, mekanik, skor, skor_bulat

`encode(nama_model, daftar_teks)` boleh diganti fungsi lain selama mengembalikan embedding (jumlah_teks x dimensi)
yang dibuat dengan cara yang sama seperti saat pelatihan (BGE-M3: CLS + normalisasi; IndoELECTRA: mean pooling).
"""
import gc
import os
import pickle
import re

import numpy as np


def _batasi_thread_torch(torch):
    """Batasi jumlah thread CPU agar tidak berebut dengan thread lain (mis. UI).

    torch memakai semua core secara default; di instance kecil ini membuat proses
    pemuatan model dan pemrosesan halaman saling memperlambat. Nilai bisa diatur
    lewat env AES_TORCH_THREADS.
    """
    try:
        jumlah = int(os.getenv("AES_TORCH_THREADS", "2"))
    except ValueError:
        jumlah = 2
    jumlah = max(1, jumlah)
    try:
        torch.set_num_threads(jumlah)
    except Exception:
        pass

SINGKATAN = re.compile(r"\b(yg|dg|dgn|tdk|krn|utk|gk|ga|gak|aja|bgt|sdh|udh)\b")


def fitur_bentuk(jawaban):
    """15 fitur bentuk tulisan dari satu jawaban."""
    kata = re.findall(r"\w+", jawaban.lower())                  # pecah jawaban menjadi daftar kata
    n_kata, n_char = len(kata), len(jawaban)
    n_kalimat = len(re.findall(r"[.!?](?:\s|$)", jawaban))     # kalimat = diakhiri . ! ?
    return {
        "log_kata": np.log1p(n_kata),                           # panjang jawaban (log agar tidak terlalu timpang)
        "log_karakter": np.log1p(n_char),
        "log_kalimat": np.log1p(n_kalimat),
        "kata_per_kalimat": n_kata / max(n_kalimat, 1),         # rata-rata panjang kalimat
        "variasi_kata": len(set(kata)) / max(n_kata, 1),        # kekayaan kosakata
        "rasio_kapital": sum(ch.isupper() for ch in jawaban) / max(n_char, 1),
        "rasio_tanda_baca": len(re.findall(r"[,.;:!?]", jawaban)) / max(n_char, 1),
        "rasio_angka": sum(ch.isdigit() for ch in jawaban) / max(n_char, 1),
        "awal_kapital": float(jawaban[:1].isupper()),           # 1 = diawali huruf kapital
        "akhir_tanda_baca": float(bool(re.search(r"[.!?]$", jawaban))),   # 1 = diakhiri tanda baca
        "kalimat_tanpa_kapital": len(re.findall(r"[.!?]\s+[a-z]", jawaban)),  # kalimat baru tanpa kapital
        "tanda_baca_tanpa_spasi": len(re.findall(r"[,.][A-Za-z]", jawaban)),  # contoh: "kata,kata"
        "rata_panjang_kata": np.mean([len(k) for k in kata]) if kata else 0.0,
        "jumlah_singkatan": len(SINGKATAN.findall(jawaban.lower())),
        "kapital_berderet": len(re.findall(r"[A-Z]{3,}", jawaban)),          # contoh: "SANGAT PENTING"
    }


def fitur_kunci(jawaban, kunci):
    """5 fitur kecocokan kata antara jawaban dan kunci jawaban."""
    a, k = set(re.findall(r"\w+", jawaban.lower())), set(re.findall(r"\w+", kunci.lower()))   # himpunan kata unik
    sama = len(a & k)                                                                         # jumlah kata yang sama
    n_a, n_k = len(re.findall(r"\w+", jawaban)), len(re.findall(r"\w+", kunci))               # jumlah kata total
    return {
        "kunci_recall": sama / max(len(k), 1),        # porsi kata kunci yang disebut siswa
        "kunci_presisi": sama / max(len(a), 1),       # porsi kata siswa yang ada di kunci
        "kunci_jaccard": sama / max(len(a | k), 1),   # kemiripan himpunan kata (0-1)
        "rasio_panjang_kunci": n_a / max(n_k, 1),     # panjang jawaban dibanding kunci
        "selisih_panjang_kunci": abs(n_a - n_k) / max(n_k, 1),
    }


def bersihkan(teks):
    """Merapikan spasi berlebih (sama dengan saat pelatihan)."""
    return re.sub(r"\s+", " ", str(teks)).strip()


def muat_paket(path):
    """Memuat paket model hasil ekspor notebook (.pkl)."""
    with open(path, "rb") as f:
        return pickle.load(f)


def _l2(x):
    """Normalisasi tiap vektor ke panjang 1."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def buat_encoder(paket, batch_size=16):
    """Membuat fungsi encode(nama_model, daftar_teks). Model embedding dimuat sekali, saat pertama dipakai."""
    muatan = {}

    def _encode_unik(nama_model, teks_unik):
        if nama_model == "bge":
            if "bge" not in muatan:
                import torch
                from sentence_transformers import SentenceTransformer
                _batasi_thread_torch(torch)
                try:
                    model = SentenceTransformer(
                        paket["model_names"]["bge"],
                        model_kwargs={"low_cpu_mem_usage": True},
                    )
                except TypeError:
                    model = SentenceTransformer(paket["model_names"]["bge"])
                model.max_seq_length = paket["max_len"]
                model.eval()
                if torch.cuda.is_available():
                    model.half()
                muatan["bge"] = model
                gc.collect()
            emb = muatan["bge"].encode(
                teks_unik,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return _l2(emb)
        if nama_model == "indo":
            import torch
            if "indo" not in muatan:
                from transformers import AutoModel, AutoTokenizer
                _batasi_thread_torch(torch)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                tokenizer = AutoTokenizer.from_pretrained(paket["model_names"]["indo"])
                # low_cpu_mem_usage menurunkan puncak pemakaian RAM saat memuat
                # bobot, penting pada instance kecil supaya tidak kehabisan memori.
                model = AutoModel.from_pretrained(
                    paket["model_names"]["indo"], low_cpu_mem_usage=True
                ).to(device).eval()
                muatan["indo"] = (tokenizer, model, device)
                gc.collect()
            tokenizer, model, device = muatan["indo"]
            vocab = model.get_input_embeddings().num_embeddings          # ukuran kosakata model
            # Urutkan berdasarkan panjang karakter agar padding per batch minimal (hasil identik).
            urutan = np.argsort([len(t) for t in teks_unik])
            teks_urut = [teks_unik[idx] for idx in urutan]
            hasil_urut = []
            with torch.inference_mode():
                for i in range(0, len(teks_urut), batch_size):
                    enc = tokenizer(
                        teks_urut[i:i + batch_size],
                        padding=True,
                        truncation=True,
                        max_length=paket["max_len"],
                        return_tensors="pt",
                    )
                    ids = enc["input_ids"]
                    enc["input_ids"] = torch.where(
                        ids >= vocab, torch.full_like(ids, tokenizer.unk_token_id), ids
                    )  # id di luar vocab -> [UNK]
                    enc = {k: v.to(device) for k, v in enc.items()}
                    h = model(**enc).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    hasil_urut.append(((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy())  # mean pooling
            mat_urut = _l2(np.vstack(hasil_urut))
            balik = np.empty_like(urutan)
            balik[urutan] = np.arange(len(urutan))
            return mat_urut[balik]
        raise ValueError(f"Model embedding tidak dikenal: {nama_model}")

    def encode(nama_model, teks):
        teks = [str(t) for t in teks]
        if not teks:
            return np.zeros((0, 1), dtype=np.float32)
        indeks_unik = {}
        teks_unik = []
        peta_balik = []
        for t in teks:
            idx = indeks_unik.get(t)
            if idx is None:
                idx = len(teks_unik)
                indeks_unik[t] = idx
                teks_unik.append(t)
            peta_balik.append(idx)
        mat_unik = _encode_unik(nama_model, teks_unik)
        return mat_unik[np.asarray(peta_balik, dtype=int)]

    encode.sudah_dimuat = lambda nama_model: nama_model in muatan
    return encode


def siapkan_fitur(paket, jawaban, no_soal, encode, emb_tersedia=None):
    """Mengubah jawaban mentah menjadi (embedding per model, fitur numerik) dengan urutan kolom yang sama seperti saat pelatihan."""
    jawaban = [bersihkan(j) for j in jawaban]
    no_soal = np.asarray(no_soal, dtype=int)
    if no_soal.min() < 1 or no_soal.max() > len(paket["kunci_teks"]):
        raise ValueError("Nomor soal di luar rentang soal yang dikenal model.")
    if emb_tersedia is not None:
        emb = {m: _l2(emb_tersedia[m]) for m in paket["models"]}
    else:
        emb = {m: _l2(encode(m, jawaban)) for m in paket["models"]}

    kolom = {}
    bentuk = [fitur_bentuk(j) for j in jawaban]                                    # 15 fitur bentuk jawaban
    for nama in bentuk[0]:
        kolom[nama] = np.array([b[nama] for b in bentuk], dtype=float)
    kunci = [fitur_kunci(j, paket["kunci_teks"][n - 1]) for j, n in zip(jawaban, no_soal)]   # 5 fitur kecocokan kata
    for nama in kunci[0]:
        kolom[nama] = np.array([k[nama] for k in kunci], dtype=float)
    for k in range(1, len(paket["kunci_teks"]) + 1):                              # identitas soal (one-hot)
        kolom[f"soal_{k}"] = (no_soal == k).astype(float)
    for m in paket["models"]:                                                     # kemiripan makna jawaban-kunci
        kolom[f"cos_kunci_{m}"] = (emb[m] * paket["kunci_emb"][m][no_soal - 1]).sum(axis=1)

    hilang = [n for n in paket["nama_fitur_numerik"] if n not in kolom]
    if hilang:
        raise KeyError(f"Fitur yang dibutuhkan model tidak bisa dibuat: {hilang}")
    numerik = np.column_stack([kolom[n] for n in paket["nama_fitur_numerik"]])
    return emb, numerik


def prediksi(paket, jawaban, no_soal, encode, emb_tersedia=None):
    """Memprediksi skor jawaban. Return daftar dict: isi, organisasi, tata_bahasa, mekanik, skor (desimal), skor_bulat."""
    jawaban_bersih = [bersihkan(j) for j in jawaban]
    emb, numerik = siapkan_fitur(paket, jawaban_bersih, no_soal, encode, emb_tersedia=emb_tersedia)
    z = (numerik - paket["scaler_mean"]) / paket["scaler_scale"]                  # standardisasi (statistik data latih)
    X = np.hstack([np.hstack([emb[m] for m in paket["models"]]), paket["fw"] * z])
    mentah = X @ paket["coef"].T + paket["intercept"]                             # Ridge: satu persamaan per target
    hasil = []
    for teks, baris in zip(jawaban_bersih, mentah):
        if not teks.strip():
            item = {nama: 0.0 for nama in paket["y_cols"]}
            item["skor_bulat"] = 0
            hasil.append(item)
            continue
        item = {nama: float(np.clip(nilai, 0, paket["rubrik_maks"].get(nama, 10))) for nama, nilai in zip(paket["y_cols"], baris)}
        item["skor_bulat"] = int(np.clip(np.digitize(item["skor"], paket["cutpoints"]), 0, 10))
        hasil.append(item)
    return hasil


def total_siswa(paket, jawaban_per_soal, encode):
    """Nilai total satu siswa (skala 0-100) dari jawaban untuk soal 1..N. `jawaban_per_soal` = daftar jawaban berurutan soal 1..N."""
    hasil = prediksi(paket, jawaban_per_soal, list(range(1, len(jawaban_per_soal) + 1)), encode)
    return {"total_desimal": float(sum(h["skor"] for h in hasil)), "total_bulat": int(sum(h["skor_bulat"] for h in hasil)), "per_soal": hasil}


def total_banyak_siswa(paket, daftar_jawaban_siswa, encode, ukuran_potongan=40, callback=None):
    """Nilai banyak siswa sekaligus secara terkelompok per model agar jauh lebih cepat dan hemat padding.

    `daftar_jawaban_siswa`: list berisi list jawaban (panjang N soal) untuk tiap siswa.
    `callback(pecahan, pesan)`: opsional, dipanggil berkala selama pemuatan model & ekstraksi fitur.
    Hasil tiap siswa identik dengan memanggil `total_siswa` satu per satu.
    """
    if not daftar_jawaban_siswa:
        return []
    n_siswa = len(daftar_jawaban_siswa)
    n_soal = len(daftar_jawaban_siswa[0])
    semua_jawaban = [bersihkan(j) for baris in daftar_jawaban_siswa for j in baris]
    semua_no_soal = [no for _ in range(n_siswa) for no in range(1, n_soal + 1)]
    total_teks = len(semua_jawaban)

    models = list(paket["models"])
    emb_gabungan = {}
    sudah_fn = getattr(encode, "sudah_dimuat", lambda _: False)

    for idx_m, nama_m in enumerate(models):
        label_m = "BGE-M3" if nama_m == "bge" else ("IndoELECTRA" if nama_m == "indo" else nama_m.upper())
        basis_awal = idx_m / max(len(models), 1)
        porsi_model = 0.92 / max(len(models), 1)
        if not sudah_fn(nama_m):
            if callback is not None:
                callback(
                    basis_awal + 0.02,
                    f"Memuat model {label_m} ke memori (pemuatan pertama bisa ±1–2 menit)...",
                )
            encode(nama_m, [semua_jawaban[0] if semua_jawaban else "tes"])
        potongan_emb = []
        for mulai in range(0, total_teks, ukuran_potongan):
            akhir = min(mulai + ukuran_potongan, total_teks)
            if callback is not None:
                pecahan = basis_awal + porsi_model * (akhir / max(total_teks, 1))
                siswa_selesai = min(n_siswa, (akhir + n_soal - 1) // n_soal)
                callback(
                    min(pecahan, 0.94),
                    f"Mengekstrak fitur {label_m}: {siswa_selesai}/{n_siswa} siswa ({akhir}/{total_teks} jawaban)...",
                )
            potongan_emb.append(encode(nama_m, semua_jawaban[mulai:akhir]))
        emb_gabungan[nama_m] = np.vstack(potongan_emb)

    if callback is not None:
        callback(0.96, f"Menghitung skor rubrik untuk {n_siswa} siswa...")

    semua_pred = prediksi(paket, semua_jawaban, semua_no_soal, encode, emb_tersedia=emb_gabungan)
    hasil_per_siswa = []
    for s in range(n_siswa):
        potong = semua_pred[s * n_soal:(s + 1) * n_soal]
        hasil_per_siswa.append(
            {
                "total_desimal": float(sum(h["skor"] for h in potong)),
                "total_bulat": int(sum(h["skor_bulat"] for h in potong)),
                "per_soal": potong,
            }
        )
    if callback is not None:
        callback(1.0, f"Selesai menilai {n_siswa} siswa.")
    return hasil_per_siswa
