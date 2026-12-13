"""Komponen tampilan (HTML + CSS) untuk halaman penilaian esai (manual & batch).

Semua fungsi mengembalikan string HTML satu baris tanpa newline mentah agar
parser Markdown Streamlit tidak pernah memotong blok HTML atau salah membaca
baris berindentasi sebagai blok kode.
"""
from __future__ import annotations

import html
import re
from typing import Any

BATCH_CSS = """<style>
.bt-title{margin:2px 0 4px 0;font-size:1.85rem;font-weight:800;letter-spacing:-.03em;color:#14243a;line-height:1.18}
.bt-sub{color:#5b6b7f;font-size:.94rem;margin:0 0 14px 0;line-height:1.55}
.bt-steps{display:flex;gap:0;margin:8px 0 18px 0;border:1px solid #dce4ef;border-radius:12px;background:#fff;overflow:hidden}
.bt-step{flex:1;display:flex;align-items:center;gap:11px;padding:12px 16px;border-right:1px solid #e4eaf1;min-width:0}
.bt-step:last-child{border-right:none}
.bt-step-no{flex:0 0 26px;height:26px;border-radius:50%;background:#eef2f7;color:#68778b;font-weight:800;font-size:.8rem;display:flex;align-items:center;justify-content:center}
.bt-step-txt{font-size:.87rem;font-weight:700;color:#68778b;line-height:1.28}
.bt-step-txt small{display:block;font-weight:500;font-size:.76rem;color:#7a899c;margin-top:1px}
.bt-step.on{background:#f2f6fc}
.bt-step.on .bt-step-no{background:#315f9f;color:#fff}
.bt-step.on .bt-step-txt{color:#14243a}
.bt-step.done{background:#fafdfb}
.bt-step.done .bt-step-no{background:#15803d;color:#fff}
.bt-step.done .bt-step-txt{color:#1e3a29}
.bt-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:6px 0 12px 0}
.bt-stat{background:#fff;border:1px solid #dce4ef;border-radius:12px;padding:14px 16px}
.bt-stat-l{font-size:.74rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#68778b}
.bt-stat-v{font-size:1.82rem;font-weight:800;letter-spacing:-.03em;color:#14243a;line-height:1.2;margin-top:3px;font-variant-numeric:tabular-nums}
.bt-stat-v small{font-size:.92rem;font-weight:600;color:#68778b;margin-left:3px}
.bt-stat-h{font-size:.79rem;color:#68778b;margin-top:3px;line-height:1.35}
.bt-stat.hi{border-color:#315f9f;background:#f3f7fd}
.bt-note{border:1px solid #d5e2f2;background:#f5f9ff;border-radius:10px;padding:12px 16px;color:#243b57;font-size:.91rem;line-height:1.58;margin:0 0 14px 0}
.bt-note b{color:#14243a}
.bt-note-chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.bt-legend{display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:.8rem;color:#5b6b7f;margin:4px 0 8px 0}
.bt-scroll{max-height:680px;overflow:auto;border:1px solid #dce4ef;border-radius:12px;background:#fff}
.bt-table{width:100%;border-collapse:collapse;font-size:.89rem}
.bt-table th{position:sticky;top:0;z-index:1;background:#f6f8fb;color:#4a5b72;text-align:left;font-weight:700;font-size:.76rem;letter-spacing:.03em;text-transform:uppercase;padding:10px 14px;border-bottom:1px solid #dce4ef;white-space:nowrap}
.bt-table td{padding:10px 14px;border-bottom:1px solid #eef2f7;color:#243b57;vertical-align:middle}
.bt-table tr:last-child td{border-bottom:none}
.bt-table tbody tr:hover td{background:#f8fbff}
.bt-table .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bt-table .nm{font-weight:700;color:#14243a;white-space:nowrap}
.bt-table .sk{color:#5b6b7f;font-size:.84rem}
.bt-bar{position:relative;height:9px;min-width:115px;background:#e9eff7;border-radius:5px}
.bt-bar i{position:absolute;left:0;top:0;bottom:0;background:#315f9f;border-radius:5px}
.bt-bar b{position:absolute;top:-3px;bottom:-3px;width:2.5px;background:#14243a;border-radius:1px}
.bt-chip{display:inline-block;padding:3px 9px;border-radius:6px;font-size:.77rem;font-weight:700;white-space:nowrap;line-height:1.3}
.bt-chip.good{background:#dcfce7;color:#166534}
.bt-chip.mid{background:#fef3c7;color:#92400e}
.bt-chip.bad{background:#fee2e2;color:#991b1b}
.bt-chip.na{background:#eef2f7;color:#5b6b7f}
.bt-cell{display:inline-block;min-width:36px;text-align:center;padding:3px 2px;border-radius:5px;font-weight:700;font-size:.81rem;font-variant-numeric:tabular-nums}
.bt-cell.hi{background:#dcfce7;color:#166534}
.bt-cell.md{background:#fef3c7;color:#92400e}
.bt-cell.lo{background:#fee2e2;color:#991b1b}
.bt-who{background:#fff;border:1px solid #dce4ef;border-radius:12px;padding:16px 18px;margin-bottom:10px}
.bt-who-top{display:flex;flex-wrap:wrap;justify-content:space-between;gap:14px;align-items:flex-start}
.bt-who-name{font-size:1.38rem;font-weight:800;letter-spacing:-.025em;color:#14243a;line-height:1.18}
.bt-who-sch{color:#5b6b7f;font-size:.87rem;margin-top:2px}
.bt-trio{display:flex;gap:10px;flex-wrap:wrap}
.bt-trio div{min-width:98px;padding:8px 13px;border-radius:10px;background:#f4f7fb;border:1px solid #e4eaf1}
.bt-trio span{display:block;font-size:.69rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#5b6b7f}
.bt-trio strong{font-size:1.36rem;font-weight:800;color:#14243a;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.bt-trio .main{background:#315f9f;border-color:#315f9f}
.bt-trio .main span{color:#d7e5f7}
.bt-trio .main strong{color:#fff}
.bt-strip-lbl{font-size:.74rem;font-weight:700;color:#5b6b7f;text-transform:uppercase;letter-spacing:.04em;margin:12px 0 6px 0}
.bt-strip{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px}
.bt-qchip{border-radius:8px;border:1px solid #dce4ef;padding:6px 4px;text-align:center;background:#f9fbfd}
.bt-qchip em{display:block;font-style:normal;font-size:.68rem;font-weight:700;color:#5b6b7f}
.bt-qchip strong{display:block;font-size:.94rem;color:#14243a;font-variant-numeric:tabular-nums;margin:1px 0}
.bt-qchip small{display:block;font-size:.66rem;color:#5b6b7f}
.bt-qchip.good{border-color:#86efac;background:#f0fdf4}
.bt-qchip.mid{border-color:#fcd34d;background:#fffbeb}
.bt-qchip.bad{border-color:#fca5a5;background:#fef2f2}
.bt-q{background:#fff;border:1px solid #dce4ef;border-radius:12px;margin:0 0 14px 0;overflow:hidden}
.bt-q-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;align-items:flex-start;padding:14px 18px;border-bottom:1px solid #eaeff6;background:#f9fbfe}
.bt-q-title{display:flex;gap:12px;align-items:flex-start;min-width:0;flex:1 1 340px}
.bt-q-no{flex:0 0 32px;height:32px;border-radius:8px;background:#14243a;color:#fff;font-weight:800;font-size:.88rem;display:flex;align-items:center;justify-content:center}
.bt-q-text{font-size:.92rem;line-height:1.52;color:#14243a;font-weight:600}
.bt-q-scores{display:flex;gap:7px;align-items:center;flex-wrap:wrap}
.bt-sc{padding:4px 10px;border-radius:7px;background:#eef2f7;font-size:.79rem;color:#4a5b72;white-space:nowrap;font-variant-numeric:tabular-nums}
.bt-sc b{font-size:.96rem;color:#14243a}
.bt-sc.model{background:#315f9f;color:#d7e5f7}
.bt-sc.model b{color:#fff}
.bt-q-body{display:grid;grid-template-columns:1fr 1fr;gap:0}
.bt-pane{padding:14px 18px;min-width:0}
.bt-pane+.bt-pane{border-left:1px solid #eaeff6;background:#fcfdff}
.bt-pane-l{font-size:.73rem;font-weight:800;letter-spacing:.05em;text-transform:uppercase;margin-bottom:7px;display:flex;justify-content:space-between;align-items:center;gap:8px}
.bt-pane-l.stu{color:#166534}
.bt-pane-l.key{color:#315f9f}
.bt-pane-t{font-size:.91rem;line-height:1.68;color:#1f2f45;word-break:break-word}
.bt-pane-t mark{background:#dcfce7;color:#14532d;padding:1px 5px;border-radius:4px;font-weight:600}
.bt-pane-t.empty{color:#991b1b;font-style:italic}
.bt-pane-m{margin-top:9px;padding-top:7px;border-top:1px dashed #e4eaf1;font-size:.77rem;color:#5b6b7f}
.bt-rub{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;padding:12px 18px 14px 18px;border-top:1px solid #eaeff6;background:#f9fbfe}
.bt-rub-i span{display:flex;justify-content:space-between;font-size:.74rem;font-weight:700;color:#35465c;margin-bottom:4px}
.bt-rub-i small{display:block;font-size:.73rem;color:#5b6b7f;margin-top:4px;font-variant-numeric:tabular-nums}
.bt-sec-hdr{font-size:.82rem;font-weight:700;color:#315f9f;margin:4px 0 6px 0}.bt-compact{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;padding:10px 14px;background:#fff;border:1px solid #dce4ef;border-radius:10px;font-size:.87rem;color:#35465c;margin:0 0 12px 0}.bt-compact b{color:#14243a;font-variant-numeric:tabular-nums}
@media (max-width:760px){
.bt-q-body{grid-template-columns:1fr}
.bt-pane+.bt-pane{border-left:none;border-top:1px solid #eaeff6}
.bt-rub{grid-template-columns:repeat(2,minmax(0,1fr))}
.bt-strip{grid-template-columns:repeat(5,minmax(0,1fr))}
.bt-steps{flex-direction:column}
.bt-step{border-right:none;border-bottom:1px solid #e4eaf1}
}
</style>""".replace("\n", "")

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "adalah", "atau", "dengan",
    "ini", "itu", "agar", "karena", "sebagai", "dalam", "oleh", "akan", "bisa",
    "dapat", "juga", "tidak", "ada", "satu", "dua", "lebih", "saat", "jika", "maka",
    "serta", "secara", "supaya", "sehingga", "biasanya", "misalnya", "apa", "siapa",
}

RUBRIK_LABEL = (
    ("isi", "Isi", 4),
    ("organisasi", "Organisasi", 2),
    ("tata_bahasa", "Tata bahasa", 2),
    ("mekanik", "Mekanik", 2),
)


def esc(teks: Any) -> str:
    """Escape HTML satu baris (newline diubah menjadi spasi)."""
    bersih = str(teks).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return html.escape(bersih)


def esc_multiline(teks: Any) -> str:
    """Escape HTML multi-baris dengan mengubah newline menjadi <br> (tanpa karakter \\n mentah)."""
    baris = str(teks).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "<br>".join(html.escape(b) for b in baris)


def fmt(nilai: float, digit: int = 1) -> str:
    """Angka dengan koma desimal gaya Indonesia."""
    return f"{float(nilai):.{digit}f}".replace(".", ",")


def fmt_selisih(nilai: float, digit: int = 1) -> str:
    return ("+" if nilai >= 0 else "−") + fmt(abs(nilai), digit)


def tingkat_kedekatan(selisih: float | None, maksimum: float) -> tuple[str, str]:
    """Kelas CSS dan label status berdasarkan skala soal (0–10) atau total kelas (0–100).

    Pada skala butir (maks 10, MAE model ~0,62, RMSE ~0,87):
      - <= 0,75 poin : Sangat dekat
      - <= 1,50 poin : Cukup dekat
      - >  1,50 poin : Perlu dicek guru
    Pada skala total 100:
      - <= 5,0 poin  : Sangat dekat
      - <= 10,0 poin : Cukup dekat
      - >  10,0 poin : Perlu dicek guru
    """
    if selisih is None:
        return "na", "Tanpa skor guru"
    mutlak = abs(float(selisih))
    if maksimum <= 10.5:
        if mutlak <= 0.75:
            return "good", "Sangat dekat"
        if mutlak <= 1.50:
            return "mid", "Cukup dekat"
        return "bad", "Perlu dicek guru"
    rasio = mutlak / max(maksimum, 1.0)
    if rasio <= 0.05:
        return "good", "Sangat dekat"
    if rasio <= 0.10:
        return "mid", "Cukup dekat"
    return "bad", "Perlu dicek guru"


def sorot_kata_kunci(jawaban: str, kunci: str) -> tuple[str, int, int]:
    """HTML jawaban (aman tanpa \\n mentah) dengan kata kunci disorot, jumlah cocok, total kunci."""
    kata_kunci: list[str] = []
    for k in re.findall(r"[A-Za-zÀ-ÿ0-9]+", str(kunci).lower()):
        if len(k) >= 4 and k not in STOPWORDS_ID and k not in kata_kunci:
            kata_kunci.append(k)
    teks_mentah = str(jawaban).replace("\r\n", "\n").replace("\r", "\n")
    if not teks_mentah.strip():
        return "", 0, len(kata_kunci)
    kata_jawaban = set(re.findall(r"[A-Za-zÀ-ÿ0-9]+", teks_mentah.lower()))
    cocok = [k for k in kata_kunci if k in kata_jawaban]
    if not cocok:
        return esc_multiline(teks_mentah), 0, len(kata_kunci)
    pola = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(cocok, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    bagian = pola.split(teks_mentah)
    keluar = [
        f"<mark>{esc_multiline(s)}</mark>" if i % 2 else esc_multiline(s)
        for i, s in enumerate(bagian)
    ]
    return "".join(keluar), len(cocok), len(kata_kunci)


def stepper_html(aktif: int, selesai: int = 0) -> str:
    langkah = (
        ("Pilih sumber jawaban", "Contoh 12 siswa atau unggah Excel/CSV"),
        ("Periksa pratinjau", "Pastikan daftar siswa & jawaban terbaca"),
        ("Jalankan penilaian", "Lihat rekap kelas & rincian per siswa"),
    )
    item = []
    for n, (judul, ket) in enumerate(langkah, start=1):
        kelas = "bt-step"
        if n == aktif:
            kelas += " on"
        elif n <= selesai:
            kelas += " done"
        tanda = "✓" if (n <= selesai and n != aktif) else str(n)
        item.append(
            f'<div class="{kelas}"><div class="bt-step-no">{tanda}</div>'
            f'<div class="bt-step-txt">{esc(judul)}<small>{esc(ket)}</small></div></div>'
        )
    return f'<div class="bt-steps">{"".join(item)}</div>'


def stat_cards_html(kartu: list[tuple[str, str, str, str, bool]]) -> str:
    """Setiap kartu: (label, nilai, satuan, keterangan, sorot)."""
    isi = []
    for label, nilai, satuan, ket, sorot in kartu:
        satuan_html = f"<small>{esc(satuan)}</small>" if satuan else ""
        ket_html = f'<div class="bt-stat-h">{esc(ket)}</div>' if ket else ""
        isi.append(
            f'<div class="bt-stat{" hi" if sorot else ""}"><div class="bt-stat-l">{esc(label)}</div>'
            f'<div class="bt-stat-v">{esc(nilai)}{satuan_html}</div>{ket_html}</div>'
        )
    return f'<div class="bt-stats">{"".join(isi)}</div>'


def ringkasan_kalimat(n: int, mae: float | None, n_dekat: int, n_cukup: int = 0, n_cek: int = 0) -> str:
    """Kalimat ringkas berbahasa awam + chip sebaran kedekatan untuk guru."""
    if mae is None:
        return (
            f"<b>{n} siswa</b> selesai dinilai model. Berkas ini tidak menyertakan nilai guru, "
            "sehingga skor di bawah adalah estimasi model — periksa kembali jawaban berskor rendah sebelum dipakai."
        )
    kalimat = (
        f"Secara rata-rata, skor model hanya berselisih <b>{fmt(mae, 1)} poin</b> dari nilai asli guru "
        f"(skala 0–100)."
    )
    chips = (
        '<div class="bt-note-chips">'
        f'<span class="bt-chip good">{n_dekat} siswa sangat dekat (≤5 poin)</span>'
        f'<span class="bt-chip mid">{n_cukup} siswa cukup dekat (5–10 poin)</span>'
        f'<span class="bt-chip bad">{n_cek} siswa perlu dicek (&gt;10 poin)</span>'
        "</div>"
    )
    return kalimat + chips


def tabel_kelas_html(baris: list[dict[str, Any]]) -> str:
    """Tabel rekap kelas. Setiap baris: no (opsional), nama, sekolah, model, asli (opsional)."""
    ada_asli = any(b.get("asli") is not None for b in baris)
    kepala = "<th>No</th><th>Siswa</th><th>Sekolah</th><th class=\"num\">Skor model</th>"
    if ada_asli:
        kepala += "<th class=\"num\">Skor guru</th><th class=\"num\">Selisih</th>"
    kepala += "<th>Visual (0–100)</th><th>Kedekatan</th>"
    isi = []
    for idx, b in enumerate(baris, start=1):
        model = float(b["model"])
        asli = b.get("asli")
        kelas, label = tingkat_kedekatan(None if asli is None else model - float(asli), 100.0)
        bar = f'<div class="bt-bar"><i style="width:{max(0.0, min(100.0, model)):.1f}%"></i>'
        if asli is not None:
            bar += f'<b style="left:{max(0.0, min(100.0, float(asli))):.1f}%"></b>'
        bar += "</div>"
        sel_td = ""
        if ada_asli:
            if asli is None:
                sel_td = '<td class="num">–</td><td class="num">–</td>'
            else:
                sel_td = (
                    f'<td class="num">{fmt(asli, 1)}</td>'
                    f'<td class="num">{fmt_selisih(model - float(asli), 1)}</td>'
                )
        isi.append(
            f'<tr><td class="sk">{idx}</td><td class="nm">{esc(b["nama"])}</td>'
            f'<td class="sk">{esc(b.get("sekolah", ""))}</td>'
            f'<td class="num"><b>{fmt(model, 1)}</b></td>{sel_td}<td>{bar}</td>'
            f'<td><span class="bt-chip {kelas}">{esc(label)}</span></td></tr>'
        )
    return (
        f'<div class="bt-scroll"><table class="bt-table"><thead><tr>{kepala}</tr></thead>'
        f'<tbody>{"".join(isi)}</tbody></table></div>'
    )


def legenda_tabel_html(ada_asli: bool) -> str:
    bagian = [
        '<span><i style="display:inline-block;width:14px;height:8px;background:#315f9f;border-radius:3px;margin-right:5px"></i>Batang biru = skor prediksi model</span>'
    ]
    if ada_asli:
        bagian.append(
            '<span><i style="display:inline-block;width:2.5px;height:12px;background:#14243a;margin:0 6px -2px 0"></i>Garis tegak hitam = skor asli guru</span>'
        )
        bagian.append("<span>Selisih negatif (−) = skor model lebih rendah dari guru; positif (+) = lebih tinggi</span>")
    return f'<div class="bt-legend">{"".join(bagian)}</div>'


def _kelas_sel(skor: float, maks: float = 10.0) -> str:
    rasio = skor / maks
    if rasio >= 0.75:
        return "hi"
    if rasio >= 0.5:
        return "md"
    return "lo"


def tabel_per_soal_html(baris: list[dict[str, Any]], jumlah_soal: int = 10) -> str:
    """Peta skor per soal seluruh siswa. Setiap baris: nama, soal (daftar skor)."""
    kepala = "<th>Siswa</th>" + "".join(f'<th class="num">S{i}</th>' for i in range(1, jumlah_soal + 1))
    isi = []
    for b in baris:
        sel = "".join(
            f'<td class="num"><span class="bt-cell {_kelas_sel(float(s))}">{fmt(s, 1)}</span></td>'
            for s in b["soal"]
        )
        isi.append(f'<tr><td class="nm">{esc(b["nama"])}</td>{sel}</tr>')
    return (
        f'<div class="bt-scroll"><table class="bt-table"><thead><tr>{kepala}</tr></thead>'
        f'<tbody>{"".join(isi)}</tbody></table></div>'
        '<div class="bt-legend" style="margin-top:8px"><span><span class="bt-cell hi">≥7,5</span> baik</span>'
        '<span><span class="bt-cell md">5,0–7,4</span> sedang</span>'
        '<span><span class="bt-cell lo">&lt;5,0</span> rendah / perlu ditinjau</span></div>'
    )


def preview_tabel_html(baris: list[dict[str, Any]], total_soal: int) -> str:
    """Pratinjau berkas sebelum dinilai: siswa, sekolah, kelengkapan jawaban."""
    isi = []
    for idx, b in enumerate(baris, start=1):
        terisi = int(b["terisi"])
        if terisi == total_soal:
            kelas, label = "good", "Lengkap"
        elif terisi > 0:
            kelas, label = "mid", f"{total_soal - terisi} soal kosong (dinilai 0)"
        else:
            kelas, label = "bad", "Tidak ada jawaban"
        isi.append(
            f'<tr><td class="sk">{idx}</td><td class="nm">{esc(b["nama"])}</td>'
            f'<td class="sk">{esc(b.get("sekolah", ""))}</td>'
            f'<td class="num">{terisi}/{total_soal}</td>'
            f'<td><span class="bt-chip {kelas}">{esc(label)}</span></td></tr>'
        )
    return (
        '<div class="bt-scroll" style="max-height:260px"><table class="bt-table"><thead><tr>'
        '<th>No</th><th>Siswa</th><th>Sekolah</th><th class="num">Jawaban terisi</th><th>Status</th></tr></thead>'
        f'<tbody>{"".join(isi)}</tbody></table></div>'
    )


def header_siswa_html(
    nama: str,
    sekolah: str,
    total_model: float,
    total_asli: float | None,
    soal: list[dict[str, Any]],
    margin_estimasi: float | None = None,
) -> str:
    """Kartu ringkasan satu siswa (dipakai baik pada hasil batch maupun hasil manual)."""
    selisih = None if total_asli is None else total_model - total_asli
    kelas, label = tingkat_kedekatan(selisih, 100.0)
    trio = f'<div class="main"><span>Skor model</span><strong>{fmt(total_model, 1)} / 100</strong></div>'
    if total_asli is not None:
        trio += f'<div><span>Skor guru</span><strong>{fmt(total_asli, 1)} / 100</strong></div>'
        trio += f'<div><span>Selisih</span><strong>{fmt_selisih(selisih, 1)} poin</strong></div>'  # type: ignore[arg-type]
    elif margin_estimasi is not None:
        bawah = max(0.0, total_model - margin_estimasi)
        atas = min(100.0, total_model + margin_estimasi)
        trio += f'<div><span>Rentang estimasi</span><strong>{fmt(bawah, 1)}–{fmt(atas, 1)}</strong></div>'
        trio += f'<div><span>Skor bulat</span><strong>{int(round(total_model))} / 100</strong></div>'
    chip = ""
    if selisih is not None:
        chip = f'<div style="margin-top:8px"><span class="bt-chip {kelas}">{esc(label)}</span></div>'
    sekolah_html = f'<div class="bt-who-sch">{esc(sekolah)}</div>' if sekolah else ""

    strip = []
    for item in soal:
        no = int(item["no"])
        sm = float(item["model"])
        sa = item.get("asli")
        if sa is not None:
            k, _ = tingkat_kedekatan(sm - float(sa), 10.0)
            bawah_txt = f"guru {fmt(sa, 0)}"
        else:
            k = "good" if sm >= 7.5 else ("mid" if sm >= 5.0 else "bad")
            bawah_txt = f"bulat {int(round(sm))}"
        strip.append(
            f'<div class="bt-qchip {k}"><em>S{no}</em>'
            f"<strong>{fmt(sm, 1)}</strong><small>{bawah_txt}</small></div>"
        )
    ket_strip = (
        "Ringkasan 10 butir (angka tebal = skor model skala 0–10; warna = kedekatan dengan skor guru)"
        if total_asli is not None
        else "Ringkasan 10 butir (skala 0–10 per soal; hijau ≥7,5 · kuning 5,0–7,4 · merah <5,0)"
    )
    return (
        '<div class="bt-who"><div class="bt-who-top"><div>'
        f'<div class="bt-who-name">{esc(nama)}</div>{sekolah_html}{chip}</div>'
        f'<div class="bt-trio">{trio}</div></div>'
        f'<div class="bt-strip-lbl">{esc(ket_strip)}</div>'
        f'<div class="bt-strip">{"".join(strip)}</div></div>'
    )


def _batang_rubrik(model: float, maks: float, guru: float | None) -> str:
    persen = max(0.0, min(100.0, model / maks * 100.0))
    bar = f'<div class="bt-bar"><i style="width:{persen:.1f}%"></i>'
    if guru is not None:
        bar += f'<b style="left:{max(0.0, min(100.0, guru / maks * 100.0)):.1f}%"></b>'
    return bar + "</div>"


def kartu_soal_html(
    no: int,
    pertanyaan: str,
    jawaban: str,
    kunci: str,
    skor_model: float,
    skor_bulat: int,
    rubrik_model: dict[str, float],
    asli: dict[str, Any] | None,
) -> str:
    """Satu kartu soal satu baris HTML: skor, jawaban siswa vs kunci, dan 4 aspek rubrik."""
    skor_asli = None if not asli or asli.get("skor") is None else float(asli["skor"])
    selisih = None if skor_asli is None else skor_model - skor_asli
    kelas, label = tingkat_kedekatan(selisih, 10.0)

    skor_html = f'<div class="bt-sc model">Model <b>{fmt(skor_model, 2)}</b> / 10 · bulat {skor_bulat}</div>'
    if skor_asli is not None:
        skor_html += f'<div class="bt-sc">Guru <b>{fmt(skor_asli, 0)}</b> / 10</div>'
        skor_html += f'<span class="bt-chip {kelas}">{fmt_selisih(selisih, 2)} · {esc(label)}</span>'  # type: ignore[arg-type]

    jawaban_html, n_cocok, n_kunci = sorot_kata_kunci(jawaban, kunci)
    lencana_kunci = f'<span style="font-weight:600;color:#4a5b72">{n_cocok}/{n_kunci} kata kunci cocok</span>' if n_kunci else ""
    if jawaban_html:
        panel_siswa = f'<div class="bt-pane-t">{jawaban_html}</div>'
        meta = (
            f'<div class="bt-pane-m">Kata berlatar hijau pada jawaban siswa cocok dengan konsep pada kunci acuan ({n_cocok} dari {n_kunci} kata penting).</div>'
            if n_kunci
            else ""
        )
    else:
        panel_siswa = '<div class="bt-pane-t empty">Jawaban kosong — otomatis dinilai 0 oleh sistem.</div>'
        meta = ""
    kunci_html = esc_multiline(kunci) if kunci else "<em>Kunci acuan tidak tersedia.</em>"

    rubrik = []
    for kunci_r, label_r, maks in RUBRIK_LABEL:
        nilai = float(rubrik_model.get(kunci_r, 0.0))
        guru = None if not asli or asli.get(kunci_r) is None else float(asli[kunci_r])
        kanan_atas = f"{fmt(nilai, 1)} / {maks}"
        bawah = f"Prediksi model: {fmt(nilai, 2)}"
        if guru is not None:
            bawah += f" · Skor guru: {fmt(guru, 0)}"
        rubrik.append(
            f'<div class="bt-rub-i"><span><b>{esc(label_r)}</b><em>{kanan_atas}</em></span>'
            f'{_batang_rubrik(nilai, maks, guru)}<small>{bawah}</small></div>'
        )

    return (
        '<div class="bt-q"><div class="bt-q-head"><div class="bt-q-title">'
        f'<div class="bt-q-no">{no}</div><div class="bt-q-text">{esc_multiline(pertanyaan)}</div></div>'
        f'<div class="bt-q-scores">{skor_html}</div></div>'
        f'<div class="bt-q-body"><div class="bt-pane"><div class="bt-pane-l stu"><span>Jawaban siswa</span>{lencana_kunci}</div>'
        f'{panel_siswa}{meta}</div>'
        '<div class="bt-pane"><div class="bt-pane-l key"><span>Kunci jawaban / acuan guru</span></div>'
        f'<div class="bt-pane-t">{kunci_html}</div>'
        '<div class="bt-pane-m">Acuan konseptual yang dipakai model untuk mengukur kemiripan makna &amp; cakupan istilah.</div></div></div>'
        f'<div class="bt-rub">{"".join(rubrik)}</div></div>'
    )
