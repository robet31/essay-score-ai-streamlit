"""Komponen tampilan (HTML + CSS) untuk halaman penilaian banyak siswa.

Semua fungsi mengembalikan string HTML tanpa baris baru dan tanpa indentasi
karena Markdown Streamlit memperlakukan baris berindentasi sebagai blok kode.
Modul ini sengaja tidak mengimpor Streamlit supaya mudah diuji.
"""
from __future__ import annotations

import html
import re
from typing import Any

# Warna mengikuti tema aplikasi (navy, biru, abu netral). Hijau/kuning/merah
# hanya dipakai untuk status kedekatan skor, bukan dekorasi.
BATCH_CSS = """<style>
.bt-title{margin:2px 0 4px 0;font-size:1.9rem;font-weight:800;letter-spacing:-.03em;color:#14243a;line-height:1.15}
.bt-sub{color:#68778b;font-size:.95rem;margin:0 0 14px 0}
.bt-steps{display:flex;gap:0;margin:6px 0 18px 0;border:1px solid #e4eaf1;border-radius:12px;background:#fff;overflow:hidden}
.bt-step{flex:1;display:flex;align-items:center;gap:10px;padding:12px 16px;border-right:1px solid #e4eaf1;min-width:0}
.bt-step:last-child{border-right:none}
.bt-step-no{flex:0 0 26px;height:26px;border-radius:50%;background:#eef2f7;color:#68778b;font-weight:800;font-size:.82rem;display:flex;align-items:center;justify-content:center}
.bt-step-txt{font-size:.88rem;font-weight:700;color:#68778b;line-height:1.25}
.bt-step-txt small{display:block;font-weight:500;font-size:.76rem}
.bt-step.on{background:#f3f7fd}
.bt-step.on .bt-step-no{background:#315f9f;color:#fff}
.bt-step.on .bt-step-txt{color:#14243a}
.bt-step.done .bt-step-no{background:#15803d;color:#fff}
.bt-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:4px 0 12px 0}
.bt-stat{background:#fff;border:1px solid #e4eaf1;border-radius:12px;padding:14px 16px}
.bt-stat-l{font-size:.76rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#68778b}
.bt-stat-v{font-size:1.85rem;font-weight:800;letter-spacing:-.03em;color:#14243a;line-height:1.2;margin-top:2px}
.bt-stat-v small{font-size:.95rem;font-weight:600;color:#68778b;margin-left:3px}
.bt-stat-h{font-size:.8rem;color:#68778b;margin-top:2px}
.bt-stat.hi{border-color:#315f9f;background:#f3f7fd}
.bt-note{border-left:4px solid #315f9f;background:#f3f7fd;border-radius:0 10px 10px 0;padding:12px 16px;color:#243b57;font-size:.93rem;line-height:1.6;margin:0 0 12px 0}
.bt-note b{color:#14243a}
.bt-legend{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:.8rem;color:#68778b;margin:2px 0 8px 0}
.bt-scroll{max-height:640px;overflow:auto;border:1px solid #e4eaf1;border-radius:12px;background:#fff}
.bt-table{width:100%;border-collapse:collapse;font-size:.9rem}
.bt-table th{position:sticky;top:0;z-index:1;background:#f6f8fb;color:#4a5b72;text-align:left;font-weight:700;font-size:.78rem;letter-spacing:.03em;text-transform:uppercase;padding:10px 14px;border-bottom:1px solid #e4eaf1;white-space:nowrap}
.bt-table td{padding:10px 14px;border-bottom:1px solid #eef2f7;color:#243b57;vertical-align:middle}
.bt-table tr:last-child td{border-bottom:none}
.bt-table tbody tr:hover td{background:#fafcff}
.bt-table .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bt-table .nm{font-weight:700;color:#14243a;white-space:nowrap}
.bt-table .sk{color:#68778b;font-size:.84rem}
.bt-bar{position:relative;height:8px;min-width:110px;background:#eaf0f7;border-radius:4px}
.bt-bar i{position:absolute;left:0;top:0;bottom:0;background:#315f9f;border-radius:4px}
.bt-bar b{position:absolute;top:-3px;bottom:-3px;width:2px;background:#14243a;border-radius:1px}
.bt-chip{display:inline-block;padding:2px 9px;border-radius:6px;font-size:.78rem;font-weight:700;white-space:nowrap}
.bt-chip.good{background:#dcfce7;color:#166534}
.bt-chip.mid{background:#fef3c7;color:#92400e}
.bt-chip.bad{background:#fee2e2;color:#991b1b}
.bt-chip.na{background:#eef2f7;color:#68778b}
.bt-cell{display:inline-block;min-width:34px;text-align:center;padding:3px 0;border-radius:5px;font-weight:700;font-size:.82rem;font-variant-numeric:tabular-nums}
.bt-cell.hi{background:#dcfce7;color:#166534}
.bt-cell.md{background:#fef3c7;color:#92400e}
.bt-cell.lo{background:#fee2e2;color:#991b1b}
.bt-who{background:#fff;border:1px solid #e4eaf1;border-radius:12px;padding:16px 18px}
.bt-who-top{display:flex;flex-wrap:wrap;justify-content:space-between;gap:14px;align-items:flex-start}
.bt-who-name{font-size:1.45rem;font-weight:800;letter-spacing:-.025em;color:#14243a;line-height:1.15}
.bt-who-sch{color:#68778b;font-size:.88rem;margin-top:2px}
.bt-trio{display:flex;gap:10px;flex-wrap:wrap}
.bt-trio div{min-width:96px;padding:8px 12px;border-radius:10px;background:#f6f8fb}
.bt-trio span{display:block;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#68778b}
.bt-trio strong{font-size:1.4rem;font-weight:800;color:#14243a;letter-spacing:-.02em}
.bt-trio .main{background:#315f9f}
.bt-trio .main span{color:#cfe0f5}
.bt-trio .main strong{color:#fff}
.bt-strip{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px;margin-top:14px}
.bt-qchip{border-radius:8px;border:1px solid #e4eaf1;padding:6px 4px;text-align:center;background:#fff}
.bt-qchip em{display:block;font-style:normal;font-size:.68rem;font-weight:700;color:#68778b}
.bt-qchip strong{display:block;font-size:.95rem;color:#14243a;font-variant-numeric:tabular-nums}
.bt-qchip small{display:block;font-size:.66rem;color:#68778b}
.bt-qchip.good{border-color:#86efac;background:#f0fdf4}
.bt-qchip.mid{border-color:#fcd34d;background:#fffbeb}
.bt-qchip.bad{border-color:#fca5a5;background:#fef2f2}
.bt-q{background:#fff;border:1px solid #e4eaf1;border-radius:12px;margin:0 0 14px 0;overflow:hidden}
.bt-q-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;align-items:flex-start;padding:14px 18px;border-bottom:1px solid #eef2f7;background:#fafcff}
.bt-q-title{display:flex;gap:12px;align-items:flex-start;min-width:0;flex:1 1 360px}
.bt-q-no{flex:0 0 34px;height:34px;border-radius:9px;background:#14243a;color:#fff;font-weight:800;display:flex;align-items:center;justify-content:center}
.bt-q-text{font-size:.93rem;line-height:1.5;color:#14243a;font-weight:600}
.bt-q-scores{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.bt-sc{padding:4px 10px;border-radius:8px;background:#eef2f7;font-size:.8rem;color:#4a5b72;white-space:nowrap}
.bt-sc b{font-size:1rem;color:#14243a}
.bt-sc.model{background:#315f9f;color:#cfe0f5}
.bt-sc.model b{color:#fff}
.bt-q-body{display:grid;grid-template-columns:1fr 1fr;gap:0}
.bt-pane{padding:14px 18px;min-width:0}
.bt-pane+.bt-pane{border-left:1px solid #eef2f7}
.bt-pane-l{font-size:.74rem;font-weight:800;letter-spacing:.05em;text-transform:uppercase;margin-bottom:6px}
.bt-pane-l.stu{color:#166534}
.bt-pane-l.key{color:#315f9f}
.bt-pane-t{font-size:.92rem;line-height:1.7;color:#1f2f45;white-space:pre-wrap;word-break:break-word}
.bt-pane-t mark{background:#bbf7d0;color:#14532d;padding:1px 4px;border-radius:4px;font-weight:600}
.bt-pane-t.empty{color:#991b1b;font-style:italic}
.bt-pane-m{margin-top:8px;font-size:.78rem;color:#68778b}
.bt-rub{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;padding:12px 18px 16px 18px;border-top:1px solid #eef2f7;background:#fafcff}
.bt-rub-i span{display:block;font-size:.74rem;font-weight:700;color:#4a5b72;margin-bottom:3px}
.bt-rub-i small{display:block;font-size:.74rem;color:#68778b;margin-top:3px}
.bt-pick-hint{font-size:.82rem;color:#68778b;margin:0 0 6px 0}
@media (max-width:760px){
.bt-q-body{grid-template-columns:1fr}
.bt-pane+.bt-pane{border-left:none;border-top:1px solid #eef2f7}
.bt-rub{grid-template-columns:repeat(2,minmax(0,1fr))}
.bt-strip{grid-template-columns:repeat(5,minmax(0,1fr))}
.bt-steps{flex-direction:column}
.bt-step{border-right:none;border-bottom:1px solid #e4eaf1}
}
</style>"""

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
    return html.escape(str(teks))


def fmt(nilai: float, digit: int = 1) -> str:
    """Angka dengan koma desimal gaya Indonesia."""
    return f"{float(nilai):.{digit}f}".replace(".", ",")


def fmt_selisih(nilai: float, digit: int = 1) -> str:
    return ("+" if nilai >= 0 else "−") + fmt(abs(nilai), digit)


def tingkat_kedekatan(selisih: float | None, maksimum: float) -> tuple[str, str]:
    """Kelas CSS dan label status dari selisih mutlak terhadap skala maksimum."""
    if selisih is None:
        return "na", "Tanpa skor guru"
    rasio = abs(selisih) / maksimum
    if rasio <= 0.05:
        return "good", "Sangat dekat"
    if rasio <= 0.12:
        return "mid", "Cukup dekat"
    return "bad", "Perlu dicek guru"


def sorot_kata_kunci(jawaban: str, kunci: str) -> tuple[str, int, int]:
    """HTML jawaban dengan kata kunci acuan disorot, jumlah kata cocok, jumlah kata kunci."""
    kata_kunci: list[str] = []
    for k in re.findall(r"[A-Za-zÀ-ÿ0-9]+", str(kunci).lower()):
        if len(k) >= 4 and k not in STOPWORDS_ID and k not in kata_kunci:
            kata_kunci.append(k)
    if not str(jawaban).strip():
        return "", 0, len(kata_kunci)
    kata_jawaban = set(re.findall(r"[A-Za-zÀ-ÿ0-9]+", str(jawaban).lower()))
    cocok = [k for k in kata_kunci if k in kata_jawaban]
    if not cocok:
        return esc(jawaban), 0, len(kata_kunci)
    pola = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(cocok, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    bagian = pola.split(str(jawaban))
    keluar = [f"<mark>{esc(s)}</mark>" if i % 2 else esc(s) for i, s in enumerate(bagian)]
    return "".join(keluar), len(cocok), len(kata_kunci)


def stepper_html(aktif: int, selesai: int = 0) -> str:
    langkah = (
        ("Pilih berkas", "Contoh bawaan atau unggah sendiri"),
        ("Periksa pratinjau", "Pastikan siswa dan jawaban terbaca"),
        ("Nilai", "Jalankan model, lalu lihat hasil"),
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


def ringkasan_kalimat(n: int, mae: float | None, n_dekat: int, n_cek: int) -> str:
    """Kalimat ringkas berbahasa awam untuk guru."""
    if mae is None:
        return (
            f"<b>{n} siswa</b> sudah dinilai model. Berkas ini tidak membawa nilai guru, "
            "jadi hasil di bawah adalah perkiraan model dan perlu Anda tinjau sendiri."
        )
    kalimat = (
        f"Rata-rata, nilai prediksi model berbeda <b>{fmt(mae, 1)} poin</b> dari nilai guru "
        f"(skala 0–100). <b>{n_dekat} dari {n} siswa</b> selisihnya kecil."
    )
    if n_cek:
        kalimat += f" <b>{n_cek} siswa</b> sebaiknya Anda cek jawabannya lebih dulu."
    return kalimat


def tabel_kelas_html(baris: list[dict[str, Any]]) -> str:
    """Tabel rekap kelas. Setiap baris: nama, sekolah, model, asli (opsional)."""
    ada_asli = any(b.get("asli") is not None for b in baris)
    kepala = "<th>Siswa</th><th>Sekolah</th><th class=\"num\">Skor model</th>"
    if ada_asli:
        kepala += "<th class=\"num\">Skor guru</th><th class=\"num\">Selisih</th>"
    kepala += "<th>Perbandingan (0–100)</th><th>Status</th>"
    isi = []
    for b in baris:
        model = float(b["model"])
        asli = b.get("asli")
        kelas, label = tingkat_kedekatan(None if asli is None else model - float(asli), 100.0)
        bar = f'<div class="bt-bar"><i style="width:{max(0, min(100, model)):.1f}%"></i>'
        if asli is not None:
            bar += f'<b style="left:{max(0, min(100, float(asli))):.1f}%"></b>'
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
            f'<tr><td class="nm">{esc(b["nama"])}</td><td class="sk">{esc(b.get("sekolah", ""))}</td>'
            f'<td class="num"><b>{fmt(model, 1)}</b></td>{sel_td}<td>{bar}</td>'
            f'<td><span class="bt-chip {kelas}">{esc(label)}</span></td></tr>'
        )
    return (
        f'<div class="bt-scroll"><table class="bt-table"><thead><tr>{kepala}</tr></thead>'
        f'<tbody>{"".join(isi)}</tbody></table></div>'
    )


def legenda_tabel_html(ada_asli: bool) -> str:
    bagian = ['<span><i style="display:inline-block;width:14px;height:8px;background:#315f9f;border-radius:3px;margin-right:5px"></i>Batang biru = skor model</span>']
    if ada_asli:
        bagian.append('<span><i style="display:inline-block;width:2px;height:12px;background:#14243a;margin:0 6px -2px 0"></i>Garis hitam = skor guru</span>')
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
        '<span><span class="bt-cell md">5–7,4</span> sedang</span>'
        '<span><span class="bt-cell lo">&lt;5</span> rendah</span></div>'
    )


def preview_tabel_html(baris: list[dict[str, Any]], total_soal: int) -> str:
    """Pratinjau berkas sebelum dinilai: siswa, sekolah, kelengkapan jawaban."""
    isi = []
    for b in baris:
        terisi = int(b["terisi"])
        if terisi == total_soal:
            kelas, label = "good", "Lengkap"
        elif terisi > 0:
            kelas, label = "mid", f"{total_soal - terisi} soal kosong (dinilai 0)"
        else:
            kelas, label = "bad", "Tidak ada jawaban"
        isi.append(
            f'<tr><td class="nm">{esc(b["nama"])}</td><td class="sk">{esc(b.get("sekolah", ""))}</td>'
            f'<td class="num">{terisi}/{total_soal}</td><td><span class="bt-chip {kelas}">{esc(label)}</span></td></tr>'
        )
    return (
        '<div class="bt-scroll" style="max-height:380px"><table class="bt-table"><thead><tr>'
        '<th>Siswa</th><th>Sekolah</th><th class="num">Jawaban terisi</th><th>Status</th></tr></thead>'
        f'<tbody>{"".join(isi)}</tbody></table></div>'
    )


def header_siswa_html(
    nama: str,
    sekolah: str,
    total_model: float,
    total_asli: float | None,
    soal: list[dict[str, Any]],
) -> str:
    """Kartu identitas siswa: tiga angka utama dan jalur 10 soal."""
    selisih = None if total_asli is None else total_model - total_asli
    kelas, label = tingkat_kedekatan(selisih, 100.0)
    trio = f'<div class="main"><span>Skor model</span><strong>{fmt(total_model, 1)}</strong></div>'
    if total_asli is not None:
        trio += f'<div><span>Skor guru</span><strong>{fmt(total_asli, 1)}</strong></div>'
        trio += (
            f'<div><span>Selisih</span><strong>{fmt_selisih(selisih, 1)}</strong></div>'  # type: ignore[arg-type]
        )
    chip = ""
    if selisih is not None:
        chip = f'<div style="margin-top:8px"><span class="bt-chip {kelas}">{esc(label)}</span></div>'
    sekolah_html = f'<div class="bt-who-sch">{esc(sekolah)}</div>' if sekolah else ""

    strip = []
    for item in soal:
        no = int(item["no"])
        sm = float(item["model"])
        sa = item.get("asli")
        k, _ = tingkat_kedekatan(None if sa is None else sm - float(sa), 10.0)
        guru = f"guru {fmt(sa, 0)}" if sa is not None else "&nbsp;"
        strip.append(
            f'<div class="bt-qchip {k if sa is not None else ""}"><em>S{no}</em>'
            f"<strong>{fmt(sm, 1)}</strong><small>{guru}</small></div>"
        )
    return (
        '<div class="bt-who"><div class="bt-who-top"><div>'
        f'<div class="bt-who-name">{esc(nama)}</div>{sekolah_html}{chip}</div>'
        f'<div class="bt-trio">{trio}</div></div>'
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
    """Satu kartu soal: skor, jawaban siswa berdampingan dengan kunci, dan rubrik."""
    skor_asli = None if not asli or asli.get("skor") is None else float(asli["skor"])
    selisih = None if skor_asli is None else skor_model - skor_asli
    kelas, label = tingkat_kedekatan(selisih, 10.0)

    skor_html = f'<div class="bt-sc model">Model <b>{fmt(skor_model, 2)}</b> · bulat {skor_bulat}</div>'
    if skor_asli is not None:
        skor_html += f'<div class="bt-sc">Guru <b>{fmt(skor_asli, 0)}</b></div>'
        skor_html += f'<span class="bt-chip {kelas}">{fmt_selisih(selisih, 2)} · {esc(label)}</span>'  # type: ignore[arg-type]

    jawaban_html, n_cocok, n_kunci = sorot_kata_kunci(jawaban, kunci)
    if jawaban_html:
        panel_siswa = f'<div class="bt-pane-t">{jawaban_html}</div>'
        meta = f'<div class="bt-pane-m">Kata kunci yang disebut siswa: {n_cocok} dari {n_kunci}</div>' if n_kunci else ""
    else:
        panel_siswa = '<div class="bt-pane-t empty">Jawaban kosong, otomatis dinilai 0.</div>'
        meta = ""
    kunci_html = esc(kunci) if kunci else "<em>Kunci acuan tidak tersedia.</em>"

    rubrik = []
    for kunci_r, label_r, maks in RUBRIK_LABEL:
        nilai = float(rubrik_model.get(kunci_r, 0.0))
        guru = None if not asli or asli.get(kunci_r) is None else float(asli[kunci_r])
        ket = f"Model {fmt(nilai, 1)} / {maks}"
        if guru is not None:
            ket += f" · guru {fmt(guru, 0)}"
        rubrik.append(
            f'<div class="bt-rub-i"><span>{esc(label_r)}</span>{_batang_rubrik(nilai, maks, guru)}<small>{ket}</small></div>'
        )

    return (
        '<div class="bt-q"><div class="bt-q-head"><div class="bt-q-title">'
        f'<div class="bt-q-no">{no}</div><div class="bt-q-text">{esc(pertanyaan)}</div></div>'
        f'<div class="bt-q-scores">{skor_html}</div></div>'
        '<div class="bt-q-body"><div class="bt-pane"><div class="bt-pane-l stu">Jawaban siswa</div>'
        f'{panel_siswa}{meta}</div>'
        '<div class="bt-pane"><div class="bt-pane-l key">Kunci jawaban</div>'
        f'<div class="bt-pane-t">{kunci_html}</div>'
        '<div class="bt-pane-m">Kata yang sama dengan kunci ditandai hijau di jawaban siswa.</div></div></div>'
        f'<div class="bt-rub">{"".join(rubrik)}</div></div>'
    )
