"""Cek commit baru di GitHub lalu restart aplikasi lewat PM2.

Dijalankan otomatis oleh PM2 (lihat ecosystem.config.cjs, app
`ruang-nilai-update`) dengan mode `--loop`: cek tiap 5 menit tanpa jendela
console. Manual:

    python tools/auto_update.py           # sekali cek
    python tools/auto_update.py --loop    # cek terus tiap 5 menit

Log ditulis ke logs/update.log dengan format yang sama seperti update.ps1 lama.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT_DIR / "logs" / "update.log"
INTERVAL_DETIK = 300
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(pesan: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    baris = f"{datetime.now():%Y-%m-%d %H:%M:%S} {pesan}"
    with LOG_FILE.open("a", encoding="utf-8") as berkas:
        berkas.write(baris + "\n")


def git(*args: str) -> str:
    hasil = subprocess.run(
        ["git", *args],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=NO_WINDOW,
    )
    if hasil.returncode != 0:
        pesan = (hasil.stderr or hasil.stdout).strip().splitlines()
        raise RuntimeError(pesan[-1] if pesan else f"git {' '.join(args)} gagal")
    return hasil.stdout.strip()


def jalankan_pm2(*args: str) -> None:
    perintah = shutil.which("pm2") or r"C:\Program Files\nodejs\pm2.cmd"
    subprocess.run(
        [perintah, *args],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=180,
        shell=False,
        creationflags=NO_WINDOW,
    )


def main() -> None:
    try:
        sebelum = git("rev-parse", "HEAD")
        git("fetch", "--quiet", "origin", "main")
        jarak = git("rev-list", "--count", "HEAD..origin/main")
        if jarak == "0":
            log(f"Tidak ada perubahan ({sebelum[:7]})")
            return

        remote = git("rev-parse", "origin/main")
        log(f"Update tersedia: {sebelum[:7]} -> {remote[:7]}")
        git("pull", "--ff-only", "--quiet", "origin", "main")
        jalankan_pm2("restart", "ruang-nilai-app")
        log("Aplikasi di-restart lewat PM2 dengan kode terbaru")
    except Exception as galat:  # noqa: BLE001 - log apa pun penyebabnya
        log(f"GAGAL: {galat}")


if __name__ == "__main__":
    if "--loop" in sys.argv:
        while True:
            main()
            time.sleep(INTERVAL_DETIK)
    else:
        main()
