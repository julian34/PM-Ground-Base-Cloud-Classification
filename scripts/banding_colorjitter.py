"""Bandingkan hasil ColorJitter: punya kita (data.py) vs setelan ALGA-DMA.

Hanya visualisasi (tanpa training, tidak mengubah kode lain). Untuk tiap kelas
diambil satu citra acak (seeded), lalu diterapkan HANYA ColorJitter (tanpa
affine/flip) agar perbedaan warna terlihat jelas:

    Baris "Kita" : ColorJitter dari build_transforms() di clouddensenet/data.py
    Baris "ALGA" : ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)

Variasi ke-i pada kedua baris memakai seed yang sama (pembanding adil).

Keluaran (default: laporan/gambar/banding_jitter/):
    <kelas>_banding.png        2 baris (Kita / ALGA) x (asli + N variasi)
    ringkasan_banding.png      semua kelas dalam satu gambar

Contoh:
    python scripts/banding_colorjitter.py
    python scripts/banding_colorjitter.py --n-variasi 8 --dpi 300
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clouddensenet import config as C  # noqa: E402
from clouddensenet.data import build_transforms, set_seed  # noqa: E402

JITTER_ALGA = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)


def _muat_viz():
    """Pakai ulang helper (pilih citra, grid, label) dari visualisasi_augmentasi.py."""
    spec = importlib.util.spec_from_file_location(
        "visualisasi_augmentasi", ROOT / "scripts" / "visualisasi_augmentasi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _muat_viz()


def parse_args():
    p = argparse.ArgumentParser(description="Banding ColorJitter: kita vs ALGA")
    p.add_argument("--data-root", type=Path, default=C.DATA_ROOT)
    p.add_argument("--split", default="train")
    p.add_argument("--out", type=Path, default=ROOT / "laporan" / "gambar" / "banding_jitter")
    p.add_argument("--img-size", type=int, default=C.IMG_SIZE)
    p.add_argument("--n-variasi", type=int, default=5)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def jitter_kita(img_size):
    """Ambil ColorJitter yang benar-benar dipakai di train_tf (ikut STRONG_AUG)."""
    train_tf, _ = build_transforms(img_size)
    for t in train_tf.transforms:
        if isinstance(t, T.ColorJitter):
            return t
    raise SystemExit("ColorJitter tidak ditemukan di build_transforms()")


def main():
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)

    sumber = args.data_root / args.split
    if not sumber.is_dir():
        raise SystemExit(f"Folder sumber tidak ada: {sumber}")
    args.out.mkdir(parents=True, exist_ok=True)

    kita = jitter_kita(args.img_size)
    resize = T.Resize((args.img_size, args.img_size))
    lbl_kita = "Kita: " + V._label(kita).replace("\n", " ")
    lbl_alga = "ALGA: " + V._label(JITTER_ALGA).replace("\n", " ")
    print(lbl_kita)
    print(lbl_alga)

    kolom = ["Asli (resize)"] + [f"Variasi {i + 1}" for i in range(args.n_variasi)]
    semua_baris, semua_label = [], []

    for kelas, path in V.pilih_citra_per_kelas(sumber, rng):
        print(f"[{kelas}] {path.name}")
        asli = resize(Image.open(path).convert("RGB"))
        baris_kita, baris_alga = [asli], [asli]
        for i in range(args.n_variasi):
            torch.manual_seed(args.seed + i)      # seed sama untuk kedua jitter
            baris_kita.append(kita(asli))
            torch.manual_seed(args.seed + i)
            baris_alga.append(JITTER_ALGA(asli))

        V.grid([baris_kita, baris_alga], kolom, ["Kita", "ALGA"],
               args.out / f"{kelas}_banding.png", args.dpi,
               judul=f"ColorJitter — {kelas} ({path.name})\n{lbl_kita}\n{lbl_alga}")
        semua_baris += [baris_kita, baris_alga]
        semua_label += [f"{kelas}\nKita", f"{kelas}\nALGA"]

    V.grid(semua_baris, kolom, semua_label, args.out / "ringkasan_banding.png", args.dpi,
           judul=f"Banding ColorJitter per kelas\n{lbl_kita}\n{lbl_alga}")
    print(f"[OK] tersimpan di {args.out}")


if __name__ == "__main__":
    main()
