"""Tiền xử lý ảnh iPad của user: HEIC -> JPG, xoay theo EXIF, xoá EXIF/GPS, resize cạnh dài 1280.

Đầu vào : data_raw/own/<thư mục>/*.HEIC   ("Trong bep" -> trong_bep, "Cho khac" -> cho_khac)
Đầu ra  : data_raw/own_processed/<id>/own_<id>_<NN>.jpg  (NN theo thứ tự tên file gốc, từ 01)
          data_raw/own_processed/mapping.csv

Chạy: python -I src/data/preprocess_own.py [--src data_raw/own] [--out data_raw/own_processed]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
if hasattr(__import__("sys").stdout, "reconfigure"):
    __import__("sys").stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[2]
FOLDERS = {"Trong bep": "trong_bep", "Cho khac": "cho_khac"}
EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
LONG_SIDE = 1280
QUALITY = 90


def process(src: Path, dst: Path) -> tuple[tuple[int, int], tuple[int, int]]:
    with Image.open(src) as im:
        orig = im.size
        im = ImageOps.exif_transpose(im)  # xoay theo EXIF
        im = im.convert("RGB")  # ảnh mới không mang EXIF/GPS
        w, h = im.size
        scale = LONG_SIDE / max(w, h)
        if scale < 1:
            im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        clean = Image.new("RGB", im.size)
        clean.paste(im)  # đảm bảo không còn metadata
        dst.parent.mkdir(parents=True, exist_ok=True)
        clean.save(dst, "JPEG", quality=QUALITY, optimize=True)
        return orig, clean.size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(REPO / "data_raw" / "own"))
    ap.add_argument("--out", default=str(REPO / "data_raw" / "own_processed"))
    args = ap.parse_args()
    src_root, out_root = Path(args.src), Path(args.out)

    rows = []
    for folder, pid in FOLDERS.items():
        files = sorted(p for p in (src_root / folder).iterdir() if p.suffix.lower() in EXTS)
        for i, f in enumerate(files, 1):
            name = f"own_{pid}_{i:02d}.jpg"
            dst = out_root / pid / name
            orig, new = process(f, dst)
            rows.append([pid, f"{folder}/{f.name}", f"{pid}/{name}", orig[0], orig[1], new[0], new[1]])
            print(f"{folder}/{f.name} -> {pid}/{name}  {orig} -> {new}")

    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "mapping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["location", "original_file", "new_file", "orig_w", "orig_h", "new_w", "new_h"])
        w.writerows(rows)
    print(f"Xong {len(rows)} ảnh -> {out_root}")


if __name__ == "__main__":
    main()
