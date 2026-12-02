"""Thống kê dataset YOLO đã tải trong data_raw/public/ (chỉ thư viện chuẩn).

Đếm thật từ file: ảnh, nhãn, box, box/ảnh, lớp gốc, ảnh nhãn rỗng, ảnh augment (tên có `.rf.`),
ảnh trùng nội dung (md5) và ảnh thiếu nhãn. Chạy lại:
  python -I src/data/stats_public.py [--root data_raw/public]
Script chỉ đọc file dữ liệu, không thực thi gì trong đó.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "val", "test")


def read_names(yaml_path: Path) -> dict[int, str]:
    """Đọc `names:` từ data.yaml (dạng list hoặc dict) mà không cần PyYAML."""
    if not yaml_path.is_file():
        return {}
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.M)
    if m:
        items = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        return dict(enumerate(items))
    names = {}
    in_block = False
    for line in text.splitlines():
        if re.match(r"^names:\s*$", line):
            in_block = True
            continue
        if in_block:
            mm = re.match(r"^\s*-\s*(.+)$", line) or re.match(r"^\s*(\d+):\s*(.+)$", line)
            if not mm:
                if line.strip() and not line.startswith(" "):
                    break
                continue
            if len(mm.groups()) == 2:
                names[int(mm.group(1))] = mm.group(2).strip().strip("'\"")
            else:
                names[len(names)] = mm.group(1).strip().strip("'\"")
    return names


def find_split_dir(ds: Path, split: str) -> Path | None:
    for cand in (ds / split, ds / ("valid" if split == "valid" else split)):
        if (cand / "images").is_dir():
            return cand
    return None


def stats_for_dataset(ds: Path) -> dict:
    names = read_names(ds / "data.yaml")
    result = {"name": ds.name, "names": names, "splits": {}, "total": Counter()}
    all_box_counts: list[int] = []
    class_hist: Counter = Counter()
    md5s: Counter = Counter()
    split_sources: dict[str, set] = {}
    for split in SPLITS:
        sd = find_split_dir(ds, split)
        if sd is None:
            continue
        imgs = sorted(p for p in (sd / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        box_counts = []
        empty = 0
        missing_label = 0
        aug = 0
        split_hist: Counter = Counter()
        sources = set()
        for img in imgs:
            if ".rf." in img.name:
                aug += 1
            sources.add(img.name.split(".rf.")[0])
            split_sources.setdefault(split, set()).add(img.name.split(".rf.")[0])
            md5s[hashlib.md5(img.read_bytes()).hexdigest()] += 1
            lbl = sd / "labels" / (img.stem + ".txt")
            if not lbl.is_file():
                missing_label += 1
                box_counts.append(0)
                continue
            rows = [ln.split() for ln in lbl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            boxes = [r for r in rows if len(r) >= 5]
            if not boxes:
                empty += 1
            for r in boxes:
                split_hist[int(float(r[0]))] += 1
            box_counts.append(len(boxes))
        n_boxes = sum(box_counts)
        result["splits"][split] = {
            "images": len(imgs),
            "labels": len(list((sd / "labels").glob("*.txt"))) if (sd / "labels").is_dir() else 0,
            "boxes": n_boxes,
            "empty_labels": empty,
            "missing_labels": missing_label,
            "rf_augmented_names": aug,
            "source_images": len(sources),
            "box_min": min(box_counts) if box_counts else 0,
            "box_mean": round(mean(box_counts), 2) if box_counts else 0,
            "box_max": max(box_counts) if box_counts else 0,
            "class_hist": dict(split_hist),
        }
        all_box_counts += box_counts
        class_hist += split_hist
        result["total"]["images"] += len(imgs)
        result["total"]["boxes"] += n_boxes
    result["total"]["empty_labels"] = sum(s["empty_labels"] for s in result["splits"].values())
    result["total"]["missing_labels"] = sum(s["missing_labels"] for s in result["splits"].values())
    result["total"]["rf_augmented_names"] = sum(s["rf_augmented_names"] for s in result["splits"].values())
    result["total"]["duplicate_md5_extra"] = sum(c - 1 for c in md5s.values() if c > 1)
    all_src = [x for v in split_sources.values() for x in v]
    result["total"]["source_images"] = len(set(all_src))
    result["total"]["source_in_multi_split"] = len(all_src) - len(set(all_src))
    result["class_hist"] = dict(class_hist)
    result["box_min"] = min(all_box_counts) if all_box_counts else 0
    result["box_mean"] = round(mean(all_box_counts), 2) if all_box_counts else 0
    result["box_max"] = max(all_box_counts) if all_box_counts else 0
    result["licenses"] = license_hist(ds)
    return result


def license_hist(ds: Path) -> dict[str, int] | None:
    """Phân bố license theo ảnh, đọc từ attribution.csv (Open Images) nếu có."""
    path = ds / "attribution.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        return dict(Counter(r["License"] or "(trống)" for r in csv.DictReader(f)))


def print_report(res: dict) -> None:
    print(f"## {res['name']}")
    print(f"names: {res['names']}")
    print(f"class_hist (tổng): {res['class_hist']}")
    if res.get("licenses") is not None:
        print(f"license (theo ảnh, attribution.csv): {res['licenses']}")
    print(f"box/ảnh (toàn bộ): min={res['box_min']} mean={res['box_mean']} max={res['box_max']}")
    t = res["total"]
    print(f"tổng: images={t['images']} boxes={t['boxes']} empty_labels={t['empty_labels']} "
          f"missing_labels={t['missing_labels']} rf_augmented_names={t['rf_augmented_names']} "
          f"duplicate_md5_extra={t['duplicate_md5_extra']} source_images={t['source_images']} "
          f"source_in_multi_split={t['source_in_multi_split']}")
    for split, s in res["splits"].items():
        print(f"  {split}: images={s['images']} labels={s['labels']} boxes={s['boxes']} "
              f"empty={s['empty_labels']} missing={s['missing_labels']} rf={s['rf_augmented_names']} "
              f"source={s['source_images']} box/ảnh min={s['box_min']} mean={s['box_mean']} max={s['box_max']} class_hist={s['class_hist']}")
    print()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "data_raw" / "public"))
    args = ap.parse_args()
    root = Path(args.root)
    for ds in sorted(p for p in root.iterdir() if p.is_dir()):
        print_report(stats_for_dataset(ds))


if __name__ == "__main__":
    main()
