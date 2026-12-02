"""Tải tập con Open Images V7 lớp `Egg (Food)` (/m/033cnk) thành dataset YOLO 1 lớp (0 = egg).

Chỉ dùng thư viện chuẩn. Quy định trong `decisions.md` D7:
- Annotation box: validation và test (v5), train (v6, ~2.2 GB, đọc stream, chỉ giữ dòng egg, không lưu file gốc).
- Metadata ảnh (license, tác giả, URL gốc, Rotation): file "images-with-rotation" của 2018_04 cho từng split.
- Lọc ảnh: bỏ ảnh có box IsGroupOf=1, box IsDepiction=1, hoặc Rotation khác 0 / rỗng.
  Mỗi ảnh chỉ được tính vào một lý do loại (lý do đầu tiên theo thứ tự trong `filter_split`).
- Train (split gốc train): lấy ngẫu nhiên tối đa --max-train ảnh theo --seed.
  Validation gốc → `val/`. Test gốc và train gốc đã lọc → `train/`.
- Tải ảnh từ S3 song song, retry, bỏ qua ảnh lỗi (ghi vào `_cache/download_errors.csv`).
- Ghi nhãn YOLO và `attribution.csv`.

Cache dòng đã lọc nằm ở `<out>/_cache/` để chạy lại nhanh. Chạy:
  python -I src/data/download_openimages.py --out data_raw/public/openimages_egg --max-train 1500 --seed 0 --workers 16
  Thêm --dry-run để chỉ lọc và in số liệu, không tải ảnh.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

LABEL = "/m/033cnk"
LABEL_BYTES = LABEL.encode()
REPO = Path(__file__).resolve().parents[2]
UA = "lab18-data-curator/1.0"
RETRIES = 3

ANN_URLS = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
}
ROT_URLS = {
    "validation": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
    "train": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
}
IMG_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

# split gốc -> split dùng trong dataset
DEST = {"validation": "val", "test": "train", "train": "train"}


@dataclass
class Box:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    is_group: bool
    is_depiction: bool


def open_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=120)


def replace_atomic(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def cache_annotations(cache_dir: Path, split: str) -> Path:
    """Stream file annotation, chỉ giữ dòng có LabelName = /m/033cnk. Header được giữ."""
    cache = cache_dir / f"ann_{split}_egg.csv"
    if cache.is_file():
        print(f"[ann] dùng cache {cache.name}")
        return cache
    print(f"[ann] tải stream {split} và lọc {LABEL} ...")
    tmp = cache.with_name(cache.name + ".part")
    total = kept = 0
    with open_url(ANN_URLS[split]) as resp, tmp.open("wb") as out:
        for raw in resp:
            total += 1
            if total == 1:
                out.write(raw)
                continue
            if LABEL_BYTES in raw:
                row = next(csv.reader([raw.decode("utf-8")]))
                if len(row) > 2 and row[2] == LABEL:
                    out.write(raw)
                    kept += 1
            if total % 5_000_000 == 0:
                print(f"  ... {total:,} dòng đã đọc, {kept:,} dòng egg")
    replace_atomic(tmp, cache)
    print(f"[ann] {split}: {total:,} dòng đã đọc, {kept:,} dòng egg -> {cache.name}")
    return cache


def load_boxes(path: Path) -> dict[str, list[Box]]:
    boxes: dict[str, list[Box]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            boxes[row["ImageID"]].append(
                Box(
                    xmin=float(row["XMin"]),
                    xmax=float(row["XMax"]),
                    ymin=float(row["YMin"]),
                    ymax=float(row["YMax"]),
                    is_group=row["IsGroupOf"] == "1",
                    is_depiction=row["IsDepiction"] == "1",
                )
            )
    return dict(boxes)


def cache_metadata(cache_dir: Path, split: str, image_ids: set[str]) -> Path:
    """Stream file metadata, chỉ giữ dòng có ImageID cần thiết."""
    cache = cache_dir / f"meta_{split}_egg.csv"
    if cache.is_file():
        print(f"[meta] dùng cache {cache.name}")
        return cache
    print(f"[meta] tải stream {split} (lọc {len(image_ids):,} ImageID) ...")
    tmp = cache.with_name(cache.name + ".part")
    total = kept = 0
    with open_url(ROT_URLS[split]) as resp, tmp.open("w", encoding="utf-8", newline="") as out:
        reader = csv.reader(io.TextIOWrapper(resp, encoding="utf-8", newline=""))
        header = next(reader)
        idx = header.index("ImageID")
        writer = csv.writer(out)
        writer.writerow(header)
        for row in reader:
            total += 1
            if row and row[idx] in image_ids:
                writer.writerow(row)
                kept += 1
    replace_atomic(tmp, cache)
    print(f"[meta] {split}: {total:,} dòng đã đọc, giữ {kept:,} -> {cache.name}")
    return cache


def load_meta(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["ImageID"]: row for row in csv.DictReader(f)}


def filter_split(boxes: dict[str, list[Box]], meta: dict[str, dict]) -> tuple[dict[str, dict], Counter]:
    """Trả về ảnh đạt và thống kê lý do loại (mỗi ảnh tính đúng một lý do)."""
    stats: Counter = Counter()
    kept: dict[str, dict] = {}
    for image_id, bs in boxes.items():
        m = meta.get(image_id)
        if m is None:
            stats["thiếu metadata"] += 1
            continue
        if any(b.is_group for b in bs):
            stats["có box IsGroupOf=1"] += 1
            continue
        if any(b.is_depiction for b in bs):
            stats["có box IsDepiction=1"] += 1
            continue
        rot = (m.get("Rotation") or "").strip()
        if rot == "":
            stats["Rotation rỗng"] += 1
            continue
        try:
            value = float(rot)
        except ValueError:
            stats["Rotation không đọc được"] += 1
            continue
        if value != 0:
            stats["Rotation khác 0"] += 1
            continue
        kept[image_id] = m
    stats["đạt"] = len(kept)
    return kept, stats


def yolo_lines(bs: list[Box]) -> list[str]:
    lines = []
    for b in bs:
        x1, x2 = max(0.0, min(1.0, b.xmin)), max(0.0, min(1.0, b.xmax))
        y1, y2 = max(0.0, min(1.0, b.ymin)), max(0.0, min(1.0, b.ymax))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def fetch_image(split_goc: str, image_id: str, dst: Path) -> tuple[bool, str]:
    if dst.is_file() and dst.stat().st_size > 0:
        return True, ""
    url = IMG_URL.format(split=split_goc, image_id=image_id)
    last = ""
    for attempt in range(RETRIES + 1):
        try:
            with open_url(url) as resp:
                data = resp.read()
            if not data:
                raise ValueError("nội dung rỗng")
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(data)
            replace_atomic(tmp, dst)
            return True, ""
        except Exception as exc:  # noqa: BLE001 - ghi lỗi và thử lại
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(1 + attempt)
    return False, last


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_raw/public/openimages_egg")
    ap.add_argument("--max-train", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="chỉ lọc và in số liệu, không tải ảnh")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    cache_dir = out / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Annotation và metadata
    boxes_by_split: dict[str, dict[str, list[Box]]] = {}
    for split in ("validation", "test", "train"):
        boxes_by_split[split] = load_boxes(cache_annotations(cache_dir, split))
        print(f"[ann] {split}: {len(boxes_by_split[split]):,} ảnh có egg, "
              f"{sum(len(v) for v in boxes_by_split[split].values()):,} box")

    meta_by_split: dict[str, dict[str, dict]] = {}
    for split in ("validation", "test", "train"):
        ids = set(boxes_by_split[split].keys())
        meta_by_split[split] = load_meta(cache_metadata(cache_dir, split, ids))

    # 2. Lọc
    kept_by_split: dict[str, dict[str, dict]] = {}
    filter_stats: dict[str, Counter] = {}
    for split in ("validation", "test", "train"):
        kept, stats = filter_split(boxes_by_split[split], meta_by_split[split])
        kept_by_split[split] = kept
        filter_stats[split] = stats
        print(f"[lọc] {split}: " + ", ".join(f"{k}={v:,}" for k, v in stats.items()))

    # Train gốc: lấy ngẫu nhiên tối đa --max-train
    train_ids = sorted(kept_by_split["train"].keys())
    rng = random.Random(args.seed)
    chosen = rng.sample(train_ids, min(args.max_train, len(train_ids)))
    capped = len(train_ids) - len(chosen)
    print(f"[chọn] train gốc đạt {len(train_ids):,}, lấy {len(chosen):,} (seed={args.seed}), bỏ do giới hạn {capped:,}")

    plan: list[tuple[str, str, str]] = []  # (split_goc, image_id, split_dung)
    for image_id in kept_by_split["validation"]:
        plan.append(("validation", image_id, "val"))
    for image_id in kept_by_split["test"]:
        plan.append(("test", image_id, "train"))
    for image_id in chosen:
        plan.append(("train", image_id, "train"))
    all_ids = [p[1] for p in plan]
    if len(set(all_ids)) != len(all_ids):
        raise SystemExit("ImageID trùng giữa các split gốc")
    print(f"[kế hoạch] val={sum(1 for p in plan if p[2] == 'val'):,} "
          f"train={sum(1 for p in plan if p[2] == 'train'):,} (tổng {len(plan):,} ảnh)")
    if args.dry_run:
        return

    # 3. Tải ảnh song song
    for split_dung in ("train", "val"):
        (out / split_dung / "images").mkdir(parents=True, exist_ok=True)
        (out / split_dung / "labels").mkdir(parents=True, exist_ok=True)

    def job(item: tuple[str, str, str]):
        split_goc, image_id, split_dung = item
        dst = out / split_dung / "images" / f"{image_id}.jpg"
        ok, err = fetch_image(split_goc, image_id, dst)
        return item, ok, err

    ok_items: list[tuple[str, str, str]] = []
    errors: list[tuple[str, str, str, str]] = []
    done = 0
    print(f"[tải] {len(plan):,} ảnh, {args.workers} luồng ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, item) for item in plan]
        for fut in as_completed(futures):
            item, ok, err = fut.result()
            done += 1
            if ok:
                ok_items.append(item)
            else:
                errors.append((item[1], item[0], DEST[item[0]], err))
            if done % 200 == 0:
                print(f"  ... {done:,}/{len(plan):,} (lỗi {len(errors):,})")

    # Ghi nhãn và attribution cho ảnh tải được
    ok_items.sort(key=lambda t: (t[2], t[1]))
    attr_rows = []
    box_total: Counter = Counter()
    for split_goc, image_id, split_dung in ok_items:
        meta = meta_by_split[split_goc][image_id]
        bs = boxes_by_split[split_goc][image_id]
        lines = yolo_lines(bs)
        (out / split_dung / "labels" / f"{image_id}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        box_total[split_dung] += len(lines)
        attr_rows.append({
            "ImageID": image_id,
            "split_gốc": split_goc,
            "split_dùng": split_dung,
            "OriginalURL": meta.get("OriginalURL", ""),
            "License": meta.get("License", ""),
            "Author": meta.get("Author", ""),
            "số box": len(lines),
        })

    # Xoá file cũ không còn trong kế hoạch (khi chạy lại với tham số khác)
    keep = {(d, i) for _, i, d in ok_items}
    for split_dung in ("train", "val"):
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            for p in (out / split_dung / sub).glob(f"*{ext}"):
                if (split_dung, p.stem) not in keep:
                    p.unlink()

    attr_path = out / "attribution.csv"
    with attr_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(attr_rows[0].keys()) if attr_rows else [
            "ImageID", "split_gốc", "split_dùng", "OriginalURL", "License", "Author", "số box"])
        writer.writeheader()
        writer.writerows(attr_rows)

    err_path = cache_dir / "download_errors.csv"
    with err_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageID", "split_gốc", "split_dùng", "lỗi"])
        for image_id, split_goc, split_dung, err in errors:
            writer.writerow([image_id, split_goc, split_dung, err])

    n_val = sum(1 for r in attr_rows if r["split_dùng"] == "val")
    n_train = sum(1 for r in attr_rows if r["split_dùng"] == "train")
    print(f"[xong] val: {n_val:,} ảnh, {box_total['val']:,} box | train: {n_train:,} ảnh, {box_total['train']:,} box")
    print(f"[xong] lỗi tải: {len(errors):,} (xem {err_path.name}); attribution: {attr_path.name}")


if __name__ == "__main__":
    main()
