"""Gộp các nguồn thành dataset/ YOLO một lớp `egg` (theo D7, D8).

Nguồn -> split:
  Roboflow nust-81sjs__egg_detection_counting__v1   train->train, valid->val, test->BỎ
  Roboflow team-celerity__egg-number-detection__v1  train->train, valid->val
  Open Images data_raw/public/openimages_egg        train->train, val->val   (chỉ ảnh keep_final=1 trong orchestrator_review.csv, D10)
  Ảnh iPad data_raw/own_processed                   trong_bep->val, cho_khac->test

Vì sao bỏ split test của nust: giữ đơn giản, test cuối chỉ gồm ảnh của user (11 ảnh cho_khac) để
phản ánh đúng domain dùng thật; ảnh công khai chỉ để train/chọn ngưỡng.

Quy tắc:
  - mọi lớp tên `egg` (không phân biệt hoa thường) -> 0; box lớp khác bị bỏ;
  - bỏ ảnh trùng md5; khi trùng, giữ ảnh ở split ưu tiên cao hơn (test > val > train) -> train không bao giờ giữ bản của val/test;
  - ảnh augment của Roboflow (`<tên>_jpg.rf.<hash>`) cùng một ảnh gốc gọi là một "group"; group phải nằm đúng một split;
  - ảnh của user: mỗi chỗ chụp (location) nằm đúng một split.
  - Không augmentation ở chặng này.

Đầu ra (trong --out, mặc định dataset/): images|labels/{train,val,test}, data.yaml, manifest.csv, splits.csv.
label_status của ảnh user lấy từ data_raw/own_processed/review_status.csv (do roboflow_review.py pull ghi);
chưa có -> draft. Ảnh công khai -> public.

Chạy: python -I src/data/build_dataset.py [--seed 0] [--out dataset]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PUBLIC = REPO / "data_raw" / "public"
OWN = REPO / "data_raw" / "own_processed"
SPLITS = ("train", "val", "test")
PRIORITY = {"test": 0, "val": 1, "train": 2}  # nhỏ hơn = ưu tiên giữ
IMG_EXT = {".jpg", ".jpeg", ".png"}

# (short, thư mục nguồn, {split_nguồn: split_đích}, tên thư mục ảnh/nhãn trong split, kiểu)
ROBOFLOW = [
    ("nust", "nust-81sjs__egg_detection_counting__v1", {"train": "train", "valid": "val"}),  # test bỏ
    ("team", "team-celerity__egg-number-detection__v1", {"train": "train", "valid": "val"}),
]
OPENIMAGES = ("oi", "openimages_egg", {"train": "train", "val": "val"})
OWN_SPLIT = {"trong_bep": "val", "cho_khac": "test"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def yaml_names(path: Path) -> list[str]:
    """Đọc `names: [...]` hoặc `names: {0: x}` từ data.yaml của Roboflow (không cần PyYAML)."""
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.M)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    m = re.search(r"^names:\s*\{(.*?)\}", text, re.M)
    if m:
        pairs = [p.split(":", 1) for p in m.group(1).split(",") if ":" in p]
        return [v.strip().strip("'\"") for _, v in sorted(pairs, key=lambda kv: int(kv[0]))]
    return []


def remap_labels(label_path: Path, egg_ids: set[int]) -> list[str]:
    out = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5 and int(float(p[0])) in egg_ids:
                out.append("0 " + " ".join(p[1:5]))  # chỉ box; bỏ polygon nếu có
    return out


def group_of(stem: str) -> str:
    """Ảnh augment Roboflow `<gốc>_jpg.rf.<hash>` -> `<gốc>`; ảnh khác -> chính nó."""
    m = re.match(r"(.+?)_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+$", stem, re.I)
    return m.group(1) if m else stem


def collect() -> list[dict]:
    items: list[dict] = []

    def add(src_img: Path, label: Path, egg_ids: set[int], source: str, location: str, split: str,
            group: str, status: str, prefix: str) -> None:
        items.append({"img": src_img, "label": label, "egg_ids": egg_ids, "source": source, "location": location,
                      "split": split, "group": f"{source}:{group}", "status": status,
                      "name": f"{prefix}_{src_img.name}"})

    for short, folder, mapping in ROBOFLOW:
        root = PUBLIC / folder
        if not root.is_dir():
            print(f"CẢNH BÁO: thiếu nguồn {folder}")
            continue
        names = yaml_names(root / "data.yaml")
        egg_ids = {i for i, n in enumerate(names) if n.lower() == "egg"} or {0}
        for src_split, dst in mapping.items():
            for img in sorted((root / src_split / "images").glob("*")):
                if img.suffix.lower() in IMG_EXT:
                    add(img, root / src_split / "labels" / (img.stem + ".txt"), egg_ids, short, folder, dst,
                        group_of(img.stem), "public", short)

    short, folder, mapping = OPENIMAGES
    root = PUBLIC / folder
    if not any((root / s / "images").is_dir() for s in mapping):
        print("CẢNH BÁO: chưa có Open Images (data_raw/public/openimages_egg/{train,val}); bỏ qua nguồn này.")
    else:
        # D9 + D10: chỉ giữ ảnh orchestrator đã duyệt (keep_final=1) trong orchestrator_review.csv
        review = root / "orchestrator_review.csv"
        if not review.exists():
            raise SystemExit(f"Thiếu {review} (D10): không dùng Open Images khi chưa có danh sách duyệt.")
        with open(review, encoding="utf-8") as fh:
            keep = {Path(r["file"]).name for r in csv.DictReader(fh) if r["keep_final"] == "1"}
        print(f"Open Images: giữ {len(keep)} ảnh theo orchestrator_review.csv")
        for src_split, dst in mapping.items():
            d = root / src_split / "images"
            if not d.is_dir():
                print(f"CẢNH BÁO: thiếu Open Images {src_split}")
                continue
            for img in sorted(d.glob("*")):
                if img.suffix.lower() in IMG_EXT and img.name in keep:
                    add(img, root / src_split / "labels" / (img.stem + ".txt"), {0}, short, folder, dst,
                        img.stem, "public", short)

    status = {}
    sp = OWN / "review_status.csv"
    if sp.exists():
        with open(sp, encoding="utf-8") as fh:
            status = {r["file"]: r["status"] for r in csv.DictReader(fh)}
    for loc, dst in OWN_SPLIT.items():
        imgs = sorted((OWN / loc).glob("own_*.jpg"))
        if not imgs:
            print(f"CẢNH BÁO: chưa có ảnh của user ở {OWN / loc}")
        for img in imgs:
            add(img, OWN / loc / "labels" / (img.stem + ".txt"), {0}, "own", loc, dst, img.stem,
                status.get(img.name, "draft"), "")
            items[-1]["name"] = img.name  # đã có tiền tố own_
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "dataset"))
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(args.seed)

    items = collect()
    if not items:
        sys.exit("Không có dữ liệu nào để gộp.")

    # Bỏ trùng md5: duyệt theo ưu tiên split (test > val > train); trong cùng split, thứ tự xáo theo seed.
    items.sort(key=lambda it: (PRIORITY[it["split"]], str(it["img"])))
    for sp in SPLITS:
        idx = [i for i, it in enumerate(items) if it["split"] == sp]
        shuffled = [items[i] for i in idx]
        rng.shuffle(shuffled)
        for i, it in zip(idx, shuffled):
            items[i] = it
    seen: dict[str, dict] = {}
    kept, dropped = [], []
    for it in items:
        it["md5"] = md5(it["img"])
        if it["md5"] in seen:
            dropped.append((it, seen[it["md5"]]))
        else:
            seen[it["md5"]] = it
            kept.append(it)
    kept.sort(key=lambda it: (SPLITS.index(it["split"]), it["name"]))
    names = [it["name"] for it in kept]
    assert len(names) == len(set(names)), "trùng tên file trong dataset"

    # Kiểm tra
    problems = []
    group_splits: dict[str, set] = {}
    loc_splits: dict[str, set] = {}
    for it in kept:
        group_splits.setdefault(it["group"], set()).add(it["split"])
        if it["source"] == "own":
            loc_splits.setdefault(it["location"], set()).add(it["split"])
    problems += [f"group {g} nằm ở {sorted(s)}" for g, s in group_splits.items() if len(s) > 1]
    problems += [f"chỗ chụp {g} nằm ở {sorted(s)}" for g, s in loc_splits.items() if len(s) > 1]
    md5_splits: dict[str, set] = {}
    for it in kept:
        md5_splits.setdefault(it["md5"], set()).add(it["split"])
    problems += [f"md5 {h} ở {sorted(s)}" for h, s in md5_splits.items() if len(s) > 1]
    if problems:
        print("KIỂM TRA THẤT BẠI:")
        for p in problems[:50]:
            print("  -", p)
        sys.exit(1)

    # Ghi dataset
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for sp in SPLITS:
            (out / sub / sp).mkdir(parents=True, exist_ok=True)
    rows = []
    for it in kept:
        sp = it["split"]
        shutil.copy2(it["img"], out / "images" / sp / it["name"])
        lines = remap_labels(it["label"], it["egg_ids"])
        (out / "labels" / sp / (Path(it["name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"file": it["name"], "source": it["source"], "location": it["location"], "split": sp,
                     "n_boxes": len(lines), "label_status": it["status"], "group": it["group"], "md5": it["md5"]})
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: egg\n",
                                   encoding="utf-8")
    for fname, cols in (("manifest.csv", ["file", "source", "location", "split", "n_boxes", "label_status"]),
                        ("splits.csv", ["file", "split", "source", "location", "group", "md5"])):
        with open(out / fname, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    # Tóm tắt
    print(f"seed={args.seed} out={out}")
    print(f"Bỏ {len(dropped)} ảnh trùng md5 (giữ bản ở split ưu tiên cao hơn)")
    for sp in SPLITS:
        r = [x for x in rows if x["split"] == sp]
        by_src: dict[str, int] = {}
        for x in r:
            by_src[x["source"]] = by_src.get(x["source"], 0) + 1
        print(f"{sp:5} ảnh={len(r):5} box={sum(x['n_boxes'] for x in r):6} theo nguồn={by_src}")
    own_status = {}
    for x in rows:
        if x["source"] == "own":
            own_status[x["label_status"]] = own_status.get(x["label_status"], 0) + 1
    print(f"Ảnh user theo label_status: {own_status}")
    if own_status.get("draft"):
        print("CẢNH BÁO: còn ảnh user ở trạng thái draft (chưa rà); cổng chặng 3 cần nhãn test = reviewed.")
    print("Kiểm tra: không group/chỗ chụp/md5 nào ở hai split -> ĐẠT")


if __name__ == "__main__":
    main()
