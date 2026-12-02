"""Chon nguong conf tren VAL (khong dung test).

Predict 1 lan tren dataset/images/val voi conf thap (0.05), loc theo tung nguong 0.10..0.90,
ghep voi nhan theo IoU>=0.5 (greedy theo conf). Tinh tren 2 tap: trong_bep (own_trong_bep_*) va all_val:
exact-count accuracy, MAE so dem, precision, recall.
Chon: max exact-acc trong_bep -> MAE trong_bep thap hon -> MAE all_val thap hon.

Chay: python src/train/select_threshold.py --weights models/final.pt --data dataset/data.yaml \
        --out docs/val-threshold.csv --write-conf models/conf.txt
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou_matrix(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def read_gt(label_path, w, h):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes).reshape(-1, 4)


def match_tp(pred, conf, gt):
    """Greedy theo conf giam dan; moi pred ghep GT chua dung co IoU lon nhat >= 0.5."""
    if len(pred) == 0 or len(gt) == 0:
        return 0
    iou = iou_matrix(pred, gt)
    used, tp = set(), 0
    for i in np.argsort(-conf):
        cand = [(iou[i, j], j) for j in range(len(gt)) if j not in used and iou[i, j] >= 0.5]
        if cand:
            used.add(max(cand)[1]); tp += 1
    return tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/final.pt")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--out", default="docs/val-threshold.csv")
    ap.add_argument("--write-conf", default="models/conf.txt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()

    from ultralytics import YOLO

    res = lambda p: (ROOT / p) if not Path(p).is_absolute() else Path(p)
    data_dir = res(a.data).parent
    img_dir, lab_dir = data_dir / "images" / "val", data_dir / "labels" / "val"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    assert imgs, f"khong co anh o {img_dir}"

    model = YOLO(str(res(a.weights)))
    preds = []  # (name, boxes, conf, gt)
    for i in range(0, len(imgs), 32):
        for r in model.predict([str(p) for p in imgs[i:i + 32]], conf=0.05, iou=a.iou, imgsz=a.imgsz,
                               device=0, verbose=False, stream=False):
            h, w = r.orig_shape
            name = Path(r.path).name
            gt = read_gt(lab_dir / (Path(name).stem + ".txt"), w, h)
            preds.append((name, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), gt))

    thr_list = [round(0.10 + 0.05 * k, 2) for k in range(17)]
    sets = {"trong_bep": lambda n: n.startswith("own_trong_bep_"), "all_val": lambda n: True}
    rows = []
    for t in thr_list:
        row = {"conf": t}
        for sname, sel in sets.items():
            n = ex = tp = np_ = ng = 0; ae = 0.0
            for name, b, c, gt in preds:
                if not sel(name):
                    continue
                keep = c >= t
                pb, pc = b[keep], c[keep]
                n += 1; ex += int(len(pb) == len(gt)); ae += abs(len(pb) - len(gt))
                tp += match_tp(pb, pc, gt); np_ += len(pb); ng += len(gt)
            row.update({f"{sname}_n_img": n, f"{sname}_exact_acc": round(ex / n, 4), f"{sname}_mae": round(ae / n, 4),
                        f"{sname}_precision": round(tp / np_, 4) if np_ else 0.0,
                        f"{sname}_recall": round(tp / ng, 4) if ng else 0.0})
        rows.append(row)

    best = min(rows, key=lambda r: (-r["trong_bep_exact_acc"], r["trong_bep_mae"], r["all_val_mae"]))
    out = res(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
    cp = res(a.write_conf); cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(f"{best['conf']}\n")
    print(f"conf chon = {best['conf']} | trong_bep: exact={best['trong_bep_exact_acc']} mae={best['trong_bep_mae']} "
          f"P={best['trong_bep_precision']} R={best['trong_bep_recall']} | all_val: exact={best['all_val_exact_acc']} "
          f"mae={best['all_val_mae']} P={best['all_val_precision']} R={best['all_val_recall']}")
    print(f"bang: {out}  conf: {cp}")


if __name__ == "__main__":
    main()
