"""Chọn ngưỡng conf cho baseline zero-shot (YOLO-World, prompt "egg") trên VAL `trong_bep`, không đụng test.

Chạy một lần với conf thấp (0.05), lọc theo từng ngưỡng 0.05..0.90 (bước 0.05) rồi ghép với nhãn đã rà
(IoU >= 0.5, greedy theo conf). Quy tắc chọn giống trainer: max exact-count accuracy; hoà -> MAE thấp hơn;
hoà -> conf cao hơn.

Chạy: python -I src/eval/select_threshold_baseline.py [--device cpu]
Ra  : docs/val-threshold-baseline.csv, models/baseline_conf.txt
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import aggregate, per_image, read_yolo_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/weights/yolov8x-worldv2.pt")
    ap.add_argument("--images", default="data_raw/own_processed/trong_bep")
    ap.add_argument("--labels", default="data_raw/own_processed/trong_bep/labels")
    ap.add_argument("--prompt", default="egg")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="docs/val-threshold-baseline.csv")
    ap.add_argument("--write-conf", default="models/baseline_conf.txt")
    a = ap.parse_args()
    res = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p

    from ultralytics import YOLOWorld

    imgs = sorted(res(a.images).glob("*.jpg"))
    assert imgs, "không có ảnh"
    model = YOLOWorld(str(res(a.weights)))
    model.set_classes([a.prompt])
    preds = []
    for p in imgs:
        r = model.predict(str(p), conf=0.05, iou=a.iou, imgsz=a.imgsz, device=a.device, verbose=False)[0]
        h, w = r.orig_shape
        gt = read_yolo_labels(res(a.labels) / (p.stem + ".txt"), w, h)
        preds.append((p.name, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), gt))
        print(f"{p.name}: {len(r.boxes)} box (conf>=0.05), gt={len(gt)}", flush=True)

    rows = []
    for t in [round(0.05 * k, 2) for k in range(1, 19)]:
        per = []
        for name, b, c, gt in preds:
            keep = c >= t
            per.append(per_image(name, b[keep], c[keep], gt))
        g = aggregate(per)
        rows.append({"conf": t, "n_img": g["n_img"], "exact_acc": round(g["exact_acc"], 4), "mae": round(g["mae"], 4),
                     "precision": round(g["precision"], 4), "recall": round(g["recall"], 4), "f1": round(g["f1"], 4),
                     "tp": g["tp"], "fp": g["fp"], "fn": g["fn"]})
    best = min(rows, key=lambda r: (-r["exact_acc"], r["mae"], -r["conf"]))
    out = res(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    cp = res(a.write_conf); cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(f"{best['conf']:.2f}\n")
    print(f"baseline conf chọn = {best['conf']} | exact={best['exact_acc']} mae={best['mae']} "
          f"P={best['precision']} R={best['recall']} F1={best['f1']}")
    print(f"bảng: {out}  conf: {cp}")


if __name__ == "__main__":
    main()
