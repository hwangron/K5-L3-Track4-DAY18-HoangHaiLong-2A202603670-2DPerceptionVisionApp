"""Nhãn nháp bằng YOLO-World zero-shot (prompt "egg") cho 20 ảnh của user + vẽ ảnh soát nhãn.

Đầu vào : data_raw/own_processed/<id>/own_<id>_<NN>.jpg
Đầu ra  : data_raw/own_processed/<id>/labels/*.txt   (YOLO, lớp 0 = egg, có thể rỗng)
          data_raw/own_processed/autolabel_log.csv    (mỗi box: ảnh, conf, xyxy; dùng để chọn ngưỡng trên val)
          data_raw/own_processed/autolabel_params.json (model, prompt, conf, iou, imgsz)
          docs/label-review/{val,test}/*.jpg          (box đánh số, số box ở góc ảnh)

trong_bep -> val, cho_khac -> test (D8). Ngưỡng conf chỉ được chọn bằng cách nhìn ảnh trong_bep (val).

Chạy:
  python -I src/data/autolabel.py --conf 0.05 --log-only      # xem phân bố conf, không ghi nhãn
  python -I src/data/autolabel.py --conf 0.25                 # ghi nhãn + vẽ ảnh soát
  python -I src/data/autolabel.py --draw-only                 # chỉ vẽ lại từ nhãn hiện có (sau khi pull từ Roboflow)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data_raw" / "own_processed"
REVIEW = REPO / "docs" / "label-review"
WEIGHTS = REPO / "runs" / "weights"
SPLIT = {"trong_bep": "val", "cho_khac": "test"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def list_images(pid: str) -> list[Path]:
    return sorted((PROC / pid).glob("own_*.jpg"))


def read_labels(path: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(x) for x in p[1:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def draw_review() -> dict[str, int]:
    """Vẽ box đánh số từ nhãn hiện có lên toàn bộ ảnh. Trả về {tên ảnh: số box}."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("arial.ttf", 22)
        big = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = big = ImageFont.load_default()
    counts: dict[str, int] = {}
    for pid, split in SPLIT.items():
        out = REVIEW / split
        out.mkdir(parents=True, exist_ok=True)
        for img_path in list_images(pid):
            im = Image.open(img_path).convert("RGB")
            w, h = im.size
            boxes = read_labels(PROC / pid / "labels" / (img_path.stem + ".txt"), w, h)
            d = ImageDraw.Draw(im)
            for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
                d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
                d.rectangle([x1, y1, x1 + 14 + 12 * len(str(i)), y1 + 26], fill=(255, 40, 40))
                d.text((x1 + 4, y1 + 1), str(i), fill="white", font=font)
            d.rectangle([0, 0, 360, 46], fill=(0, 0, 0))
            d.text((8, 4), f"{img_path.stem[4:]}: {len(boxes)} box", fill=(255, 255, 0), font=big)
            im.save(out / img_path.name, quality=88)
            counts[img_path.name] = len(boxes)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8x-worldv2.pt")
    ap.add_argument("--prompt", default="egg")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--locations", nargs="+", default=list(SPLIT), help="mặc định cả hai; khi chọn ngưỡng chỉ dùng trong_bep")
    ap.add_argument("--log-only", action="store_true", help="chỉ ghi autolabel_log.csv, không ghi nhãn")
    ap.add_argument("--draw-only", action="store_true", help="chỉ vẽ ảnh soát từ nhãn hiện có")
    args = ap.parse_args()

    if args.draw_only:
        counts = draw_review()
        print(f"Đã vẽ {len(counts)} ảnh vào {REVIEW}")
        return

    from ultralytics import YOLOWorld

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    wpath = WEIGHTS / args.model
    model = YOLOWorld(str(wpath))
    model.set_classes([args.prompt])

    log_rows = []
    for pid in args.locations:
        lab_dir = PROC / pid / "labels"
        if not args.log_only:
            lab_dir.mkdir(parents=True, exist_ok=True)
        for img_path in list_images(pid):
            res = model.predict(str(img_path), conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                device=args.device, verbose=False)[0]
            b = res.boxes
            lines = []
            for xywhn, c, xyxy in zip(b.xywhn.tolist(), b.conf.tolist(), b.xyxy.tolist()):
                lines.append("0 " + " ".join(f"{v:.6f}" for v in xywhn))
                log_rows.append([pid, img_path.name, f"{c:.4f}", *[f"{v:.1f}" for v in xyxy]])
            if not args.log_only:
                (lab_dir / (img_path.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            print(f"{pid}/{img_path.name}: {len(lines)} box")

    with open(PROC / "autolabel_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["location", "file", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(log_rows)
    if not args.log_only:
        params = {"model": args.model, "prompt": args.prompt, "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz}
        (PROC / "autolabel_params.json").write_text(json.dumps(params, indent=2))
        draw_review()
        print(f"Đã ghi nhãn nháp + ảnh soát ({REVIEW})")


if __name__ == "__main__":
    main()
