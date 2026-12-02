"""Đo test MỘT LƯỢT (Lab 18). Chỉ chạy sau khi `docs/model-freeze.md` có dòng `MODEL FROZEN`.

Hai cấu hình, mỗi cấu hình đo đúng một lần:
  --name model     weights fine-tune (models/final.pt), ngưỡng models/conf.txt, imgsz 640
  --name baseline  YOLO-World zero-shot + set_classes(["egg"]), ngưỡng models/baseline_conf.txt, imgsz 1280

Kiểm cổng trước khi chạy (vi phạm thì thoát, chưa đọc ảnh test nào):
  1. decisions.md có dòng `MODEL FROZEN`;
  2. (model) sha256 weights và conf trong conf-file đều khớp dòng đó;
  3. manifest: mọi ảnh split=test có label_status=reviewed, và số ảnh khớp thư mục ảnh test;
  4. các file đầu ra chưa tồn tại (không đo lại, không ghi đè).

Đầu ra (--out-dir, mặc định docs):
  test-metrics[-baseline].txt, test-per-image[-baseline].csv, errors/err_NN.jpg (model) hoặc errors/baseline_err_NN.jpg (baseline), tối đa 6.

Kiểm cổng không chạy gì:  python src/eval/evaluate_test.py --name model --check-only
Chạy thật:               python src/eval/evaluate_test.py --name model
                         python src/eval/evaluate_test.py --name baseline
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import aggregate, per_image, read_yolo_labels  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_ERR_IMAGES = 6


def res(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_conf(path):
    return float(Path(path).read_text().strip().split()[0])


def die(msg):
    print(f"[CỔNG] KHÔNG ĐẠT: {msg}", file=sys.stderr)
    sys.exit(2)


def check_gates(a, weights, conf_path, outputs, test_dir):
    """Thoát nếu vi phạm; trả conf. Chỉ đọc decisions.md, manifest.csv (không đọc ảnh/nhãn test) và hash weights."""
    dec = res("docs/model-freeze.md")
    if not dec.exists():
        dec = res("orchestration/decisions.md")
    frozen = [ln for ln in dec.read_text(encoding="utf-8").splitlines() if "MODEL FROZEN" in ln]
    if not frozen:
        die("decisions.md chưa có dòng `MODEL FROZEN`")
    line = frozen[-1]
    if not weights.exists():
        die(f"không có weights {weights}")
    if not conf_path.exists():
        die(f"không có file ngưỡng {conf_path}")
    conf = read_conf(conf_path)
    if a.name == "model":
        want = {s.lower() for s in re.findall(r"\b[0-9a-fA-F]{64}\b", line)}
        got = sha256(weights)
        if got not in want:
            die(f"sha256 của {weights.name} ({got[:12]}...) không có trong dòng MODEL FROZEN")
        m = re.search(r"conf\w*[^0-9\n]{0,20}(\d*\.\d+)", line, re.I)
        if not m:
            die("dòng MODEL FROZEN không ghi conf (cần dạng `conf = 0.xx`)")
        if abs(float(m.group(1)) - conf) > 1e-9:
            die(f"conf trong {a.conf_file} ({conf}) khác conf trong MODEL FROZEN ({m.group(1)})")
    if a.name == "baseline" and a.conf is not None and abs(a.conf - conf) > 1e-9:
        die(f"--conf {a.conf} khác {a.conf_file} ({conf})")

    with open(res("dataset/manifest.csv"), newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if not rows:
        die("manifest không có ảnh test")
    bad = [r["file"] for r in rows if r["label_status"] != "reviewed"]
    if bad:
        die(f"{len(bad)}/{len(rows)} ảnh test chưa `reviewed` trong manifest (vd {bad[0]})")
    n_img = sum(1 for p in test_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if n_img != len(rows):
        die(f"thư mục ảnh test có {n_img} ảnh, manifest có {len(rows)}")
    for o in outputs:
        if o.exists():
            die(f"{o} đã tồn tại (đã đo rồi). Đo lại phải có lý do trong decisions.md; báo orchestrator")
    print(f"[CỔNG] ĐẠT: MODEL FROZEN có, manifest {len(rows)} ảnh test đều reviewed, đầu ra chưa tồn tại.")
    return conf


def compute_map(model, data_yaml, split, imgsz, device, project):
    """mAP50 và mAP50-95 bằng model.val(split=...). Trả (map50, map5095)."""
    import yaml  # data.yaml dùng `path: .` nên ghi bản có đường dẫn tuyệt đối (như trainer)
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    cfg["path"] = str(Path(data_yaml).resolve().parent)
    project = Path(project); project.mkdir(parents=True, exist_ok=True)
    abs_yaml = project / "data_abs.yaml"
    abs_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    r = model.val(data=str(abs_yaml), split=split, imgsz=imgsz, conf=0.001, device=device, plots=False,
                  verbose=False, project=str(project), name=f"val_{split}", exist_ok=True)
    return float(r.box.map50), float(r.box.map)


def draw_error(img_path, pred, conf, gt, n_pred, n_gt, out_path):
    """Box dự đoán đỏ (kèm conf), nhãn xanh lá, góc trái ghi count pred / gt."""
    import cv2
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    t = max(2, round(max(h, w) / 400))
    fs = max(0.6, max(h, w) / 1400)
    for b in gt:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), t)
    for b, c in zip(pred, conf):
        x1, y1 = int(b[0]), int(b[1])
        cv2.rectangle(img, (x1, y1), (int(b[2]), int(b[3])), (0, 0, 255), t)
        cv2.putText(img, f"{c:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), max(1, t - 1))
    label = f"pred {n_pred} / gt {n_gt}  (red=pred, green=gt)"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 20), (0, 0, 0), -1)
    cv2.putText(img, label, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=["model", "baseline"], required=True)
    ap.add_argument("--weights")
    ap.add_argument("--conf-file", dest="conf_file")
    ap.add_argument("--conf", type=float, help="baseline: phải trùng conf-file (kiểm chéo)")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--check-only", action="store_true", help="chỉ kiểm cổng rồi thoát")
    a = ap.parse_args()

    base = a.name == "baseline"
    a.weights = a.weights or ("runs/weights/yolov8x-worldv2.pt" if base else "models/final.pt")
    a.conf_file = a.conf_file or ("models/baseline_conf.txt" if base else "models/conf.txt")
    a.imgsz = a.imgsz or (1280 if base else 640)
    weights, data_yaml, out = res(a.weights), res(a.data), res(a.out_dir)
    sfx = "-baseline" if base else ""
    f_txt, f_csv = out / f"test-metrics{sfx}.txt", out / f"test-per-image{sfx}.csv"
    err_dir = out / "errors"
    err_pat = "baseline_err_" if base else "err_"
    outputs = [f_txt, f_csv] + sorted(err_dir.glob(err_pat + "*.jpg"))
    test_dir = data_yaml.parent / "images" / "test"
    lab_dir = data_yaml.parent / "labels" / "test"

    conf = check_gates(a, weights, res(a.conf_file), outputs, test_dir)
    if a.check_only:
        return

    from ultralytics import YOLO, YOLOWorld
    imgs = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if base:
        model = YOLOWorld(str(weights))
        model.set_classes(["egg"])
    else:
        model = YOLO(str(weights))

    # Một lượt predict duy nhất cho số đếm / P / R / ảnh lỗi.
    data = []  # (path, pred xyxy, conf, gt xyxy)
    for i in range(0, len(imgs), 8):
        for r in model.predict([str(p) for p in imgs[i:i + 8]], conf=conf, iou=a.iou, imgsz=a.imgsz,
                               device=a.device, verbose=False):
            h, w = r.orig_shape
            p = Path(r.path)
            data.append((p, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                         read_yolo_labels(lab_dir / (p.stem + ".txt"), w, h)))
    rows = [per_image(p.name, b, c, g) for p, b, c, g in data]
    agg = aggregate(rows)

    # mAP (model.val trên split test; conf 0.001 theo chuẩn mAP, không phụ thuộc ngưỡng đếm).
    map50 = map5095 = None
    try:
        map50, map5095 = compute_map(model, data_yaml, "test", a.imgsz, a.device, ROOT / "runs" / "eval_test")
    except Exception as e:  # baseline có thể không tính được
        print(f"[CẢNH BÁO] không tính được mAP: {type(e).__name__}: {e}", file=sys.stderr)
    m50 = f"{map50:.3f}" if map50 is not None else "n/a"
    m5095 = f"{map5095:.3f}" if map5095 is not None else "n/a"

    # Ảnh lỗi: fp>0 hoặc fn>0, sắp theo |count_err| giảm dần (hoà: fp+fn giảm dần), tối đa 6.
    err_files = {}
    if True:
        bad = sorted((k for k, r in enumerate(rows) if r["fp"] > 0 or r["fn"] > 0),
                     key=lambda k: (-abs(rows[k]["count_err"]), -(rows[k]["fp"] + rows[k]["fn"]), rows[k]["image"]))
        for n, k in enumerate(bad[:MAX_ERR_IMAGES], 1):
            p, b, c, g = data[k]
            fn = f"{err_pat}{n:02d}.jpg"
            draw_error(p, b, c, g, rows[k]["n_pred"], rows[k]["n_gt"], err_dir / fn)
            err_files[rows[k]["image"]] = fn

    cfg = 'baseline zero-shot YOLO-World, prompt "egg"' if base else "model fine-tune"
    d2_acc = "đạt" if agg["exact_acc"] >= 0.8 else "chưa đạt"
    d2_mae = "đạt" if agg["mae"] <= 1.0 else "chưa đạt"
    lines = [
        f"Kết quả test: Exact-count accuracy = {agg['exact_acc']:.2f}, MAE = {agg['mae']:.2f}, "
        f"mAP50 = {m50} ({agg['n_img']} ảnh, conf = {conf:.2f})",
        f"Cấu hình: {cfg}; weights = {weights.name} (sha256 {sha256(weights)}); imgsz = {a.imgsz}; "
        f"NMS iou = {a.iou}; IoU ghép = 0.5",
        f"mAP50-95 = {m5095} (model.val split=test, conf=0.001)",
        f"Precision = {agg['precision']:.3f}, Recall = {agg['recall']:.3f}, F1 = {agg['f1']:.3f} "
        f"(TP = {agg['tp']}, FP = {agg['fp']}, FN = {agg['fn']}; tổng nhãn = {agg['n_gt']}, "
        f"tổng dự đoán = {agg['n_pred']})",
        f"Mục tiêu D2: exact-count >= 0.80 ({d2_acc}), MAE <= 1.0 ({d2_mae})",
        "",
        "image,n_gt,n_pred,tp,fp,fn,count_err",
    ] + [f"{r['image']},{r['n_gt']},{r['n_pred']},{r['tp']},{r['fp']},{r['fn']},{r['count_err']}" for r in rows]
    if err_files:
        lines += ["", "Ảnh lỗi: " + ", ".join(f"{v} <- {k}" for k, v in err_files.items())]
    print("\n".join(lines))

    out.mkdir(parents=True, exist_ok=True)
    with open(f_txt, "x", encoding="utf-8") as f:  # "x": không ghi đè
        f.write("\n".join(lines) + "\n")
    with open(f_csv, "x", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "n_gt", "n_pred", "tp", "fp", "fn", "count_err", "exact", "error_image"])
        for r in rows:
            wr.writerow([r["image"], r["n_gt"], r["n_pred"], r["tp"], r["fp"], r["fn"], r["count_err"],
                         int(r["count_err"] == 0), err_files.get(r["image"], "")])
    print(f"đã ghi: {f_txt}, {f_csv}" + (f", {len(err_files)} ảnh lỗi ở {err_dir}" if err_files else ""))


if __name__ == "__main__":
    main()
