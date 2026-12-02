"""Hàm đo dùng chung cho đánh giá số đếm trứng (không phụ thuộc ultralytics).

- đọc nhãn YOLO (class cx cy w h, chuẩn hoá) -> xyxy pixel;
- ghép dự đoán với nhãn greedy theo conf giảm dần, IoU >= 0.5, mỗi nhãn dùng một lần;
- thống kê từng ảnh (n_gt, n_pred, tp, fp, fn, count_err) và tổng hợp
  (exact-count accuracy, MAE, precision, recall, F1).

Ghi chú: logic ghép khớp với `src/train/select_threshold.py` của trainer (cùng quy tắc greedy,
cùng IoU 0.5); file đó chưa import từ đây vì đang được trainer dùng, có thể đổi sau.
"""
from pathlib import Path

import numpy as np

IOU_THR = 0.5


def iou_matrix(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def read_yolo_labels(label_path, w, h):
    """Đọc file nhãn YOLO -> mảng (N,4) xyxy pixel. File không có hoặc rỗng -> mảng rỗng."""
    boxes = []
    p = Path(label_path)
    if p.exists():
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(v) for v in t[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def match_greedy(pred, conf, gt, iou_thr=IOU_THR):
    """Ghép greedy theo conf giảm dần; mỗi dự đoán lấy nhãn chưa dùng có IoU lớn nhất >= iou_thr.

    Trả (pairs, unmatched_pred, unmatched_gt): pairs = [(i_pred, j_gt, iou)], hai danh sách còn lại là chỉ số.
    """
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    conf = np.asarray(conf, dtype=float).reshape(-1)
    pairs, used = [], set()
    if len(pred) and len(gt):
        iou = iou_matrix(pred, gt)
        for i in np.argsort(-conf, kind="stable"):
            cand = [(iou[i, j], j) for j in range(len(gt)) if j not in used and iou[i, j] >= iou_thr]
            if cand:
                v, j = max(cand)
                used.add(j); pairs.append((int(i), int(j), float(v)))
    mp = {p[0] for p in pairs}
    return pairs, [i for i in range(len(pred)) if i not in mp], [j for j in range(len(gt)) if j not in used]


def per_image(name, pred, conf, gt, iou_thr=IOU_THR):
    """Thống kê một ảnh. count_err = n_pred - n_gt (dương: đếm thừa)."""
    pairs, up, ug = match_greedy(pred, conf, gt, iou_thr)
    n_pred, n_gt = len(np.asarray(pred).reshape(-1, 4)), len(np.asarray(gt).reshape(-1, 4))
    tp = len(pairs)
    return {"image": name, "n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": n_pred - tp, "fn": n_gt - tp,
            "count_err": n_pred - n_gt}


def aggregate(rows):
    """Tổng hợp từ danh sách dict của per_image. Precision/recall tính theo tổng box (micro)."""
    n = len(rows)
    if n == 0:
        raise ValueError("không có ảnh nào")
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"n_img": n,
            "exact_acc": sum(r["count_err"] == 0 for r in rows) / n,
            "mae": sum(abs(r["count_err"]) for r in rows) / n,
            "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "n_gt": sum(r["n_gt"] for r in rows), "n_pred": sum(r["n_pred"] for r in rows)}
