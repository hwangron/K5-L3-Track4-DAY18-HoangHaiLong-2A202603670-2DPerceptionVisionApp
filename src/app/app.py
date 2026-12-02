"""App Gradio đếm trứng và cảnh báo thiếu.

Chạy từ gốc repo:  python src/app/app.py
Trên HF Space: app.py, logic.py, final.pt, conf.txt, examples/ nằm cùng thư mục.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # để `import logic` chạy cả ở repo lẫn ở Space

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from logic import DU, StableAlert, count_eggs, tray_status  # noqa: E402

try:  # Hugging Face ZeroGPU bắt buộc có ít nhất một hàm @spaces.GPU lúc khởi động
    import spaces  # type: ignore

    @spaces.GPU(duration=10)
    def _zerogpu_probe() -> bool:
        return True
except ImportError:
    pass

REPO = HERE.parents[1] if HERE.parent.name == "src" else HERE
DEFAULT_TARGET = 30
N_STABLE = 5
FALLBACK_CONF = 0.25


def find_weights() -> Path:
    cands = []
    if os.environ.get("EGG_WEIGHTS"):
        cands.append(Path(os.environ["EGG_WEIGHTS"]))
    cands += [REPO / "models" / "final.pt", HERE / "final.pt"]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError("Không thấy weights. Đặt EGG_WEIGHTS, models/final.pt hoặc final.pt cạnh app.py. Đã thử: "
                            + ", ".join(str(c) for c in cands))


def load_conf() -> tuple[float, str | None]:
    """Đọc ngưỡng từ conf.txt; trả về (ngưỡng, cảnh báo nếu phải dùng giá trị dự phòng)."""
    for p in (REPO / "models" / "conf.txt", HERE / "conf.txt"):
        if p.is_file():
            m = re.search(r"\d*\.?\d+", p.read_text(encoding="utf-8-sig"))
            if m:
                return float(m.group()), None
    return FALLBACK_CONF, f"Không thấy conf.txt, dùng ngưỡng dự phòng {FALLBACK_CONF}."


WEIGHTS = find_weights()
CONF, CONF_WARNING = load_conf()
if CONF_WARNING:
    print("CẢNH BÁO:", CONF_WARNING)
MODEL = YOLO(str(WEIGHTS))
# Để trống thì Ultralytics tự chọn. Trên HF Space chạy CPU: model 20 MB đủ nhanh, không phải chờ hàng đợi ZeroGPU.
DEVICE = os.environ.get("EGG_DEVICE") or ("cpu" if os.environ.get("SPACE_ID") else None)
print(f"Weights: {WEIGHTS.name} | ngưỡng: {CONF}")

GREEN, RED = (46, 160, 67), (220, 53, 69)  # RGB


def detect(img: np.ndarray, target: int, conf: float = CONF):
    """img RGB -> (ảnh vẽ box RGB, số trứng, trạng thái, số thiếu)."""
    kw = {"device": DEVICE} if DEVICE else {}
    res = MODEL.predict(img, conf=min(conf, 0.99), verbose=False, **kw)[0]
    boxes = res.boxes
    xyxy = boxes.xyxy.cpu().numpy() if boxes is not None and len(boxes) else np.zeros((0, 4))
    confs = boxes.conf.cpu().numpy() if boxes is not None and len(boxes) else np.zeros(0)
    keep = [i for i, c in enumerate(confs) if c >= conf]
    n = count_eggs([confs[i] for i in keep], conf)
    status, missing = tray_status(n, target)
    color = GREEN if status == DU else RED
    out = np.ascontiguousarray(img).copy()
    scale = max(out.shape[:2]) / 800
    th = max(1, round(2 * scale))
    for k, i in enumerate(keep, 1):
        x1, y1, x2, y2 = (int(v) for v in xyxy[i])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, th)
        cv2.putText(out, str(k), (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * max(scale, 0.8), color, th, cv2.LINE_AA)
    return out, n, status, missing


def status_html(n: int, status: str | None, missing: int, target: int, pending: bool = False) -> str:
    if status is None:
        head, color = "ĐANG XÁC NHẬN…", "#6c757d"
    elif status == DU:
        head, color = "ĐỦ", "#2ea043"
    else:
        head, color = f"THIẾU {missing} quả", "#dc3545"
    note = " (trạng thái đang đổi, chờ ổn định)" if pending else ""
    return (f"<div style='padding:14px;border-radius:10px;background:{color};color:white;"
            f"font-size:1.4em;font-weight:700'>{head}</div>"
            f"<div style='margin-top:8px;font-size:1.1em'>Đếm được: <b>{n}</b> / mục tiêu {int(target)}{note}</div>")


def predict_image(img, target):
    if img is None:
        return None, "Hãy tải ảnh lên."
    target = int(target or DEFAULT_TARGET)
    out, n, status, missing = detect(img, target)
    return out, status_html(n, status, missing, target)


def predict_stream(frame, target, alert):
    if frame is None:
        return None, "Chưa có hình từ webcam.", alert
    if alert is None:
        alert = StableAlert(N_STABLE)
    target = int(target or DEFAULT_TARGET)
    out, n, status, missing = detect(frame, target)
    shown = alert.update(status)
    pending = shown is not None and shown != status
    return out, status_html(n, shown, missing, target, pending), alert


def example_list():
    for d in (HERE / "examples", REPO / "dataset" / "images" / "val"):
        files = sorted(d.glob("own_trong_bep_*.jpg"))[:3]
        if files:
            return [[str(f), DEFAULT_TARGET] for f in files]
    return []


with gr.Blocks(title="Egg Counter - Đếm trứng") as demo:
    gr.Markdown("# Đếm trứng và cảnh báo thiếu\n"
                f"Đặt số trứng mục tiêu, app đếm trứng trong ảnh và báo **ĐỦ** hoặc **THIẾU k quả**. "
                f"Ngưỡng tin cậy: `{CONF}` (đọc từ conf.txt)."
                + (f"\n\n> {CONF_WARNING}" if CONF_WARNING else ""))
    with gr.Tabs():
        with gr.Tab("Ảnh"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(label="Ảnh khay/rổ trứng", type="numpy", sources=["upload", "clipboard"])
                    tgt = gr.Number(label="Số trứng mục tiêu", value=DEFAULT_TARGET, precision=0, minimum=1)
                    btn = gr.Button("Đếm trứng", variant="primary")
                with gr.Column():
                    out_img = gr.Image(label="Kết quả (box đánh số)", type="numpy")
                    out_txt = gr.HTML()
            btn.click(predict_image, [inp, tgt], [out_img, out_txt])
            ex = example_list()
            if ex:
                gr.Examples(ex, inputs=[inp, tgt], outputs=[out_img, out_txt], fn=predict_image,
                            cache_examples=False, label="Ảnh ví dụ")
        with gr.Tab("Webcam"):
            gr.Markdown(f"Cảnh báo chỉ đổi khi kết quả giữ nguyên **{N_STABLE} frame liền nhau**.")
            with gr.Row():
                with gr.Column():
                    cam = gr.Image(label="Webcam", sources=["webcam"], type="numpy", streaming=True)
                    tgt2 = gr.Number(label="Số trứng mục tiêu", value=DEFAULT_TARGET, precision=0, minimum=1)
                with gr.Column():
                    cam_out = gr.Image(label="Kết quả", type="numpy")
                    cam_txt = gr.HTML()
            alert_state = gr.State(None)
            cam.stream(predict_stream, [cam, tgt2, alert_state], [cam_out, cam_txt, alert_state],
                       stream_every=0.5, time_limit=300)

if __name__ == "__main__":
    demo.launch()
