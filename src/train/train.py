"""Fine-tune YOLO 1 lop `egg` tren GPU local (D12). Chi dung train/val, KHONG dung test.

Chay: python src/train/train.py --model yolo26s.pt --epochs 60 --name egg_s
Weights pretrained duoc dat o runs/weights/ (tai ve neu chua co).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "runs" / "weights"


def get_weights(name: str, fallback: str | None) -> Path:
    from ultralytics import YOLO

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for n in [name] + ([fallback] if fallback else []):
        p = WEIGHTS / n
        if p.exists():
            return p
        try:
            from ultralytics.utils.downloads import attempt_download_asset

            attempt_download_asset(str(p))
            if p.exists():
                return p
            # ultralytics co the tai ra thu muc hien tai
            q = Path.cwd() / n
            if q.exists():
                q.replace(p)
                return p
        except Exception as e:  # noqa: BLE001
            print(f"[warn] khong tai duoc {n}: {e}", file=sys.stderr)
    raise SystemExit("Khong tai duoc weights pretrained")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--fallback", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="egg_s")
    ap.add_argument("--resume", default=None, help="duong dan last.pt de train tiep (vd sau loi OOM)")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    a = ap.parse_args()

    from ultralytics import YOLO

    if a.resume:
        YOLO(a.resume).train(resume=True)
        return

    # data.yaml dung path ".", ultralytics resolve sai -> ghi ban sao voi duong dan tuyet doi (chi train/val)
    d = Path(a.data).resolve()
    abs_yaml = ROOT / "runs" / "train" / "data_abs.yaml"
    abs_yaml.parent.mkdir(parents=True, exist_ok=True)
    abs_yaml.write_text(
        f"path: {d.parent.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: egg\n",
        encoding="utf-8")
    a.data = str(abs_yaml)
    w = get_weights(a.model, a.fallback)
    print("weights:", w)
    model = YOLO(str(w))
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        patience=15, seed=0, deterministic=True, workers=a.workers, device=0,
        degrees=10, fliplr=0.5,  # mosaic va cac augmentation khac: mac dinh
        project=str(ROOT / "runs" / "train"), name=a.name, exist_ok=False,
        plots=True,
    )


if __name__ == "__main__":
    main()
