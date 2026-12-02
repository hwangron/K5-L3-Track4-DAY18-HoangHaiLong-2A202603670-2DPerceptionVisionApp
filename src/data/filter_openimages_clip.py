"""Lọc ảnh Open Images egg bằng CLIP zero-shot (D9): chỉ giữ ảnh có trứng nguyên vỏ chưa nấu.

Không xoá ảnh. Ghi `<root>/clip_filter.csv` (file, split, p0..p3, keep). Labeler đọc cột keep.
keep = 1 nếu prompt 0 có xác suất lớn nhất VÀ >= --thresh (mặc định 0.5), còn lại 0.

Prompt (softmax trên các prompt, cùng một ảnh):
  0 whole raw eggs in their shells
  1 cooked egg dish / egg in food
  2 painted or decorated easter egg
  3 drawing or toy egg

Ngoài CSV còn ghi hai lưới kiểm tra 24 ảnh (seed 0, thumbnail 200px) vào --review-dir:
  oi-filter-kept.jpg và oi-filter-dropped.jpg

Chạy:
  python -I src/data/filter_openimages_clip.py --root <đường dẫn>/openimages_egg
Mặc định dùng GPU nếu có. Model tải từ Hugging Face (cache mặc định của HF, ngoài repo).
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

REPO = Path(__file__).resolve().parents[2]
PROMPTS = [
    "a photo of whole raw eggs in their shells",
    "a photo of a cooked egg dish, fried egg, boiled egg cut in half, deviled or stuffed eggs, or eggs in food",
    "a photo of a painted, decorated or drawn-on easter egg",
    "a drawing, illustration, cartoon or toy egg",
]
SPLITS = ("train", "val")


def list_images(root: Path):
    for split in SPLITS:
        for p in sorted((root / split / "images").glob("*.jpg")):
            yield split, p


def as_tensor(out):
    """transformers 5 có thể trả về output object thay vì tensor."""
    return out if torch.is_tensor(out) else out.pooler_output


@torch.no_grad()
def text_features(model, proc, device):
    inputs = proc(text=PROMPTS, return_tensors="pt", padding=True).to(device)
    feats = as_tensor(model.get_text_features(**inputs)).float()
    return feats / feats.norm(dim=-1, keepdim=True)


def make_grid(items, out: Path, cols: int = 6, rows: int = 4, thumb: int = 200) -> None:
    cell_h = thumb + 18
    canvas = Image.new("RGB", (cols * thumb, rows * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, (path, label) in enumerate(items[: cols * rows]):
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb, thumb))
        x = (k % cols) * thumb
        y = (k // cols) * cell_h
        canvas.paste(im, (x + (thumb - im.width) // 2, y + (thumb - im.height) // 2))
        draw.text((x + 3, y + thumb + 3), label, fill=(0, 0, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=85)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="thư mục openimages_egg (có train/ và val/)")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--review-dir", default=str(REPO / "docs" / "label-review"))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[model] {args.model} trên {device} ({str(dtype).replace('torch.', '')})")
    proc = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    txt = text_features(model, proc, device)

    items = list(list_images(root))
    print(f"[ảnh] {len(items):,} ảnh trong {root}")
    rows = []
    with torch.no_grad():
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            images = []
            for _, p in chunk:
                with Image.open(p) as im:
                    images.append(im.convert("RGB"))
            pix = proc(images=images, return_tensors="pt")["pixel_values"].to(device, dtype)
            feats = as_tensor(model.get_image_features(pixel_values=pix)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            probs = (100.0 * feats @ txt.T).softmax(dim=-1).cpu().tolist()
            for (split, p), pr in zip(chunk, probs):
                top = max(range(len(pr)), key=lambda k: pr[k])
                keep = int(top == 0 and pr[0] >= args.thresh)
                rows.append({"file": p.name, "split": split, "p0": pr[0], "p1": pr[1],
                             "p2": pr[2], "p3": pr[3], "keep": keep, "path": str(p)})

    out_csv = root / "clip_filter.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "p0", "p1", "p2", "p3", "keep"])
        for r in rows:
            w.writerow([r["file"], r["split"], f"{r['p0']:.4f}", f"{r['p1']:.4f}",
                        f"{r['p2']:.4f}", f"{r['p3']:.4f}", r["keep"]])

    for split in SPLITS:
        sub = [r for r in rows if r["split"] == split]
        kept = sum(r["keep"] for r in sub)
        print(f"[kết quả] {split}: giữ {kept:,}/{len(sub):,} ảnh")
    print(f"[ghi] {out_csv}")

    # Lưới kiểm tra
    rng = random.Random(args.seed)
    review = Path(args.review_dir)
    for flag, name in ((1, "oi-filter-kept.jpg"), (0, "oi-filter-dropped.jpg")):
        pool = sorted((r for r in rows if r["keep"] == flag), key=lambda r: (r["split"], r["file"]))
        pick = rng.sample(pool, min(24, len(pool)))
        cells = [(Path(r["path"]), f"{r['split']} p0={r['p0']:.2f} p1={r['p1']:.2f}") for r in pick]
        make_grid(cells, review / name)
        print(f"[lưới] {review / name} ({len(pick)} ảnh, pool {len(pool)})")


if __name__ == "__main__":
    main()
