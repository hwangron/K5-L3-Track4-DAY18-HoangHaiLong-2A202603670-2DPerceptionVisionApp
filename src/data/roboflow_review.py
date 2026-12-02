"""Đưa 20 ảnh + nhãn nháp lên Roboflow để user sửa nhãn bằng giao diện web, rồi kéo nhãn đã sửa về.

  python -I src/data/roboflow_review.py upload [--project egg-counter-own] [--license Private]
  python -I src/data/roboflow_review.py pull   [--project egg-counter-own]

upload : tạo project object-detection (annotation group "egg") nếu chưa có, upload từng ảnh trong
         data_raw/own_processed/<id>/ kèm nhãn YOLO (labelmap {0: "egg"}), tag <id>, split trong_bep -> valid,
         cho_khac -> test. Chạy lại được: ảnh đã có trên project (theo tên) thì bỏ qua.
pull   : tạo version không preprocessing/augmentation, export yolov8, khớp file theo tiền tố own_<id>_<NN>
         (Roboflow đổi tên thành own_<id>_<NN>_jpg.rf.<hash>), ghi đè nhãn vào
         data_raw/own_processed/<id>/labels/ và ghi data_raw/own_processed/review_status.csv
         (ảnh có trong export -> reviewed). Sau đó vẽ lại docs/label-review/ bằng autolabel.py --draw-only.

Workspace miễn phí của Roboflow chỉ tạo được project công khai. Mặc định script đòi license "Private";
nếu bị từ chối, script DỪNG. Chỉ khi truyền --allow-public (user đã đồng ý ảnh bị công khai) mới tạo
project công khai với license CC BY 4.0.

API key lấy qua src/common/env.py, không bao giờ in ra (kể cả trong thông báo lỗi).
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.common.env import get  # noqa: E402

PROC = REPO / "data_raw" / "own_processed"
SPLIT = {"trong_bep": "valid", "cho_khac": "test"}  # tên split theo Roboflow
NAME_RE = re.compile(r"(own_(?:trong_bep|cho_khac)_\d{2})")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def _clean(msg: object) -> str:
    """Xoá api_key khỏi mọi thông báo trước khi in."""
    key = get("ROBOFLOW_API_KEY")
    text = str(msg).replace(key, "***")
    return re.sub(r"api_key=[^&\s'\"]+", "api_key=***", text)


def _workspace():
    from roboflow import Roboflow

    return Roboflow(api_key=get("ROBOFLOW_API_KEY")).workspace()


def _find_project(ws, name: str):
    for p in ws.project_list:
        if p["id"].split("/")[-1] == name or p["name"] == name:
            return ws.project(p["id"].split("/")[-1])
    return None


def cmd_upload(args: argparse.Namespace) -> None:
    ws = _workspace()
    project = _find_project(ws, args.project)
    if project is None:
        licence = "CC BY 4.0" if args.allow_public else args.license
        try:
            project = ws.create_project(args.project, "object-detection", licence, "egg")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Không tạo được project ({licence}): {_clean(e)}\n"
                     "Workspace miễn phí chỉ tạo được project công khai; xem docstring về --allow-public.")
        print(f"Đã tạo project {args.project} (license {licence})")
    existing = set()
    try:
        for page in project.search_all(fields=["name"]):
            existing.update(Path(r["name"]).stem for r in page if "name" in r)
    except Exception as e:  # noqa: BLE001
        print(f"Không liệt kê được ảnh đã có ({_clean(e)}); upload hết.")

    n_up = 0
    for pid, split in SPLIT.items():
        for img in sorted((PROC / pid).glob("own_*.jpg")):
            if img.stem in existing:
                print(f"bỏ qua (đã có): {img.name}")
                continue
            lab = PROC / pid / "labels" / (img.stem + ".txt")
            has_boxes = lab.exists() and lab.read_text().strip() != ""
            res = project.single_upload(
                image_path=str(img),
                annotation_path=str(lab) if has_boxes else None,
                annotation_labelmap={0: "egg"} if has_boxes else None,
                split=split,
                tag_names=[pid],
                batch_name="own-draft",
            )
            ok = isinstance(res, dict) and (res.get("success") or res.get("image"))
            print(f"upload {img.name} -> {split}, {'có nhãn' if has_boxes else 'không nhãn'}: {'ok' if ok else _clean(res)}")
            n_up += 1
    print(f"Xong. Đã upload {n_up} ảnh.")
    print(f"Mở: https://app.roboflow.com/{ws.url}/{project.id.split('/')[-1]}")


def cmd_pull(args: argparse.Namespace) -> None:
    ws = _workspace()
    project = _find_project(ws, args.project)
    if project is None:
        sys.exit(f"Không thấy project {args.project}")
    try:
        ver = project.generate_version({"preprocessing": {}, "augmentation": {}})
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Không tạo được version: {_clean(e)}")
    ver = ver if hasattr(ver, "download") else project.version(int(ver))
    tmp = Path(tempfile.mkdtemp(prefix="rf_pull_"))
    try:
        ds = ver.download("yolov8", location=str(tmp / "ds"), overwrite=True)
        root = Path(ds.location)
        found: dict[str, Path] = {}
        for lab in root.glob("*/labels/*.txt"):
            m = NAME_RE.search(lab.name)
            if m:
                found[m.group(1)] = lab
        status = []
        for pid in SPLIT:
            (PROC / pid / "labels").mkdir(parents=True, exist_ok=True)
            for img in sorted((PROC / pid).glob("own_*.jpg")):
                src = found.get(img.stem)
                if src is None:
                    print(f"CHƯA có trong export (chưa annotate?): {img.name} -> giữ nhãn nháp")
                    status.append([pid, img.name, "draft"])
                    continue
                lines = []
                for ln in src.read_text().splitlines():
                    p = ln.split()
                    if len(p) == 5:  # box; ép lớp về 0
                        lines.append("0 " + " ".join(p[1:]))
                (PROC / pid / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
                status.append([pid, img.name, "reviewed"])
                print(f"{img.name}: {len(lines)} box (reviewed)")
        with open(PROC / "review_status.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["location", "file", "status"])
            w.writerows(status)
        print(f"Đã ghi {PROC / 'review_status.csv'}. Chạy: python -I src/data/autolabel.py --draw-only")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("--project", default="egg-counter-own")
    up.add_argument("--license", default="Private")
    up.add_argument("--allow-public", action="store_true")
    pl = sub.add_parser("pull")
    pl.add_argument("--project", default="egg-counter-own")
    args = ap.parse_args()
    {"upload": cmd_upload, "pull": cmd_pull}[args.cmd](args)


if __name__ == "__main__":
    main()
