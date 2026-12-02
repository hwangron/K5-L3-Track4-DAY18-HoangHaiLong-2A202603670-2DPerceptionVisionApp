"""Tải dataset YOLO từ Roboflow Universe về data_raw/public/ (chỉ thư viện chuẩn).

Ví dụ:
  python src/data/download_roboflow.py --workspace W --project P --info
  python src/data/download_roboflow.py --workspace W --project P --version 3 --out data_raw/public

API key lấy từ ROBOFLOW_API_KEY (qua src/common/env.py). Không in key; URL in ra đã che key.
Zip tải về được xoá sau khi giải nén. Thư mục đích đã tồn tại thì bỏ qua trừ khi có --force.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.common.env import get  # noqa: E402

API = "https://api.roboflow.com"
UA = "lab18-data-curator/1.0"
EXPORT_RETRIES = 10
EXPORT_WAIT_S = 3


def _masked(url: str) -> str:
    """Che giá trị api_key trong URL trước khi in."""
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query = [(k, "***" if k == "api_key" else v) for k, v in query]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _get_json(path: str, api_key: str) -> dict:
    url = f"{API}/{path}?" + urllib.parse.urlencode({"api_key": api_key})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} khi gọi {_masked(url)}") from None


def _find_versions(info: dict) -> list:
    proj = info.get("project", info)
    versions = info.get("versions") or proj.get("versions") or []
    return versions


def show_info(workspace: str, project: str, api_key: str) -> None:
    info = _get_json(f"{workspace}/{project}", api_key)
    proj = info.get("project", info)
    print(f"Project: {proj.get('name')} ({workspace}/{project})")
    print(f"  type: {proj.get('type')}")
    print(f"  license: {proj.get('license')}")
    print(f"  images: {proj.get('images')}")
    classes = proj.get("classes") or {}
    print(f"  classes: {json.dumps(classes, ensure_ascii=False)}")
    print(f"  owner/creator: {proj.get('owner') or proj.get('creator') or proj.get('created_by')}")
    print(f"  updated: {proj.get('updated')}")
    versions = _find_versions(info)
    print(f"  versions ({len(versions)}):")
    for v in versions:
        if isinstance(v, dict):
            print("    " + json.dumps({k: v.get(k) for k in ("id", "name", "version", "images", "created", "splits", "model", "exports") if k in v}, ensure_ascii=False, default=str))
        else:
            print(f"    {v}")


def _export_link(workspace: str, project: str, version: str, api_key: str) -> str:
    path = f"{workspace}/{project}/{version}/yolov8"
    for attempt in range(1, EXPORT_RETRIES + 1):
        data = _get_json(path, api_key)
        export = data.get("export") or {}
        link = export.get("link")
        if link:
            return link
        print(f"Export chưa sẵn sàng (lần {attempt}/{EXPORT_RETRIES}), đợi {EXPORT_WAIT_S}s...")
        time.sleep(EXPORT_WAIT_S)
    raise SystemExit("Không lấy được export.link sau nhiều lần thử")


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def _safe_extract(zip_path: Path, target: Path) -> None:
    """Giải nén, chặn đường dẫn thoát khỏi thư mục đích (zip slip)."""
    target_resolved = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            dest = (target / member.filename).resolve()
            if target_resolved not in dest.parents and dest != target_resolved:
                raise SystemExit(f"Đường dẫn zip không an toàn: {member.filename!r}")
        zf.extractall(target)


def download(workspace: str, project: str, version: str, out: Path, api_key: str, force: bool) -> Path:
    target = out / f"{workspace}__{project}__v{version}"
    if target.exists():
        if not force:
            print(f"Đã có {target}, bỏ qua (dùng --force để tải lại).")
            return target
        shutil.rmtree(target)
    out.mkdir(parents=True, exist_ok=True)
    link = _export_link(workspace, project, version, api_key)
    zip_path = out / f"{workspace}__{project}__v{version}.zip"
    print(f"Tải zip về {zip_path} ...")
    _download(link, zip_path)
    target.mkdir(parents=True)
    try:
        _safe_extract(zip_path, target)
    finally:
        zip_path.unlink(missing_ok=True)
    print(f"Đã giải nén vào {target}")
    return target


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # console Windows có thể là cp1252
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", help="số version, vd 3 (bắt buộc khi tải)")
    ap.add_argument("--out", default="data_raw/public", help="thư mục gốc đầu ra (tương đối với repo)")
    ap.add_argument("--info", action="store_true", help="chỉ in thông tin project và versions")
    ap.add_argument("--force", action="store_true", help="tải lại nếu thư mục đích đã có")
    args = ap.parse_args()

    api_key = get("ROBOFLOW_API_KEY")
    if args.info:
        show_info(args.workspace, args.project, api_key)
        return
    if not args.version:
        ap.error("cần --version khi tải (hoặc dùng --info)")
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    download(args.workspace, args.project, args.version, out, api_key, args.force)


if __name__ == "__main__":
    main()
