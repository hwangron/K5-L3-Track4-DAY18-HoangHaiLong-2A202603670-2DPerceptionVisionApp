"""Đọc secrets từ file .env ngoài repo mà không in giá trị ra.

Thứ tự tìm: biến môi trường LAB_ENV_FILE → <repo>/.env → <thư mục cha của repo>/.env.
Định dạng: mỗi dòng KEY=VALUE, dòng bắt đầu bằng # là chú thích.
Nếu một dịch vụ có nhiều tài khoản (KAGGLE_KEY_1, KAGGLE_KEY_2) thì đặt KAGGLE_ACCOUNT=1 để chọn.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _candidates() -> list[Path]:
    paths = []
    if os.environ.get("LAB_ENV_FILE"):
        paths.append(Path(os.environ["LAB_ENV_FILE"]))
    paths += [REPO / ".env", REPO.parent / ".env"]
    return paths


def load_env() -> Path | None:
    """Nạp .env đầu tiên tìm thấy vào os.environ (không ghi đè biến đã có). Trả về đường dẫn file."""
    for path in _candidates():
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and value:
                    os.environ.setdefault(key, value)
            return path
    return None


def get(name: str, required: bool = True) -> str | None:
    """Lấy secret; hỗ trợ chọn tài khoản qua <SERVICE>_ACCOUNT (vd KAGGLE_ACCOUNT=2 → KAGGLE_KEY_2)."""
    load_env()
    service = name.split("_", 1)[0]
    account = os.environ.get(f"{service}_ACCOUNT")
    value = os.environ.get(f"{name}_{account}") if account else None
    value = value or os.environ.get(name)
    if required and not value:
        raise RuntimeError(f"Thiếu biến {name} trong .env (xem REPORT.md mục 8)")
    return value


if __name__ == "__main__":
    found = load_env()
    print(f".env: {found}")
    for key in ("ROBOFLOW_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY", "HF_USERNAME", "HF_TOKEN"):
        print(f"{key:18} {'có' if get(key, required=False) else 'THIẾU'}")
