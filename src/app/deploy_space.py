"""Deploy app lên Hugging Face Space <HF_USERNAME>/egg-counter.

Chạy từ gốc repo:  python src/app/deploy_space.py
Cần models/final.pt và models/conf.txt. Không in token.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from huggingface_hub import HfApi  # noqa: E402

from src.common.env import get  # noqa: E402

APP = REPO / "src" / "app"
MODELS = REPO / "models"
VAL = REPO / "dataset" / "images" / "val"
SPACE_NAME = "egg-counter"


def main() -> None:
    token, user = get("HF_TOKEN"), get("HF_USERNAME")
    for need in (MODELS / "final.pt", MODELS / "conf.txt"):
        if not need.is_file():
            sys.exit(f"Thiếu {need}")
    repo_id = f"{user}/{SPACE_NAME}"
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)

    uploads = {
        "app.py": APP / "app.py",
        "logic.py": APP / "logic.py",
        "requirements.txt": APP / "requirements.txt",
        "README.md": APP / "README.md",
        "final.pt": MODELS / "final.pt",
        "conf.txt": MODELS / "conf.txt",
    }
    for img in sorted(VAL.glob("own_trong_bep_*.jpg"))[:3]:  # ảnh val, không dùng test
        uploads[f"examples/{img.name}"] = img
    for dest, src in uploads.items():
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=repo_id,
                        repo_type="space", commit_message=f"Cập nhật {dest}")
        print("đã upload", dest)
    print(f"Space: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
