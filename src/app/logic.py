"""Logic thuần của app đếm trứng (không phụ thuộc gradio/ultralytics)."""
from __future__ import annotations

from typing import Iterable

DU = "ĐỦ"
THIEU = "THIẾU"


def count_eggs(confs: Iterable[float], conf_thr: float) -> int:
    """Số box có độ tin cậy >= ngưỡng."""
    return sum(1 for c in confs if c >= conf_thr)


def tray_status(count: int, target: int) -> tuple[str, int]:
    """Trả về (trạng thái, số quả còn thiếu). count >= target thì ĐỦ và thiếu 0."""
    missing = max(int(target) - int(count), 0)
    return (DU if missing == 0 else THIEU), missing


class StableAlert:
    """Chỉ đổi trạng thái hiển thị khi trạng thái mới lặp lại n_frames frame liên tiếp.

    `state` là None cho tới khi có trạng thái đầu tiên được xác nhận.
    """

    def __init__(self, n_frames: int = 5):
        if n_frames < 1:
            raise ValueError("n_frames phải >= 1")
        self.n_frames = n_frames
        self.state: str | None = None
        self._candidate: str | None = None
        self._streak = 0

    def update(self, status: str) -> str | None:
        if status == self.state:
            self._candidate, self._streak = None, 0
            return self.state
        if status == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = status, 1
        if self._streak >= self.n_frames:
            self.state = status
            self._candidate, self._streak = None, 0
        return self.state

    def reset(self) -> None:
        self.state, self._candidate, self._streak = None, None, 0
