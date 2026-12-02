---
title: Egg Counter
emoji: 🥚
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-4.0
---

# Egg Counter — đếm trứng và cảnh báo thiếu

Ứng dụng đếm số quả trứng trong ảnh (khay, rổ, mặt bàn) bằng YOLO 1 lớp `egg`, rồi so với số trứng mục tiêu:
**ĐỦ** hoặc **THIẾU k quả**. Có hai tab: tải ảnh lên, và webcam (cảnh báo chỉ đổi khi kết quả giữ nguyên 5 frame liền nhau).

- Weights: `final.pt`; ngưỡng tin cậy đọc từ `conf.txt` (chọn trên tập val).
- Chạy local từ gốc repo: `python src/app/app.py`. Có thể đặt `EGG_WEIGHTS` để trỏ tới weights khác.
- Số liệu đánh giá và dữ liệu: xem `REPORT.md` và `docs/` trong repo bài nộp.
