# Bản ghi chốt cấu hình trước khi đo test

Ghi trước khi chạy test (thời điểm sửa file: `models/final.pt` 19:15, `models/conf.txt` 19:16, `docs/test-metrics.txt` 19:17, ngày 2026-12-02). `src/eval/evaluate_test.py` đọc file này và chỉ chạy khi sha256 của weights và conf khớp dòng MODEL FROZEN.

| ID | Ngày | Quyết định | Lý do |
|---|---|---|---|
| D15 | 2026-12-02 | **BASELINE FROZEN:** YOLO-World `yolov8x-worldv2.pt`, prompt "egg", imgsz 1280, NMS iou 0.5, conf = 0.20 (chọn trên val `trong_bep`, `docs/val-threshold-baseline.csv`). sha256 `models/baseline_conf.txt` = 460a12bd8505b3f959888d8d402621972a654f5452cfdb9185c9bbb95bfe048a. | Cấu hình baseline chốt trên val trước khi đo test. Lưu ý trong REPORT: nhãn test xuất phát từ nhãn nháp của YOLO-World, nên baseline có thể được lợi. |
| D16 | 2026-12-02 | **MODEL FROZEN:** `models/final.pt` (YOLO26s fine-tune 60 epoch, best epoch 60) sha256 22f8c55b9011cd236d3bc89956aea95332b31ea04048d61fb2a21411d4f2f8c9, conf = 0.70 (`models/conf.txt`). Ngưỡng chọn lại trên val sau khi build dataset với nhãn đã rà: trong_bep exact 0.667, MAE 0.444; all_val exact 0.894, MAE 0.114 (`docs/val-threshold.csv`). | Cổng chặng 4. Từ đây không đổi model, ngưỡng hay nhãn test. Test được đo một lượt cho model và một lượt cho baseline (D15). |
