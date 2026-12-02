# Egg Counter — App đếm trứng

Đếm số quả trứng trong ảnh (khay, rổ, mặt bàn) bằng YOLO26s 1 lớp `egg`, rồi so với số trứng mục tiêu và báo **ĐỦ** hoặc **THIẾU k quả**. Mọi số trong báo cáo có file log đi kèm trong `docs/`. Bản ghi chốt model và ngưỡng trước khi đo test: `docs/model-freeze.md`.

## 1. Ý tưởng

**Người dùng:** chủ tiệm tạp hoá hoặc người nuôi gà. **Tình huống:** có một khay, rổ hoặc mặt bàn bếp đang có trứng. Người dùng nhập số trứng đáng ra phải có (ví dụ 30 quả cho một khay), chụp ảnh hoặc bật webcam. App đếm số quả và báo "ĐỦ" hay "THIẾU 25 quả", người dùng không phải đếm tay.

**Metric mục tiêu:** trên test chưa thấy, **tỉ lệ ảnh đếm đúng chính xác (exact-count accuracy) ≥ 0.8** và **MAE số trứng ≤ 1.0**. Báo kèm mAP50, precision và recall ở ngưỡng đã chọn. Lý do đo theo số đếm: người dùng chỉ cần đúng con số. Một box thừa hay thiếu đều làm sai kết luận "đủ/thiếu", trong khi mAP vẫn có thể cao. Kết quả: model đạt cả hai mục tiêu trên test (mục 4, `docs/test-metrics.txt`).

## 2. Dữ liệu (data card)

### 2.1 Phần tự làm: 20 ảnh iPad và nhãn

- **Ảnh:** 20 ảnh HEIC tự chụp bằng iPad ngày 2026-12-02, chia theo chỗ chụp:
  - `Trong bep`: 9 ảnh trong bếp → **val** (id `trong_bep`, dùng để chọn ngưỡng);
  - `Cho khac`: 11 ảnh ở nhiều chỗ khác nhau → **test** (id `cho_khac`).
  
  Danh sách ảnh: `dataset/manifest.csv` (cột `source = own`).
- **Tiền xử lý tự động** (`src/data/preprocess_own.py`): xoay theo EXIF, xoá toàn bộ EXIF và GPS (đã kiểm: không còn tag EXIF nào), thu nhỏ về cạnh dài 1280 px, lưu JPG chất lượng 90 (`docs/data/own_mapping.csv`).
- **Gán nhãn:**
  1. *Nhãn nháp tự động* bằng YOLO-World `yolov8x-worldv2.pt`, prompt "egg", conf 0.14, imgsz 1280 (`src/data/autolabel.py`; tham số ở `docs/data/autolabel_params.json`). Conf 0.14 được chọn chỉ trên 9 ảnh val, ở mức này không bỏ sót quả nào; xoá box thừa dễ hơn vẽ thêm box. Ảnh test không được dùng để chọn conf. Nháp có **31 box ở val, 25 box ở test**.
  2. *Sửa nhãn trên Roboflow* (`src/data/roboflow_review.py`). Gói Roboflow miễn phí không cho tạo project riêng tư, nên dùng một project công khai tạm thời `egg-counter-own` và xoá sau khi tải nhãn về. Ảnh đưa lên đã không còn EXIF hay GPS.
  3. *Kết quả rà:* val từ 31 còn 30 box (user xoá 1). Orchestrator xoá thêm 1 box khoanh cả cái nồi ở `own_trong_bep_01`, **val còn 29 box**. Test giữ nguyên **25 box**; user xác nhận đã xem từng ảnh trong `docs/label-review/test/` và nhãn đúng hết. Cả 20 ảnh có trạng thái `reviewed` trong `dataset/manifest.csv` (`docs/data/own_review_status.csv`).

### 2.2 Phần tải về (chi tiết trong `docs/data-sources.md`)

| Nguồn | URL | License | Số ảnh dùng trong dataset cuối |
|---|---|---|---|
| nust-81sjs / egg_detection_counting v1 (băng chuyền, trứng gà trắng, 3–6 quả/ảnh) | https://universe.roboflow.com/nust-81sjs/egg_detection_counting | CC BY 4.0 (theo API Roboflow) | train 924, val 88 (bỏ split test 44 ảnh) |
| team-celerity / egg-number-detection v1 (ảnh xám, 3–4 quả/ảnh) | https://universe.roboflow.com/team-celerity/egg-number-detection | CC BY 4.0 (theo API Roboflow) | train 353 (bỏ 12 bản trùng md5), val 30 |
| Open Images V7, lớp `Egg (Food)` `/m/033cnk` | https://storage.googleapis.com/openimages/web/download_v7.html | annotation CC BY 4.0; ảnh CC BY 2.0 (Flickr, tác giả và link gốc của 50 ảnh trong `docs/data/openimages_attribution_used.csv`) | **50 ảnh**: train 45, val 5 |

**Lọc Open Images:**
1. Tải 642 ảnh sau khi bỏ các ảnh có box `IsGroupOf=1`, `IsDepiction=1`, hoặc Rotation khác 0 hay rỗng.
2. Lọc bằng CLIP zero-shot, còn 77 ảnh.
3. Rà tay từng ảnh, loại thêm 27 ảnh (trứng đập vào bát, trứng nhồi, trứng bóc vỏ, trứng giả), giữ lại **50 ảnh** (cột `keep_final` trong `docs/data/openimages_orchestrator_review.csv`; điểm CLIP ở `docs/data/openimages_clip_filter.csv`).

**Nguồn đã xét và loại:**
- `matteo-rucco-lkxmg/egg-counting-bb`: README ghi "Mosquitoes-eggs", tức là **trứng muỗi**.
- `jagadeesh97/egg-count-detection-1-t6mxp`: trung bình khoảng 1,7 quả mỗi ảnh, không hợp bài đếm.
- `nust-ru87z/egg-counter2`: lớp `GE` không rõ nghĩa, ảnh camera công nghiệp không thấy trứng.
- `yolo-omwe2/egg-detection-3u1oe`: project phân loại, 0 ảnh.

### 2.3 Chia split và lý do không rò rỉ

Số đếm từ `dataset/manifest.csv`:

| Nguồn | train (ảnh / box) | val (ảnh / box) | test (ảnh / box) |
|---|---|---|---|
| nust | 924 / 4275 | 88 / 412 | — |
| team-celerity | 353 / 1409 | 30 / 120 | — |
| Open Images (50 ảnh sau rà) | 45 / 248 | 5 / 38 | — |
| Ảnh iPad tự chụp | — | 9 / 29 (`trong_bep`) | 11 / 25 (`cho_khac`) |
| **Tổng** | **1322 / 5932** | **132 / 599** | **11 / 25** |

Vì sao không rò rỉ (`src/data/build_dataset.py`, `dataset/splits.csv`):
1. Chia **theo nguồn và chỗ chụp**, không chia ngẫu nhiên từng ảnh.
2. Các bản augment `.rf.` của Roboflow luôn nằm cùng split với ảnh gốc (đã kiểm: không ảnh gốc nào nằm ở nhiều split, `python -I src/data/stats_public.py`).
3. Loại ảnh trùng md5 giữa các split (bỏ 12 ảnh trùng).
4. Test **chỉ gồm ảnh tự chụp** ở các chỗ model chưa thấy; bỏ split test của nust.
5. Ngưỡng của model và của baseline đều chốt trên val trước khi đo test.

**Riêng tư:** trong ảnh không có người; EXIF và GPS đã xoá. Ảnh Open Images giữ attribution theo license CC BY 2.0 (`docs/data/openimages_attribution_used.csv`).

## 3. Model và train

**Bài toán:** detection 1 lớp `egg`; số trứng bằng số box có conf ≥ ngưỡng. **Model:** YOLO26s (Ultralytics) fine-tune từ `yolo26s.pt`, script `src/train/train.py`, cấu hình ghi ở `docs/train-args.yaml`.

| Tham số | Giá trị | Lý do |
|---|---|---|
| model | `yolo26s.pt` (small); `models/final.pt` 20,3 MB | Chỉ 1 lớp nhưng có nhiều quả nhỏ và chồng nhau, nên chọn bản s thay vì nano; vừa GPU 6 GB |
| imgsz | 640 | Đủ để thấy trứng nhỏ mà vẫn chạy nhanh |
| epochs / batch | 60 / 16 | val mAP50 bão hoà khoảng 0.985 từ epoch 10, nhưng mAP50-95 còn tăng tới cuối |
| augmentation | mặc định + `degrees=10`, `fliplr=0.5` | Trứng không có hướng cố định, nên xoay nhỏ và lật ngang đều an toàn |
| seed | 0 | Để chạy lại ra cùng kết quả |

**Nơi train và thời gian:** GPU local RTX 3060 Laptop 6 GB thay cho Kaggle (vì deadline và hàng đợi GPU), tổng khoảng 29 phút cho hai lượt chạy (cột `time` trong `docs/train-log.csv` chỉ tính lượt resume, epoch 30–60: 848 giây). Ở epoch 29 bị `CUDA out of memory`, nên train tiếp bằng `--resume` từ `last.pt` tới epoch 60, giữ nguyên cấu hình. Notebook để chạy lại trên Kaggle hoặc Colab với cùng cấu hình: `notebooks/train.ipynb`.

**Log:** `docs/train-log.csv`, `docs/train-curves.png`, `docs/train-args.yaml`. Tại epoch 60 (checkpoint tốt nhất): val mAP50 = 0.9897, mAP50-95 = 0.8072, precision 0.9916, recall 0.9868. Các số này tính trên val trộn, phần lớn là ảnh nust cùng miền với train, nên lạc quan; miền bếp khó hơn (bảng dưới).

**Chọn ngưỡng trên val** (`src/train/select_threshold.py`, `docs/val-threshold.csv`, dùng nhãn val đã rà). Quy tắc: chọn conf có exact-count cao nhất trên `trong_bep`; hoà thì lấy MAE `trong_bep` thấp hơn; hoà tiếp thì lấy MAE `all_val` thấp hơn.

| conf | trong_bep exact | trong_bep MAE | all_val exact | all_val MAE |
|---|---|---|---|---|
| 0.30 | 0.444 | 1.000 | 0.727 | 0.311 |
| 0.50 | 0.667 | 0.667 | 0.788 | 0.235 |
| 0.60 | 0.667 | 0.556 | 0.811 | 0.205 |
| **0.70 (chọn)** | **0.667** | **0.444** | **0.894** | **0.114** |
| 0.75 | 0.556 | 0.556 | 0.909 | 0.099 |
| 0.80 | 0.556 | 0.556 | 0.773 | 0.280 |
| 0.90 | 0.111 | 2.000 | 0.242 | 3.318 |

Ngưỡng chọn là **conf = 0.70** (`models/conf.txt`). `trong_bep` chỉ có 9 ảnh (mỗi ảnh bằng 11 điểm %), nên việc chọn ngưỡng nhạy với nhiễu. Model được chốt MODEL FROZEN (sha256 `22f8c55b…2f8c9`, `docs/model-freeze.md`) trước khi chạm vào test.

## 4. Đo trung thực

Kết quả test: Exact-count accuracy = 0.82, MAE = 0.18, mAP50 = 0.985 (11 ảnh, conf = 0.70)

Nguồn: `docs/test-metrics.txt`; kết quả từng ảnh ở `docs/test-per-image.csv`. Test gồm **11 ảnh, 25 box** (ảnh tự chụp `cho_khac` ở nhiều chỗ); ngưỡng conf = 0.70 đã chốt trên val. Ở ngưỡng này: precision 1.000, recall 0.920, F1 0.958 (TP 23, FP 0, FN 2); mAP50-95 = 0.931. Đạt cả hai mục tiêu ở mục 1: exact-count 0.82 ≥ 0.80 và MAE 0.18 ≤ 1.0.

**Quy trình:** ghi `MODEL FROZEN` (sha256 của `models/final.pt` và conf 0.70) và `BASELINE FROZEN` vào `docs/model-freeze.md` trước khi mở test. Trước thời điểm đó, không ai đọc nhãn hay chạy model trên `dataset/*/test`. `src/eval/evaluate_test.py` kiểm hash, conf và trạng thái nhãn test trước khi chạy, và không ghi đè file kết quả đã có. Test được đo **một lượt** cho model và **một lượt** cho baseline. Sau khi thấy kết quả test, không đổi ngưỡng và không sửa nhãn.

### Phân tích lỗi

Model chỉ sai **2/11 ảnh**, nên phân tích cả hai lỗi, và thêm lỗi duy nhất của baseline để đủ 3 ví dụ (`docs/error-analysis.md`). Quy ước ảnh: box dự đoán màu đỏ có ghi conf, box nhãn màu xanh lá, góc ảnh ghi `pred N / gt M`.

**Lỗi 1 — model, `own_cho_khac_06` (pred 2 / gt 3).**

![Lỗi 1: model đếm thiếu 1 quả bị che](docs/errors/err_01.jpg)

Ba quả sát nhau, quả giữa bị quả bên trái che gần hết. Model chỉ đưa ra hai box (conf 0.83 và 0.87); quả bị che không có box nào đạt ngưỡng 0.70. Nguyên nhân: các quả cùng màu trắng che nhau, nền gỗ có phản chiếu làm tương phản kém.

**Lỗi 2 — model, `own_cho_khac_07` (pred 2 / gt 3).**

![Lỗi 2: model đếm thiếu 1 quả xếp phía sau](docs/errors/err_02.jpg)

Hai quả phía trước có box (conf 0.81 và 0.80). Quả thứ ba nằm phía sau, chỉ lộ một mảng nhỏ cùng màu kem nên không có ranh giới rõ. Hai lỗi của model cùng một kiểu: trứng bị che khi xếp 3 quả, đếm thiếu 1 và không có box thừa (FP = 0). Giả thuyết chưa kiểm chứng: ngưỡng 0.70 hơi cao với quả bị che. Không đổi ngưỡng sau khi thấy test.

**Lỗi 3 — baseline YOLO-World, `own_cho_khac_02` (pred 1 / gt 3).**

![Lỗi 3: baseline đếm thiếu 2 quả trên bậc gỗ bóng](docs/errors/baseline_err_01.jpg)

Trứng trắng nhỏ nằm trên bậc gỗ tối màu và bóng, có phản chiếu. Ở conf 0.20, baseline chỉ giữ một quả (conf 0.22, sát ngưỡng). Ảnh này model fine-tune đếm đúng 3/3; ngược lại, baseline đếm đúng hai ảnh 06 và 07 mà model sai.

### Giới hạn của phép đo

- Test chỉ có **11 ảnh, 25 box**. Mỗi ảnh bằng 0.09 exact-count, nên 0.82 của model so với 0.91 của baseline chỉ khác nhau đúng 1 ảnh và không có ý nghĩa thống kê. Test cũng không có khay đầy quả.
- Nhãn test xuất phát từ nhãn nháp của chính YOLO-World (user rà lại sau), nên baseline được lợi. mAP của baseline bằng 1.000 là dấu hiệu của việc đó. Nên đọc exact-count và MAE trước, mAP sau.
- mAP tính bằng `model.val` ở conf 0.001, khác điểm vận hành conf 0.70 của số đếm.
- Ảnh val bếp và ảnh test đều do một người chụp bằng một thiết bị.

## 5. App

**Cách app dùng kết quả model** (`src/app/logic.py`, `src/app/app.py`, Gradio, giao diện tiếng Việt):

- **Đếm:** chạy `models/final.pt`; số trứng bằng số box có conf ≥ giá trị trong `models/conf.txt` (0.70). Ngưỡng đọc từ file, không viết cứng trong code.
- **Cảnh báo:** so với số mục tiêu người dùng nhập (mặc định 30). Đủ hoặc thừa thì báo **ĐỦ**; thiếu thì báo **THIẾU k quả**.
- **Tab Ảnh:** tải ảnh lên, app hiện ảnh có box đánh số, số đếm và trạng thái.
- **Tab Webcam:** trạng thái chỉ đổi khi kết quả mới giữ nguyên **5 frame liên tiếp** (`StableAlert`), để cảnh báo không chớp khi một frame đếm lệch. Phần này chưa thử với webcam thật.
- Test logic: `python -m unittest tests.test_app_logic` (7/7 đạt).

Demo: https://huggingface.co/spaces/hailog29/egg-counter
Demo: docs/demo/

Ảnh chụp giao diện thật (model cuối, ảnh val `own_trong_bep_09`, đếm 5, thực tế cũng 5 quả):

![Demo ĐỦ: đếm 5, mục tiêu 5](docs/demo/demo-du.png)
![Demo THIẾU: đếm 5, mục tiêu 30, thiếu 25 quả](docs/demo/demo-thieu.png)

Ví dụ trung thực về một dương tính giả trên val (`own_trong_bep_01`): app đếm 6 nhưng chỉ có 5 quả, vì một box nằm trên cái cốc ở góc phải phía trên.

![Dương tính giả: cốc bị đếm là trứng](docs/demo/demo-fp-coc.png)

**Deploy:** app chạy công khai trên Hugging Face Space https://huggingface.co/spaces/hailog29/egg-counter, upload bằng `src/app/deploy_space.py`. Tạo Space Gradio qua API bị lỗi 402 (cần gói PRO), nên Space được tạo thủ công. Space dùng phần cứng ZeroGPU: app khai báo một hàm `@spaces.GPU` theo yêu cầu khi khởi động, còn suy luận chạy trên CPU (model 20 MB) để không phải xếp hàng GPU. Đã gọi thử API của Space bằng một ảnh val: kết quả trả về sau 7,3 giây. Chạy local theo mục 8.

## 6. Thử nghiệm thêm (tuỳ chọn)

### 6.1 Baseline zero-shot YOLO-World so với model fine-tune

Cấu hình của cả hai được chốt trên cùng tập val `trong_bep` (9 ảnh, 29 box) trước khi đo test. Sau đó mỗi cấu hình được đo một lượt trên cùng 11 ảnh test (`docs/test-metrics.txt`, `docs/test-metrics-baseline.txt`).

| | Model fine-tune | Baseline zero-shot |
|---|---|---|
| Cấu hình (chốt trên val) | YOLO26s, imgsz 640, conf 0.70 | YOLO-World `yolov8x-worldv2.pt`, prompt "egg", imgsz 1280, conf 0.20 (`docs/val-threshold-baseline.csv`) |
| Exact-count accuracy | 0.82 (9/11) | 0.91 (10/11) |
| MAE | 0.18 | 0.18 |
| Precision / Recall / F1 | 1.000 / 0.920 / 0.958 | 1.000 / 0.920 / 0.958 |
| mAP50 / mAP50-95 | 0.985 / 0.931 | 1.000 / 1.000 |
| Ảnh sai | 06, 07 (mỗi ảnh thiếu 1 quả) | 02 (thiếu 2 quả) |

**Diễn giải:** hai cấu hình chỉ khác nhau 1/11 ảnh, MAE và P/R/F1 bằng nhau, nên **không kết luận được baseline tốt hơn**. Baseline còn được lợi vì nhãn test xuất phát từ nháp của chính YOLO-World. Hai bên sai ở các ảnh khác nhau: model sai khi trứng bị che, baseline sai khi trứng nhỏ trên nền gỗ bóng. Model fine-tune nhỏ hơn nhiều (20,3 MB, imgsz 640) so với YOLO-World x chạy ở imgsz 1280, nên dễ deploy hơn; chưa đo thời gian suy luận nên không đưa số.

### 6.2 Lọc Open Images bằng CLIP

Số ảnh qua từng bước: 642 tải về → 77 sau khi lọc bằng CLIP zero-shot (`src/data/filter_openimages_clip.py`) → 50 sau khi rà tay. Chỉ khoảng 50–65% ảnh mà CLIP giữ lại là trứng nguyên vỏ, nên vẫn cần rà tay. Chưa chạy ablation (train có và không có Open Images), nên chưa có số cho thấy bước lọc cải thiện kết quả.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- Test nhỏ (11 ảnh), nên chưa đủ để hứa độ chính xác ngoài đời.
- **Trứng xếp dày:** chỉ 13/1322 ảnh train có hơn 6 quả (`dataset/manifest.csv`). Khay 30 quả chưa được thử.
- Trứng bị che hoặc xếp chồng là kiểu lỗi duy nhất của model trên test.
- Vật tròn khác có thể bị đếm là trứng (ví dụ cái cốc ở mục 5). Trên val bếp, exact-count chỉ đạt 0.667.
- Ánh sáng yếu, nền bóng, trứng nâu hay trứng màu chưa được kiểm. Webcam chưa thử với camera thật; trên Space, webcam chạy bằng CPU nên chậm.

**Nếu có thêm một tuần:**
1. Chụp thêm ảnh khay đầy (30 quả) ở nhiều chỗ và nhiều điều kiện ánh sáng; mở rộng test lên 50–100 ảnh.
2. Active learning: chạy model trên ảnh mới, chọn những ảnh model không chắc chắn để gán nhãn rồi train lại.
3. Thử ngưỡng thấp hơn khi trứng nằm sát nhau, chỉ đánh giá trên val mở rộng.
4. Ablation có và không có Open Images; đo thời gian suy luận.
5. Export ONNX hoặc TFLite để chạy trực tiếp trên điện thoại, không cần server.

## 8. Cách chạy lại

Chạy từ gốc repo bằng PowerShell trên Windows, Python 3.10 trở lên. Đặt venv ngoài repo theo `README.md`. Repo đã kèm `models/final.pt`, `models/conf.txt` và `docs/`. Ảnh gốc iPad nằm trong `data_raw/own/` và không được đưa lên Git (gitignore). Dữ liệu công khai tải lại được bằng các lệnh ở bước 1.

```powershell
# 0. Môi trường
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install ultralytics gradio pillow-heif transformers huggingface_hub roboflow
# Secrets đọc từ file .env ngoài repo (src/common/env.py), không commit.
# Tên biến: ROBOFLOW_API_KEY, HF_USERNAME, HF_TOKEN (KAGGLE_USERNAME, KAGGLE_KEY nếu chạy Kaggle)

# 1. Tải dữ liệu công khai -> data_raw/public/
& $LabPython -I src/data/download_roboflow.py --workspace nust-81sjs --project egg_detection_counting --version 1
& $LabPython -I src/data/download_roboflow.py --workspace team-celerity --project egg-number-detection --version 1
& $LabPython -I src/data/download_openimages.py --out data_raw/public/openimages_egg --max-train 1500 --seed 0 --workers 16
& $LabPython -I src/data/filter_openimages_clip.py --root data_raw/public/openimages_egg
# Danh sách 50 ảnh đã rà tay: chép docs/data/openimages_orchestrator_review.csv thành data_raw/public/openimages_egg/orchestrator_review.csv

# 2. Ảnh tự chụp: đặt HEIC vào data_raw/own/"Trong bep" và data_raw/own/"Cho khac"
& $LabPython -I src/data/preprocess_own.py
& $LabPython -I src/data/autolabel.py --conf 0.14
& $LabPython -I src/data/roboflow_review.py upload --allow-public   # sửa nhãn trên Roboflow
& $LabPython -I src/data/roboflow_review.py pull                    # tải nhãn đã rà về

# 3. Dựng dataset (chia theo nguồn) -> dataset/
& $LabPython -I src/data/build_dataset.py --seed 0

# 4. Train -> runs/train/egg_s/ ; chép best.pt sang models/final.pt, results.csv sang docs/train-log.csv
& $LabPython src/train/train.py --epochs 60 --imgsz 640 --batch 16 --name egg_s
#    Hoặc chạy notebooks/train.ipynb trên Kaggle/Colab

# 5. Chọn ngưỡng trên val
& $LabPython src/train/select_threshold.py --weights models/final.pt --data dataset/data.yaml --out docs/val-threshold.csv --write-conf models/conf.txt
& $LabPython src/eval/select_threshold_baseline.py

# 6. Đo test (chỉ chạy khi docs/model-freeze.md khớp sha256 và conf; mỗi cấu hình một lượt)
& $LabPython src/eval/evaluate_test.py --name model --device 0
& $LabPython src/eval/evaluate_test.py --name baseline --device 0

# 7. Chạy app tại http://127.0.0.1:7860
& $LabPython src/app/app.py

# 8. Kiểm định dạng báo cáo
python verify.py
```

**Đường dẫn chính:**
- Dữ liệu: `dataset/` (`data.yaml`, `manifest.csv`, `splits.csv`).
- Weights: `models/final.pt` (sha256 `22f8c55b9011cd236d3bc89956aea95332b31ea04048d61fb2a21411d4f2f8c9`).
- Ngưỡng: `models/conf.txt` (0.70) và `models/baseline_conf.txt` (0.20).
- Log: `docs/train-log.csv`, `docs/val-threshold.csv`, `docs/test-metrics.txt`, `docs/test-metrics-baseline.txt`.
- Ảnh lỗi: `docs/errors/`. Demo: `docs/demo/`.
