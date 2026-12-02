# Nguồn dữ liệu công khai

Ngày tải: 2026-12-02. Chặng 2 (data-curator). Dữ liệu tải về nằm trong `data_raw/public/` (gitignore), không commit.

Các số liệu đếm từ file bằng `python -I src/data/stats_public.py` . Tải lại từng nguồn bằng `python -I src/data/download_roboflow.py --workspace W --project P --version V`.

## Tổng quan

| Nguồn | Ảnh | Ảnh gốc | Box | Box/ảnh TB | License | Ghi chú chính |
|---|---|---|---|---|---|---|
| nust-81sjs / egg_detection_counting v1 | 1056 | 440 | 4902 | 4.64 | CC BY 4.0 | Băng chuyền công nghiệp, trứng trắng, 3–6 quả/ảnh |
| team-celerity / egg-number-detection v1 | 395 | 152 | 1577 | 3.99 | CC BY 4.0 | Số quả ít, mỗi ảnh 3–4 quả |
| Open Images V7 `Egg (Food)` (`/m/033cnk`) | 642 | 642 | 1469 | 2.29 | Annotation CC BY 4.0; ảnh: CC BY 2.0 (Flickr, theo từng ảnh) | Ảnh đời thường, nhiều món đã nấu (xem Nguồn 3) |
| **Tổng** | **2093** | **1234** | **7948** | | | |

Hai nguồn Roboflow đều có một lớp `Egg`. Ảnh gốc không nằm ở nhiều split ở cả ba nguồn (`source_in_multi_split=0`). Split cuối cùng do `labeler` tạo, không lấy từ đây. Số của Open Images (642 ảnh) đếm từ `data_raw/public/openimages_egg/`, xem Nguồn 3.

## Nguồn 1: egg_detection_counting (nust-81sjs)

- **URL:** https://universe.roboflow.com/nust-81sjs/egg_detection_counting
- **Workspace / project / version:** `nust-81sjs` / `egg_detection_counting` / `1` (tạo 2024-06-21, export `yolov8`)
- **License:** CC BY 4.0 (trường `license` của API `GET /nust-81sjs/egg_detection_counting`). Trang Universe trả HTTP 403 với WebFetch nên chưa đối chiếu trên web.
- **Tác giả:** workspace `nust-81sjs` (tên hiển thị không xác nhận được)
- **Ngày tải:** 2026-12-02
- **Thư mục:** `data_raw/public/nust-81sjs__egg_detection_counting__v1/`
- **Lớp gốc:** `Egg` (id 0). Map: `Egg` → `egg`.

| Split | Ảnh | Ảnh gốc | Box | Box/ảnh (min / TB / max) | Nhãn rỗng | Thiếu nhãn |
|---|---|---|---|---|---|---|
| train | 924 | 308 | 4275 | 3 / 4.63 / 6 | 0 | 0 |
| valid | 88 | 88 | 412 | 3 / 4.68 / 6 | 0 | 0 |
| test | 44 | 44 | 215 | 3 / 4.89 / 6 | 0 | 0 |
| **Tổng** | **1056** | **440** | **4902** | **3 / 4.64 / 6** | 0 | 0 |

- **Augment:** tất cả ảnh có `.rf.`. Train có 3 bản cho mỗi ảnh gốc (308 × 3 = 924). Valid và test mỗi ảnh gốc một bản.
- **Bối cảnh:** ảnh mẫu là băng chuyền công nghiệp với trứng trắng xếp hàng, không phải khay, rổ hay bàn bếp. Khoảng cách domain lớn so với ảnh iPad.
- **Phân bố:** 3–6 quả mỗi ảnh. Không có cảnh 0–2 hoặc trên 6 quả.

## Nguồn 2: egg-number-detection (team-celerity)

- **URL:** https://universe.roboflow.com/team-celerity/egg-number-detection
- **Workspace / project / version:** `team-celerity` / `egg-number-detection` / `1` (tạo 2024-03-27, export `yolov8`)
- **License:** CC BY 4.0 (trường `license` của API). Chưa đối chiếu trên trang Universe.
- **Tác giả:** workspace `team-celerity` (tên hiển thị không xác nhận được)
- **Ngày tải:** 2026-12-02
- **Lệnh tải:** `python -I src/data/download_roboflow.py --workspace team-celerity --project egg-number-detection --version 1`
- **Thư mục:** `data_raw/public/team-celerity__egg-number-detection__v1/`
- **Lớp gốc:** `Egg` (id 0). Map: `Egg` → `egg`.

| Split | Ảnh | Ảnh gốc | Box | Box/ảnh (min / TB / max) | Nhãn rỗng | Thiếu nhãn |
|---|---|---|---|---|---|---|
| train | 365 | 122 | 1457 | 3 / 3.99 / 4 | 0 | 0 |
| valid | 30 | 30 | 120 | 4 / 4 / 4 | 0 | 0 |
| test | 0 | 0 | 0 | — | — | — |
| **Tổng** | **395** | **152** | **1577** | **3 / 3.99 / 4** | 0 | 0 |

- **Augment:** train có khoảng 3 bản cho mỗi ảnh gốc (365 ảnh trên 122 ảnh gốc). Valid mỗi ảnh gốc một bản.
- **Trùng nội dung:** 12 cặp file có md5 giống nhau (12 file thừa). Đều nằm trong **cùng split train** và cùng một ảnh gốc, không có cặp nào nằm qua split khác. Có thể bỏ bản trùng khi đọc dữ liệu.
- **Không có split test:** dataset chỉ có train và valid. Test phải lấy từ nguồn khác (user) theo D4.
- **Phân bố:** 3–4 quả mỗi ảnh, ít quả.
- **Bối cảnh (orchestrator xem ảnh):** ảnh xám, cháy sáng, trứng nhìn từ trên xuống trên nền tối. Giá trị cho domain khay/bếp thấp.

## Nguồn 3: Open Images V7 — Egg (Food)

- **URL trang:** https://storage.googleapis.com/openimages/web/download_v7.html (mục bounding box, lớp `Egg (Food)`, LabelName `/m/033cnk`)
- **Lệnh tải:** `python -I src/data/download_openimages.py --out data_raw/public/openimages_egg --max-train 1500 --seed 0 --workers 16`
- **Ngày tải:** 2026-12-02
- **Thư mục:** `data_raw/public/openimages_egg/` (`train/`, `val/`, `attribution.csv`, cache ở `_cache/`)
- **Lớp gốc:** `Egg (Food)` (`/m/033cnk`). Map về lớp `egg` (id 0), mọi box đều là lớp 0.
- **Annotation:** CC BY 4.0 (theo trang Open Images). Nguồn: validation và test v5 (`validation-annotations-bbox.csv`, `test-annotations-bbox.csv`), train v6 (`oidv6-train-annotations-bbox.csv`, ~2.2 GB, đọc stream, chỉ giữ dòng egg).
- **License ảnh:** mỗi ảnh có license riêng, lấy từ metadata `images-with-rotation` (2018_04). Phân bố trong `attribution.csv` (cột `License`): **642/642 ảnh đạt là CC BY 2.0** (`https://creativecommons.org/licenses/by/2.0/`, ảnh Flickr). Không có ảnh CC BY-SA, CC0 hay license khác trong tập này.
- **Tác giả:** cột `Author` trong `attribution.csv`. Đủ tên cho 642/642 ảnh, 471 tác giả khác nhau. Kèm `OriginalURL` để ghi nguồn.
- **Ảnh gốc:** `https://open-images-dataset.s3.amazonaws.com/{split_gốc}/{ImageID}.jpg`, ảnh giữ nguyên kích thước gốc.

### Cách lọc (D7 trong `decisions.md`)

Lọc theo ảnh. Mỗi ảnh chỉ tính vào một lý do loại, theo thứ tự dưới đây. Số liệu đếm trong lần chạy 2026-12-02 (in ra khi `--dry-run` và khi tải).

| Lý do | Train gốc | Validation gốc | Test gốc |
|---|---|---|---|
| Có box `IsGroupOf=1` | 376 | 12 | 57 |
| Có box `IsDepiction=1` (tranh, hoạt hình) | 32 | 2 | 3 |
| `Rotation` khác 0 | 9 | 1 | 4 |
| `Rotation` rỗng (coi là không xác định, loại) | 75 | 5 | 25 |
| Thiếu metadata | 0 | 0 | 0 |
| **Đạt** | **442** | **52** | **148** |

- Train gốc đạt 442 ảnh, nhỏ hơn `--max-train 1500`, nên **không có ảnh nào bị cắt bởi giới hạn**. Chọn ngẫu nhiên với `--seed 0` (hàm `random.Random(0).sample` trên danh sách đã sort).
- Quy định "Rotation rỗng" là cách hiểu của data-curator: loại luôn ô rỗng vì không biết góc xoay. Nếu coi ô rỗng là 0 thì giữ thêm 105 ảnh (75 + 5 + 25). Muốn đổi thì sửa `filter_split` trong script.
- Split dùng: OI `validation` → `val/` (52 ảnh). OI `test` + OI `train` → `train/` (148 + 442 = 590 ảnh). Mỗi ảnh gốc chỉ nằm ở một split (ImageID không trùng).

### Số liệu (đếm từ file)

Lệnh: `python -I src/data/stats_public.py` (dòng `openimages_egg`).

| Split | Ảnh | Box | Box/ảnh (min / TB / max) | Nguồn gốc |
|---|---|---|---|---|
| train | 590 | 1328 | 1 / 2.25 / 48 | 442 train + 148 test |
| val | 52 | 141 | 1 / 2.71 / 22 | 52 validation |
| **Tổng** | **642** | **1469** | **1 / 2.29 / 48** | |

- Nhãn rỗng 0, thiếu nhãn 0, ảnh augment 0 (ảnh gốc, không có `.rf.`).
- Tải: 642 ảnh, 0 lỗi (`_cache/download_errors.csv` chỉ có dòng tiêu đề). Retry 3 lần cho mỗi ảnh, 16 luồng.

### Bối cảnh (orchestrator và data-curator xem mẫu)

Xem 6 ảnh ngẫu nhiên (seed 1) trong `val/` và `train/`. Đây là mẫu nhỏ, chỉ để mô tả, không phải thống kê đủ lớn:

- Trứng sống nằm trong khuôn silicon luộc (poacher) đặt trên mặt inox bồn rửa (val).
- Trứng luộc lòng đào/trứng chần đã bóc vỏ, đặt trên đĩa cam (val).
- Hai trứng trắng nguyên vỏ trên thảm, có lông vũ (train). Không phải khay hay bếp.
- Hai trứng trắng nguyên vỏ trong ổ rơm/cành khô trên bệ cửa (train). Gần với trứng trong tổ, không phải khay hay rổ.
- Trứng ốp la trên chảo gang có bít tết (train). Trứng đã nấu.
- Ramen với nửa quả trứng luộc (train). Trứng đã nấu, trong món ăn.

Ước lượng (6 mẫu, chưa đủ lớn để tin cậy): khoảng **một nửa** ảnh là trứng đã nấu hoặc trứng trong món ăn (ốp la, trứng chần, trứng luộc trong ramen). Phần còn lại là trứng nguyên vỏ ở khay, ổ, nhưng không có cảnh khay trứng hay rổ đúng nghĩa. Tỉ lệ thật phải đo bằng cách rà toàn bộ 642 ảnh.

### Bước lọc CLIP (D9)

Lệnh: `python -I src/data/filter_openimages_clip.py --root data_raw/public/openimages_egg` (venv `ai20k-day18`, GPU, model `openai/clip-vit-large-patch14`, fp16).

- Zero-shot, softmax trên 4 prompt. Giữ ảnh (keep=1) nếu prompt 0 "whole raw eggs in their shells" có xác suất lớn nhất **và** ≥ 0.5. Không xoá ảnh. Kết quả ở `data_raw/public/openimages_egg/clip_filter.csv` (file, split, p0..p3, keep). Labeler đọc cột `keep`.
- Lần 1 chạy với prompt 1 "cooked egg dish, fried egg, boiled egg cut in half, or eggs in food", prompt 2 "painted or decorated easter egg", prompt 3 "drawing or toy egg": giữ 78/642.
- Lần 2 (chỉnh một lần, lý do: lưới kiểm tra lần 1 còn trứng nhồi (deviled) và tranh vẽ): prompt 1 thêm "deviled or stuffed eggs", prompt 2 thêm "drawn-on", prompt 3 thêm "illustration, cartoon". Đổi quyết định của 35 ảnh so với lần 1. **Giữ lần 2 làm kết quả cuối**: giữ 77/642.
- Kết quả cuối: **train 71/590 ảnh, 311 box**; **val 6/52 ảnh, 40 box**; tổng **77 ảnh, 351 box**. Đếm từ `clip_filter.csv` và `train|val/labels/`. Ngưỡng p0 của ảnh giữ lại từ 0.50 đến 0.99.

**Độ chính xác của bộ lọc (ước lượng từ lưới 24 ảnh giữ lại, seed 0):** khoảng 50–65% ảnh giữ lại là trứng nguyên vỏ chưa nấu. Lỗi còn lại:
- trứng nhồi (deviled eggs), nửa trứng luộc, trứng luộc đã bóc vỏ, trứng trong món ăn;
- tranh và trứng vẽ mặt (cartoon) vẫn có p0 ≥ 0.5;
- trứng vỡ vỏ, lòng đỏ trong bát (không phải trứng nguyên vỏ).

Lưới bỏ (24 ảnh, lần 2) có vài trứng sống nguyên vỏ bị loại nhầm (ví dụ trứng trong cốc đong, trứng trên lưng chồn). Ngưỡng 0.5 không tách được hai nhóm: ảnh đúng và sai đều có p0 trong khoảng 0.5–0.98. Vì vậy **bộ lọc CLIP zero-shot không đủ sạch để dùng mà không rà**. Cần user hoặc labeler rà 77 ảnh giữ lại (lưới `docs/label-review/oi-filter-kept.jpg`) trước khi dùng cho train.

Lưới kiểm tra: `docs/label-review/oi-filter-kept.jpg`, `docs/label-review/oi-filter-dropped.jpg` (24 ảnh, seed 0, thumbnail 200px).

Hệ quả cho bài toán đếm trứng (D1): nguồn này có nhiều trứng đã nấu, không khớp với trứng sống và nguyên vỏ trong khay, rổ hoặc bàn bếp. Vì vậy cần lọc bỏ ảnh món ăn đã nấu.

**Kết quả cuối (D9, D10):** lọc CLIP còn 77 ảnh, orchestrator rà tay giữ lại **50 ảnh trứng nguyên vỏ** (train 45 / 248 box, val 5 / 38 box). Danh sách: `docs/data/openimages_orchestrator_review.csv`; attribution của 50 ảnh: `docs/data/openimages_attribution_used.csv`. Do chỉ còn 50 ảnh, Open Images thực tế là nguồn bổ sung về bối cảnh (bếp, khay giấy, ổ rơm); phần lớn ảnh train vẫn là nust.

## Nguồn đã xét và loại

| Nguồn | Kết quả | Lý do |
|---|---|---|
| jagadeesh97 / egg-count-detection-1-t6mxp (v1) | Không tải | License CC BY 4.0, 4896 ảnh (vượt 1500), lớp `Egg`, 8149 box. Trung bình 8149 / 4896 ≈ 1.7 quả mỗi ảnh (tính từ số liệu API), không phù hợp bài đếm nhiều quả. |
| nust-ru87z / egg-counter2 (v1) | Đã tải rồi xoá | License CC BY 4.0 (API). v1 chỉ 223 ảnh (93 ảnh gốc), lớp tên `GE` chưa rõ nghĩa, ảnh mẫu là camera công nghiệp không thấy trứng, có 1 ảnh trùng md5. Các version lớn hơn (v2–v4, khoảng 8800 ảnh) vượt giới hạn. |
| matteo-rucco-lkxmg / egg-counting-bb (v1) | Đã tải rồi xoá (orchestrator) | README của dataset ghi "Mosquitoes-eggs are annotated": đây là **trứng muỗi**, không phải trứng gà. |
| yolo-omwe2 / egg-detection-3u1oe | Loại | Project loại classification, 0 ảnh, 0 version. Không phải object detection. |

## Việc còn lại

- Các nguồn Roboflow không có bối cảnh khay, rổ hay bàn bếp. OI có ảnh đời thường nhưng nhiều ảnh là trứng đã nấu (xem Nguồn 3). Ảnh user (`data_raw/own/`) vẫn là nguồn đúng bối cảnh nhất.
- Với OI: rà thủ công các ảnh để đo tỉ lệ trứng đã nấu, và xác nhận license CC BY 2.0 trên trang Flickr của từng ảnh nếu cần ghi đầy đủ.
- Trang Universe trả 403 với WebFetch. Cần mở bằng trình duyệt để đối chiếu license và tác giả của cả hai nguồn.
