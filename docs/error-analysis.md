# Phân tích lỗi trên test

Nguồn số liệu: `docs/test-metrics.txt`, `docs/test-per-image.csv` (model), `docs/test-metrics-baseline.txt`, `docs/test-per-image-baseline.csv` (baseline). Test gồm 11 ảnh `cho_khac` (25 box). Ảnh vẽ: box dự đoán màu đỏ kèm conf, box nhãn màu xanh lá, góc trái ghi `pred N / gt M`.

Model fine-tune (conf = 0.70) chỉ sai **2/11 ảnh** (cùng chiều: đếm thiếu 1, FP = 0, FN = 2). Vì vậy phân tích dưới đây gồm toàn bộ lỗi của model (2 ảnh) và thêm lỗi duy nhất của baseline zero-shot (1 ảnh), ghi rõ là baseline. Tổng 3 ảnh lỗi. Các ảnh còn lại đều đếm đúng.

## Lỗi 1 · model · `own_cho_khac_06` (pred 2 / gt 3, FN = 1)
![](errors/err_01.jpg)

Ba quả trứng nằm sát nhau trên mặt bàn, quả ở giữa bị quả bên trái che gần hết nên chỉ lộ phần phía trên-bên phải. Model chỉ xuất hai box (conf 0.83 và 0.87), box của quả bị che không có ứng viên nào đạt ngưỡng 0.70. Đây là lỗi che khuất giữa các quả trứng cùng màu trắng, kèm nền gỗ và phản chiếu của màn hình làm tương phản kém.

## Lỗi 2 · model · `own_cho_khac_07` (pred 2 / gt 3, FN = 1)
![](errors/err_02.jpg)

Hai quả đặt cạnh nhau và quả thứ ba nằm phía sau, bị hai quả trước che phần lớn, chỉ thấy một mảng nhỏ ở trên. Hai box dự đoán (0.81 và 0.80) ôm hai quả phía trước, quả sau không có box nào đạt 0.70. Quả sau cùng màu kem với hai quả trước nên không có ranh giới rõ để tách ra. Cả hai lỗi của model cùng một kiểu: trứng bị che, xếp chồng 3 quả; không có lỗi thừa (FP = 0).

## Lỗi 3 · baseline · `own_cho_khac_02` (pred 1 / gt 3, FN = 2)
![](errors/baseline_err_01.jpg)

Trứng trắng nhỏ trên bậc gỗ tối bóng, có phản chiếu ngay dưới mỗi quả. YOLO-World (conf 0.20) chỉ giữ một quả ở góc trên-trái với conf 0.22, sát ngưỡng; hai quả còn lại (một quả ở giữa trên, một quả ở dưới phải) bị loại. Nguyên nhân hợp lý: quả nhỏ trong khung hình rộng, nền gỗ tối, vùng sáng và phản chiếu làm điểm số zero-shot thấp. Trên ảnh này model fine-tune đếm đúng 3/3, tức fine-tune giúp ở cảnh trứng nhỏ trên nền bóng; ngược lại baseline đếm đúng hai ảnh 06 và 07 mà model sai.

## Nhận xét chung và giới hạn
- Hai lỗi của model đều là trứng bị che; một giả thuyết (chưa kiểm vì test chỉ đo một lượt) là ngưỡng conf 0.70, chọn trên val, hơi cao với quả bị che nên cắt mất quả có điểm thấp. Không đổi ngưỡng sau khi thấy test.
- Test chỉ 11 ảnh, 25 box: một ảnh sai đổi exact-count accuracy 0.09, nên khác biệt giữa model (0.82) và baseline (0.91) là một ảnh, không có ý nghĩa thống kê.
- Nhãn test xuất phát từ nhãn nháp của YOLO-World rồi được user rà, nên baseline có lợi (mAP50 baseline 1.000 trên test là dấu hiệu nhãn trùng khớp với box của chính nó).
- Không phát hiện lỗi nhãn test khi xem các ảnh trên (các box xanh lá ôm đúng quả).
