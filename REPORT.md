# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603332
Link fork GitHub: https://github.com/pvd2201/K5-L2L3-Lab-Day18-PhamVanDuong-2A202603332-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test (24 ảnh) | 92 | 22 | 101 | 12 | 1 | 30 |
| train (30 ảnh) | 133 | 14 | 134 | 9 | 4 | 34 |

Tôi rà từng ảnh theo quy tắc trong GUIDE. Lỗi gặp nhiều nhất của YOLO26x là gán `car` cho nắp capo xe của chính mình ở mép dưới ảnh: các box rộng cả ảnh, kiểu y ≈ 268–300. Lỗi này lặp lại ở rất nhiều ảnh train như `r047`, `r054`, `r056`, `r060`, `r061`, `r062`, `r067` và cả ảnh test `r019`, `r030`. Tôi xóa hết các box này, nên số box bị xóa lớn.

Lỗi thứ hai là gán `person` cho người đang đi xe đạp. Tôi xóa các box này ở `r018`, `r025`, `r031`, `r033`, `r034` vì quy tắc bỏ người đang đi xe. Ngoài ra tôi xóa các box thừa ở cụm xe đậu đông (`r028` từ 17 còn 10 box, `r032` từ 11 còn 8 box) và chỉnh lại box cho sát phần nhìn thấy, ví dụ xe bị che ở `r020`, `r024`, `r064`.

Lỗi bỏ sót ít hơn. Ở `r058`, tôi thêm hai người đứng chờ ở vỉa hè bên phải mà model bỏ qua. Ở `r053`, tôi thêm một xe con ở giữa ảnh.

Trường hợp khó quyết định nhất là `r031`. Ở giữa ảnh có một chiếc xe to, box `car` (259, 136) – (282, 164) px, nằm trong bóng râm nên khó thấy rõ hình dáng. Từ ảnh khó phân biệt đây là xe buýt (theo quy tắc phải bỏ) hay xe tải (theo quy tắc gán `car`). Tôi quyết định coi đây là xe tải và gán lớp `car`. Nếu thật ra đó là xe buýt, box này là nhãn thừa trong tập test: model nào không phát hiện chiếc xe này sẽ bị tính là bỏ sót một `car`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.6 | 68.1 | 19.2 | 84.0 |
| synth_only | 34.4 | 45.9 | 22.9 | 95.5 |

`synth_only` đạt 95.5 AP50 trên 24 ảnh mô phỏng nhưng chỉ còn 34.4 trên 24 ảnh thật, nên domain gap là 61.1 điểm. Recall trên ảnh thật chỉ 28.9%. Theo `results/synth_only_misses.jpg`, model bỏ sót 64 car và 17 person. Nặng nhất là `r020` (sót 10/13 vật, chủ yếu là xe nhỏ đậu dọc đường xa) và `r028` (sót 10/10, gồm xe đậu sát mép phải và 4 người đứng xa). Ngoài ra là `r015` và `r026`: xe con bị che một phần, người đứng trong bóng cây trên vỉa hè.

`real_only` chỉ có 30 ảnh nhưng vẫn tốt hơn với 43.6 AP50 thật. Model này vẫn sót nhiều ở `r024` và `r028` (`results/real_only_misses.jpg`). Person là lớp yếu nhất ở cả hai baseline.

Khác biệt rõ nhất giữa hai domain nằm ở cỡ vật và cách chụp. Ảnh CARLA có nhiều người đứng gần camera, to và rõ, chụp từ góc thấp. Ảnh thật có người nhỏ, ở xa, thường nằm trong bóng cây. Ngoài ra, ảnh mô phỏng có màu phẳng, sạch, không có nắp capo và vệt lóa kính chắn gió như ảnh thật. Xe buýt CARLA cũng xuất hiện lặp lại rất nhiều trong ảnh synthetic.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt đều dùng 400 bước, imgsz 480, freeze 10 và seed 0, nên chỉ khác nhau ở dữ liệu và augmentation. Ảnh mô phỏng được lấy ngẫu nhiên theo seed từ 448 ảnh. Tôi không dùng `synth.exclude`. Bộ lọc duy nhất là bỏ ảnh đêm (`night` 0), bắt đầu từ `thu4` và giữ nguyên ở `thu5`, `thu6`.

**thu1 (30 thật + 200 synth).** Giả thuyết: ảnh mô phỏng bổ sung nhiều person và car cho tập 30 ảnh thật ít ỏi. Kết quả: AP50 thật đạt 53.0 (+9.4 so với `real_only`). Person tăng mạnh từ 19.2 lên 32.0, car tăng từ 68.1 lên 73.9. Quyết định: thử giảm số synth xem tỉ lệ ảnh thật cao hơn có tốt hơn không.

**thu2 (30 thật + 100 synth).** Giả thuyết: ít synth hơn thì ảnh thật chiếm phần lớn hơn trong mỗi batch. Kết quả: AP50 49.8, thấp hơn `thu1` 3.2 điểm, chủ yếu do person giảm (25.4). Với chỉ 22 person trong tập test, chênh lệch này có thể là nhiễu, nhưng chiều hướng cho thấy nhiều synth hơn giúp lớp person. Quyết định: giữ `thu2` làm nền để đo riêng từng augmentation, vì lượt này train nhanh hơn.

**thu3 (thu2 + `fliplr` 0.5, augmentation đơn giản).** Giả thuyết: cảnh đường gần như đối xứng trái–phải, nên lật ngang tăng đa dạng mà box vẫn đúng. Trong `results/thu3_batch.jpg`, box vẫn ôm sát vật sau khi lật. Kết quả: AP50 48.0, giảm 1.8 so với `thu2`, nằm trong mức nhiễu. Quyết định: lật ngang không giúp rõ rệt, nhưng tôi giữ nó và thử lọc dữ liệu synth.

**thu4 (thu3 + `synth.night` 0).** Giả thuyết: 24 ảnh thật đều chụp ban ngày, nên bỏ ảnh đêm sẽ thu hẹp domain gap. Vẫn dùng 100 ảnh synth, giờ chỉ lấy từ ảnh ban ngày. Kết quả: AP50 46.9, gần như không đổi so với `thu3`. Quyết định: lọc theo thời tiết hoặc giờ không phải nút thắt. Vấn đề nằm ở cỡ vật và màu sắc, nên tôi chuyển sang augmentation nâng cao.

**thu5 (thu4 + `mosaic` 1.0, nâng cao).** Giả thuyết: ghép 4 ảnh tạo nhiều vật nhỏ và bối cảnh trộn thật/synth, giúp tăng recall vật nhỏ. Trong `results/thu5_batch.jpg`, ảnh thật `r046` và `r059` được ghép cạnh ảnh CARLA. Nhiều người synth bị cắt ở mép ô ghép, chỉ còn box rất nhỏ ở cạnh dưới, ví dụ ô `val-s-03-0002`. Đây là box khó và đôi khi gần như không còn thấy người. Kết quả: AP50 50.6 (+3.7 so với `thu4`), car đạt 77.4, cao nhất trong các lượt. Recall 60.5% cũng cao nhất, nhưng person chỉ 23.7.

**thu6 (thu4 + `offline.style` "hist", 1 bản sao cho mỗi ảnh synth, nâng cao).** Giả thuyết: mượn phân bố màu của ảnh thật cho ảnh synth sẽ giảm khác biệt màu sắc. Trong `results/thu6_augmented.jpg`, ảnh sau biến đổi tối hơn, tương phản mạnh, trời xanh đậm và có nhiễu ở vùng sáng. Vật thể và box không đổi vị trí, nhưng ảnh trông không giống ảnh thật hơn bao nhiêu. Kết quả: AP50 49.7 (+2.8 so với `thu4`), car 76.9, person 22.5. Lượt này có 230 ảnh/epoch nên mỗi ảnh được thấy ít lần hơn. Quyết định: style hist và mosaic đều giúp car nhưng không giúp person. Hướng tốt nhất vẫn là số lượng synth, nên tôi quay về nền `thu1` để kết hợp và thử thêm một mức số lượng.

**thu7 (thu1 + `mosaic` 1.0, kết hợp hai thay đổi có ích).** Giả thuyết: 200 synth giúp person, mosaic giúp car, nên ghép lại sẽ vượt `thu1`. Trong `results/thu7_batch.jpg`, cả 8 ô đều là ảnh synth vì ảnh thật chỉ chiếm 30/230. Mosaic tiếp tục cắt người ở mép ô thành box rất nhỏ, ví dụ ở cạnh trên của `val-s-04-0006` và `train-s-02-0009`. Kết quả: AP50 53.2, chỉ hơn `thu1` 0.2 điểm (car 74.1, person 32.4). Recall giảm từ 59.6 xuống 56.1. Quyết định: lợi ích của mosaic ở `thu5` không cộng thêm khi đã có 200 synth. Mức chênh 0.2 điểm coi như bằng nhau.

**thu8 (thu1 với 300 synth).** Giả thuyết: từ 100 lên 200 synth làm person tăng mạnh, vậy 300 có thể tăng tiếp. Tôi không lọc thêm, vì `min_person` 1 vẫn giữ cả 448 ảnh, còn `min_person` 2 chỉ còn 11 ảnh. Kết quả: AP50 giảm còn 50.5, person giảm từ 32.0 xuống 25.3, car tăng nhẹ lên 75.8. Quyết định: khi ảnh thật chỉ còn 30/330 (9%), model nghiêng về domain mô phỏng (AP50 synth 99.8). Khoảng 200 synth là điểm cân bằng tốt nhất trong ba mức 100/200/300 đã thử.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.6 | 68.1 | 19.2 | 58.8 | 72.0 | 84.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.4 | 45.9 | 22.9 | 28.9 | 78.6 | 95.5 |
| thu7 | 30+200+0 | 400 | 480 | 10 | 53.2 | 74.1 | 32.4 | 56.1 | 80.0 | 98.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.0 | 73.9 | 32.0 | 59.6 | 81.0 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 50.6 | 77.4 | 23.7 | 60.5 | 75.0 | 99.8 |
| thu8 | 30+300+0 | 400 | 480 | 10 | 50.5 | 75.8 | 25.3 | 57.9 | 80.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.8 | 74.1 | 25.4 | 58.8 | 80.7 | 100.0 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 49.7 | 76.9 | 22.5 | 60.5 | 75.0 | 99.7 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.0 | 71.0 | 25.0 | 58.8 | 77.0 | 99.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 46.9 | 69.1 | 24.8 | 57.0 | 76.5 | 99.7 |

Cấu hình đã chọn: **thu7** (30 ảnh thật + 200 synth + mosaic 1.0). Lượt này đạt 53.2 AP50 trên 24 ảnh thật, cao hơn `real_only` 9.6 điểm (43.6 → 53.2). Cải thiện đến từ cả hai lớp: car +6.0, person +13.2. `thu1` (53.0) gần như ngang bằng, nên lợi ích thực sự đến từ việc trộn khoảng 200 ảnh synth chứ không phải từ mosaic.

Kết luận chính: trộn ảnh mô phỏng với ảnh thật có ích rõ ràng. Mọi lượt trộn đều vượt `real_only` từ 3.3 đến 9.6 điểm, trong khi chỉ dùng ảnh mô phỏng thì kém hơn 9.2 điểm vì domain gap 61.1. Số lượng synth có điểm tối ưu: 100 → 200 → 300 cho AP50 lần lượt 49.8 → 53.0 → 50.5. Quá nhiều synth làm ảnh thật bị lấn át. Các augmentation (lật ngang, bỏ ảnh đêm, mosaic, đổi màu theo histogram) chỉ dao động trong khoảng ±4 điểm. Mosaic và style hist cải thiện car, nhưng không cải thiện person.

Giới hạn của bằng chứng: cấu hình được chọn bằng chính 24 ảnh thật dùng để so sánh, nên con số 53.2 có xu hướng lạc quan, vì tôi đã chọn lượt cao nhất trong 8 lượt. Tập test chỉ có 22 person, nên một box đúng hoặc sai làm person AP50 thay đổi vài điểm. Mỗi cấu hình cũng chỉ chạy một seed, và seed còn đổi cả nhóm ảnh synth được chọn. Vì vậy chênh lệch 0.2 điểm giữa `thu7` và `thu1`, hay dưới khoảng 3–4 điểm giữa `thu2`–`thu6`, chưa đủ để kết luận cấu hình nào tốt hơn. Chạy lại `thu1` và `thu7` với seed 1–2 là bước nên làm tiếp để kiểm chứng.
