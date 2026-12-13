# GauCon — phát hiện người cực nhỏ trên biển, không cần NMS

Đồ án nghiên cứu: dạy một detector 2,4 triệu tham số tìm người bơi chỉ cao 2–20 pixel trong ảnh hàng không, đủ nhẹ để chạy trên UAV cứu hộ.

[![Paper](https://img.shields.io/badge/paper-main.tex-blue)](paper/main.tex)
[![Report](https://img.shields.io/badge/báo_cáo-đồ_án-orange)](docs/report/course_report_vi.pdf)

![Pipeline của GauCon và DW-TAL](docs/readme/pipeline.png)

## Vấn đề

Ảnh hàng không tìm kiếm cứu nạn chụp người bơi từ xa. Trong bộ TinyPerson, 64,9% người chỉ rộng dưới 20 pixel và 17% dưới 8 pixel. Ở kích thước đó người tan vào sóng và ánh mặt trời.

Hai khó khăn đi kèm. Thứ nhất, khi một hộp chỉ lệch một hai pixel, IoU sụp gần về 0, nên mọi ngưỡng dựa trên IoU đều mất tác dụng. Thứ hai, các detector một giai đoạn hiện đại như YOLO26 hay RT-DETR bỏ được bước lọc NMS nhờ nhánh gán nhãn one-to-one, nhưng nhánh đó lại yếu đúng ở chỗ này: mỗi ô chỉ tự hồi quy hộp của mình, không nhìn sang ô bên cạnh, nên hai người bơi sát nhau dễ sinh ra hộp trùng.

## Cách tiếp cận

![Kiến trúc GauCon trên các tầng P2 và P3](docs/readme/arch.png)

**GauCon** chỉ gắn vào hai tầng `P2` (stride 4) và `P3` (stride 8) — nơi người 4–20 pixel còn để lại tín hiệu. Mỗi hộp dự đoán được nâng thành một phân phối Gauss 2D. Tám ô lân cận trong cửa sổ 3×3 và ô cha ở tầng trên được đưa về cùng hệ tọa độ, so sánh bằng khoảng cách Wasserstein chuẩn hóa theo phương sai cục bộ, rồi nội suy có giảm chấn về barycenter. Nhánh phân loại dùng quan hệ lân cận để điều chỉnh logit qua một MLP không có BatchNorm: phần lớn ô ở tầng P2 là nền nước, nên BatchNorm sẽ kéo thống kê running về phía nhiễu sóng và làm bùng false alarm.

**DW-TAL** là phần huấn luyện. Bước chọn ứng viên dương dùng độ tương đồng Wasserstein có cổng theo kích thước (ngưỡng 20 pixel), còn mục tiêu phân loại thì được hiệu chuẩn lại theo IoU thật thay vì theo độ tương đồng Gauss rộng. Chưng cất phân phối hộp từ nhánh đa mẫu chỉ chạy khi huấn luyện và bị cắt bỏ trước khi triển khai.

Toàn bộ phần thêm vào tốn 714 tham số, tức 0,030% tổng tham số sau hợp nhất.

## Kết quả

80 epoch, khởi tạo COCO, batch 16, seed 42, GPU NVIDIA L4. Đánh giá trên 786 ảnh test của TinyPerson, một lớp person. Tiled dùng NMS để ghép các lát cắt; full-frame chạy một lượt 1280×1280 không NMS.

| Chỉ số | Base | + NWD | + GauCon |
|---|---:|---:|---:|
| Tiled AP50 (all) | 45,58 | 48,45 | **48,96** |
| Tiled AP75 (all) | 6,40 | 6,09 | **7,16** |
| Tiled AP50 (tiny1) | 25,10 | 27,91 | **28,09** |
| Full-frame AP50 (all) | 43,08 | 43,24 | **44,78** |
| Full-frame AP75 (all) | 4,44 | 4,13 | **5,31** |
| Tham số | 2.401.660 | 2.401.660 | 2.402.374 |

So với Base ở chế độ tiled, GauCon tăng 3,38 điểm AP50 và giảm 8,3% false positive nền (15.060 so với 16.422). Ở chế độ full-frame không NMS, GauCon vượt cả Base + Soft-NMS hậu xử lý (43,37).

![Ảnh định tính trên tập test](docs/readme/qualitative.png)

Trong cảnh chọn lọc này có 5 người thật (xanh lá): Base tìm được 2, NWD không tìm được ai, GauCon tìm đủ 5. Ảnh bãi biển đông người vẫn còn false positive nền.

## Giới hạn

Phần này quan trọng hơn phần kết quả.

- Mỗi cấu hình mới chạy một lần với seed 42. Chưa đo biến thiên giữa các seed, nên chênh lệch 0,5 điểm giữa GauCon và NWD không nên đọc như một kết luận chắc chắn.
- Chưa có ablation tách riêng đóng góp của từng thành phần trong GauCon.
- GauCon thua NWD ở nhóm `tiny1` trong giao thức full-frame.
- Bootstrap lấy mẫu theo ảnh, chưa mô hình hóa tương quan giữa các khung hình cùng một video.
- Khoảng tin cậy 95% của lợi thế AP50 so với NWD chưa tách biệt rõ ở cả hai giao thức.
- Số đo FPS chỉ chạy một phiên cho Base/NWD, nên chênh lệch tốc độ nằm trong nhiễu giữa các phiên GPU, không phải kết luận về kiến trúc.

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `src/tinydet/modules/lgt_detect.py` | Đầu phát hiện GauCon |
| `src/tinydet/models/ultralytics.py` | Tích hợp DW-TAL và các hàm mất mát |
| `configs/model/yolo26n_p2_lgt_v2.yaml` | Cấu hình model |
| `configs/experiment/paper_fast/` | Cấu hình chiến dịch 80 epoch |
| `paper/` | Bài báo LaTeX (WACV) và hình |
| `docs/report/` | Báo cáo đồ án tiếng Việt, trạng thái thí nghiệm |
| `scripts/` | Chuẩn bị dữ liệu, đánh giá, dựng báo cáo, vẽ hình |
| `launch_campaign.py` | Chạy chiến dịch trên Modal |

## Chạy thử

Huấn luyện cần CUDA. `train.py` và `tinydet.training.trainer.train` từ chối chạy trên CPU có chủ đích.

Kiểm tra code trên máy local (CPU):

```bash
uv sync --extra cpu --group dev
uv run --extra cpu --group dev ruff check .
bash scripts/run_gpu.sh --config configs/experiment/paper_fast/tp80_yolo26n_lgt.yaml --dry-run
```

Chạy một lệnh trên Colab hoặc Kaggle — script tự cài `uv`, tự tải dataset từ Hugging Face kèm kiểm tra SHA-256, chạy preflight, đồng bộ W&B, và tự resume nếu phiên bị ngắt:

```bash
git clone git@github.com:longqt321/TinyPerson.git && cd TinyPerson
bash scripts/run_gpu.sh --config configs/experiment/paper_fast/tp80_yolo26n_lgt.yaml
```

Cần secret `WANDB_API_KEY` (và `HF_TOKEN` nếu repo dataset chuyển sang private). Trên Modal:

```bash
modal run -d launch_campaign.py::main
modal run launch_campaign.py::fetch
```

Dựng lại báo cáo đồ án cần Pandoc, LibreOffice, `pdfinfo`, Times New Roman:

```bash
uv run --with python-docx --with lxml python scripts/build_dut_report.py
```

## Đọc thêm

- Bài báo tiếng Anh: [paper/main.tex](paper/main.tex)
- Báo cáo đồ án tiếng Việt: [docs/report/course_report_vi.pdf](docs/report/course_report_vi.pdf)
- Trạng thái thí nghiệm và provenance: [docs/report/00_state.md](docs/report/00_state.md) — file này dừng ở ngày 2026-11-29, số liệu GauCon trong đó là biến thể `+β_box`; bảng trong README và trong paper là cấu hình mặc định mới hơn.

## Ghi công

Dựa trên TinyPerson (Yu et al., WACV 2020) và YOLO26 của Ultralytics. Toàn bộ số liệu trong repo này do tôi huấn luyện và đánh giá; không có kết quả nào lấy từ bài báo khác.
