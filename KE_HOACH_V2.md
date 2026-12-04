# Kế hoạch PiPER v2: học bắt chước (imitation learning)

v1 (tag `v1.0`) điều khiển bằng code viết tay: IK, nhận dạng màu HSV, luật xử lý từng tình huống. v2 thay phần điều khiển bằng một mạng nơ-ron học từ dữ liệu: đầu vào là ảnh hai camera và góc khớp, đầu ra là lệnh khớp. v1 làm "thầy" sinh dữ liệu.

**Mục tiêu:** policy học được tự xếp tháp 3 cốc trong MuJoCo, tỉ lệ thành công gần v1, và có đường chuyển sang PiPER thật.

## Lựa chọn kỹ thuật

| Hạng mục | Chọn | Lý do |
|---|---|---|
| Thuật toán | ACT (Action Chunking with Transformers) | Hợp với thao tác nhiều bước, ít dữ liệu (vài trăm lượt). Dự đoán cả chuỗi lệnh nên mượt hơn dự đoán từng bước. Phương án dự phòng: Diffusion Policy. |
| Thư viện | LeRobot (Hugging Face) | Có sẵn ACT, Diffusion Policy, định dạng dữ liệu chuẩn, và hỗ trợ PiPER thật. |
| Đầu vào | Ảnh trên cao 240×320, ảnh cổ tay 120×160, 7 giá trị khớp (6 khớp + ngón) | Hai góc nhìn: trên cao để tìm cốc, cổ tay để căn khi gắp. |
| Đầu ra | 7 lệnh: 6 góc khớp mục tiêu + lệnh ngón, 10 Hz | Giữ nguyên servo tích phân của v1 phía dưới. |
| Máy train | Server / cloud GPU | |

## Các bước

### Bước 1. Thu dữ liệu từ v1 (đã có script)

- Script: `bai_hoc_bat_chuoc/thu_du_lieu.py`. Ghi 10 Hz, chỉ lưu lượt thành công, bỏ đoạn tự hiệu chỉnh.
- Lượt đầu: 300 lượt, 30% có cốc đổ sẵn. Khoảng 1 giờ trên máy Windows, khoảng 5 GB.
- Kiểm tra: phân bố vị trí cốc phủ đều khu làm việc; xem lại vài lượt bằng video.

**Xong khi:** có ít nhất 250 lượt thành công.

### Bước 2. Chuyển dữ liệu sang định dạng LeRobot

- Script `chuyen_lerobot.py`: đọc các file `.npz`, ghi `LeRobotDataset` (`observation.images.tren`, `observation.images.cotay`, `observation.state`, `action`).
- Chia tập: 90% train, 10% kiểm tra.

**Xong khi:** LeRobot đọc được dữ liệu, phát lại được một lượt.

### Bước 3. Train ACT trên server

- Cấu hình ban đầu: chunk 50 bước (5 s), backbone ResNet18, khoảng 100 000 bước train.
- Theo dõi loss trên tập kiểm tra. Lưu checkpoint định kỳ.
- Ước tính: vài giờ trên một GPU loại A100 hoặc RTX 4090.

**Xong khi:** loss tập kiểm tra không còn giảm.

### Bước 4. Chạy policy trong MuJoCo và đo

- Script `chay_policy.py`: mỗi 0.1 s chụp hai ảnh, đọc khớp, gọi policy, gửi lệnh qua servo của v1.
- Đo trên các seed **chưa dùng để thu dữ liệu**, cùng seed với v1 để so cell-by-cell.
- Chỉ số: tỉ lệ xếp xong tháp, thời gian mỗi lượt, lý do trượt.

**Xong khi:** có bảng so sánh v1 và v2 trên cùng 50 seed.

### Bước 5. Cải thiện (lặp lại bước 1 đến 4)

Làm theo thứ tự, chỉ làm khi bước 4 cho thấy cần:

1. Thêm dữ liệu nếu policy trượt ở vùng ít dữ liệu.
2. Ngẫu nhiên hoá hình ảnh khi thu dữ liệu (ánh sáng, màu bàn, vị trí camera lệch vài mm) để policy bền hơn và gần robot thật hơn.
3. Thêm lượt có "phá" giữa chừng (dời cốc, làm đổ cốc) để policy học cách phục hồi.
4. DAgger: chạy policy, khi policy đi sai thì dùng v1 ghi lại hành động đúng từ trạng thái đó, thêm vào dữ liệu.

### Bước 6. Đưa vào demo

- Thêm `--v2` cho `demo/demo_live.py --piper`: cùng cảnh, cùng phím phá, robot do policy điều khiển.
- Bảng so sánh v1 và v2 cho khách.

## Rủi ro

| Rủi ro | Ảnh hưởng | Cách giảm |
|---|---|---|
| v1 có đoạn đứng yên để chụp ảnh, và các quyết định rẽ nhánh theo nhận dạng | Policy bị lẫn: cùng hình ảnh nhưng lúc đứng, lúc đi | Chunk dài (ACT); nếu vẫn kẹt, cắt bớt đoạn đứng yên khi chuyển dữ liệu |
| Policy chưa thấy tình huống phá giữa chừng | Không tự phục hồi khi khách phá | Bước 5.3 và DAgger |
| Ảnh mô phỏng khác ảnh camera thật | Policy train trong mô phỏng chạy kém trên robot thật | Ngẫu nhiên hoá hình ảnh; trên robot thật cần thu thêm dữ liệu thật (teleop) để tinh chỉnh |
| Sai số encoder trên robot thật | Lệnh khớp lệch | Giữ bước tự hiệu chỉnh của v1 trước khi chạy policy |
| Dữ liệu lớn (vài GB) | Chép lên server chậm | Thu dữ liệu ngay trên server (script chạy headless với `MUJOCO_GL=egl`) |

## Chưa làm trong v2

- Học tăng cường (RL).
- Policy điều khiển tay tự dựng 6DOF (chỉ làm cho PiPER).
- Mô hình ngôn ngữ và thị giác (VLA) nhận lệnh bằng lời.
