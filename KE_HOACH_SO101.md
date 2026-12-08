# Kế hoạch: học bắt chước cho SO-101 (ACT trước, VLA sau)

Policy học từ dữ liệu: đầu vào là **ảnh camera + góc khớp**, đầu ra là lệnh khớp. Chương trình viết tay `bai_so101/gap_khoi.py` (gắp đặt 97/100) làm "thầy" sinh dữ liệu trong MuJoCo.

Đi hai giai đoạn:

1. **ACT** (làm trước): một policy cho một việc cố định, "gắp khối đặt vào ô đích". Nhỏ (~80M tham số), cần ít dữ liệu, có thể train trên máy này.
2. **VLA (SmolVLA)** (làm sau, khi cần ra lệnh bằng lời): một policy làm nhiều việc theo câu lệnh. Dùng lại toàn bộ đường ống dữ liệu của giai đoạn 1.

**Mục tiêu giai đoạn 1:** ACT gắp đặt thành công ≥ 80% trên 50 vị trí khối chưa có trong dữ liệu, trong MuJoCo.

## Hiện có

| Phần | Trạng thái |
|---|---|
| Thầy gắp-đặt `gap_khoi.py` (khối vuông/trụ 2,5 cm, vị trí + góc ngẫu nhiên) | Xong, 97/100 |
| Teleop leader–follower `hai_tay.py` | Xong (leader chạy theo kế hoạch, chưa cho người lái) |
| Nền trắng, camera trên cao (bên hông) + camera cổ tay | Xong, 320×240 |
| Tự gập gọn tay sau khi làm xong | Xong |

## Lựa chọn kỹ thuật (giai đoạn 1)

| Hạng mục | Chọn | Lý do |
|---|---|---|
| Thuật toán | ACT (Action Chunking with Transformers) | Hợp thao tác nhiều bước, ít dữ liệu; dự đoán cả chuỗi lệnh nên mượt. Dự phòng: Diffusion Policy. |
| Thư viện | LeRobot | Có sẵn ACT, định dạng dữ liệu chuẩn, driver SO-101 thật. |
| Đầu vào | Ảnh trên cao + ảnh cổ tay (240×320), 6 giá trị khớp (5 khớp + kẹp) | Giống bộ SO-101 thật của cộng đồng LeRobot. |
| Đầu ra | 6 lệnh vị trí khớp, 30 Hz | Tần số mặc định của LeRobot cho SO-101 thật. |
| Máy train | Máy này (RTX 3050 Ti 4 GB) trước, batch nhỏ; nếu không đủ thì cloud GPU | ACT nhỏ, có thể vừa. Cần kiểm. |
| Môi trường Python | venv riêng cho LeRobot | Tránh LeRobot kéo phiên bản torch/mujoco khác làm hỏng `~/venv-demo`. |

## Các bước giai đoạn 1

### Bước 0. Sửa GPU (trước bước 2)

Driver NVIDIA đang báo "Driver/library version mismatch" (driver vừa cập nhật, máy chưa khởi động lại). Khởi động lại máy, kiểm `nvidia-smi` và `torch.cuda.is_available()`.

### Bước 1. Thu dữ liệu

- Script `bai_so101/thu_du_lieu.py`: chạy thầy, ghi mỗi lượt **thành công** thành một file `.npz` ở 30 Hz:
  `anh_tren` (T, 240, 320, 3), `anh_cotay` (T, 240, 320, 3), `khop` (T, 6) góc khớp đọc được, `lenh` (T, 6) lệnh gửi cho động cơ.
- Ghi cả đoạn gập gọn cuối lượt (policy học luôn việc gập).
- 200 lượt, seed 1–200, khối vuông và trụ xen kẽ. Seed 1001–1050 để dành đo, **không** dùng thu dữ liệu.
- Chạy headless `MUJOCO_GL=egl`, **tối đa 2 tiến trình** (giới hạn RAM trong `CLAUDE.md`).

**Xong khi:** có ≥ 190 lượt; xem lại vài lượt thành video thấy đúng.

### Bước 2. Chuyển sang LeRobotDataset

- Script `bai_so101/chuyen_lerobot.py`: đọc `.npz`, ghi `LeRobotDataset` (`observation.images.tren`, `observation.images.cotay`, `observation.state`, `action`, `task` = "pick the block and place it in the green square").
- Dùng chung được với `KE_HOACH_V2.md` (PiPER).

**Xong khi:** LeRobot đọc được dữ liệu, phát lại được một lượt.

### Bước 3. Train ACT

- Mặc định LeRobot: chunk 100 bước (~3 s), backbone ResNet18. Bắt đầu batch 8; giảm nếu thiếu bộ nhớ GPU.
- Theo dõi loss tập kiểm tra (10% lượt), lưu checkpoint định kỳ.

**Xong khi:** loss không còn giảm.

### Bước 4. Chạy policy trong MuJoCo và đo

- Script `bai_so101/chay_policy.py`: mỗi 1/30 s chụp 2 ảnh, đọc khớp, gọi policy, gửi lệnh. Có `--xem` để xem trực tiếp.
- Đo trên seed 1001–1050, cùng seed với thầy để so từng ô.
- Chỉ số: tỉ lệ đạt (cùng tiêu chí `kiem_tra`: lệch tâm < 1,5 cm, khối đứng), thời gian mỗi lượt, lý do trượt (gắp hụt, rơi, đặt lệch).

**Xong khi:** có bảng so sánh thầy / ACT trên 50 seed.

### Bước 5. Cải thiện (lặp lại 1–4 khi cần)

Theo thứ tự, chỉ làm khi bước 4 cho thấy cần:
1. Thêm dữ liệu (400–500 lượt) nếu trượt ở vùng ít dữ liệu.
2. Ngẫu nhiên hoá hình ảnh: ánh sáng, độ trắng của bàn, vị trí camera lệch vài mm, nhiễu ảnh. Cần nếu muốn sang robot thật.
3. Thêm nhiễu nhỏ vào quỹ đạo thầy để policy thấy và học cách sửa sai lệch.
4. DAgger: chạy policy, chỗ đi sai cho thầy ghi lại hành động đúng.

### Bước 6. Sang SO-101 thật (khi có phần cứng)

- Bộ leader + follower, 2 camera USB đặt giống mô phỏng (trên cao bên hông + cổ tay), khối in 3D 2,5 cm, bàn trắng.
- So tư thế 0 của model với robot thật, sửa offset khớp.
- Thu 50–100 lượt thật bằng teleop (`lerobot record`), trộn với dữ liệu mô phỏng, tinh chỉnh tiếp.

## Giai đoạn 2: VLA (SmolVLA) — khi cần ra lệnh bằng lời

Chỉ làm khi cần một policy làm nhiều việc theo câu lệnh ("put the red cube in the green box"):

1. Mở rộng cảnh: 2–4 khối nhiều màu/hình, 2–3 ô đích; câu lệnh sinh từ mẫu (tiếng Anh).
2. Thu ~1 000 lượt có trường `task` = câu lệnh; để riêng vài tổ hợp chưa thấy để đo khả năng hiểu lệnh.
3. Tinh chỉnh `smolvla_base` (~450M) trên cloud GPU 24 GB, ~20 000 bước.
4. Đo thêm chỉ số "gắp đúng vật được gọi tên".

Dự phòng nếu SmolVLA không đủ: π0 / π0.5, GR00T N1.5 (cần GPU 40–80 GB).

## Thời gian ước tính

| Phần | Thời gian |
|---|---|
| Bước 1–2 (dữ liệu) | 1–2 ngày |
| Bước 3–4 (train, đo) | 2–3 ngày, gồm vài lần train lại |
| Bước 5 | 1 tuần tùy kết quả |
| Giai đoạn 2 (VLA) | ~2 tuần |

## Rủi ro

| Rủi ro | Ảnh hưởng | Cách giảm |
|---|---|---|
| GPU 4 GB không đủ train ACT | Chậm hoặc không train được | Giảm batch/độ phân giải; thuê cloud GPU theo giờ |
| Thầy đi kiểu "robot" (đường thẳng, dừng đều) | Policy học được nhưng gặp sai lệch nhỏ là không biết sửa | Nhiễu quỹ đạo, DAgger (bước 5) |
| Policy gắp hụt khi khối ở góc xoay hiếm | Tỉ lệ đạt thấp ở một vùng | Dữ liệu phủ đều góc xoay; thêm lượt ở vùng yếu |
| Ảnh mô phỏng khác ảnh thật | Không chạy được trên robot thật | Ngẫu nhiên hoá hình ảnh; tinh chỉnh bằng dữ liệu thật |
| Servo STS3215 thật kém chính xác, kẹp yếu | Rơi khối trên robot thật | Khối in 3D nhẹ, bề mặt nhám; dữ liệu thật |

## Cần quyết định

1. Nếu GPU máy này không đủ: thuê cloud (dịch vụ nào)?
2. Đã có / sẽ mua SO-101 thật chưa (quyết định có làm bước 6)?
