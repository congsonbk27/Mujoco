# Mujoco

Các bài học mô phỏng robot bằng MuJoCo. Mỗi bài chạy được độc lập. Bài sau dùng lại code của bài trước, và kết thúc bằng một demo có thể cho khách xem trực tiếp.

## 1. Cài đặt

Code được phát triển trên Python 3.12 và MuJoCo 4.0.1.

Trên Linux và macOS, lệnh Python là `python3`. Sau khi kích hoạt venv, lệnh `python` dùng được trên mọi hệ điều hành. Ubuntu và Debian cần thêm gói `python3-venv` để tạo venv (cài một lần):

```bash
sudo apt install python3-venv
```

```bash
git clone https://github.com/congsonbk27/Mujoco.git
cd Mujoco
python3 -m venv venv                # Windows: python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install mujoco numpy pillow matplotlib PyOpenGL imageio
```

Các bài PiPER và demo `--piper` cần thêm model cánh tay PiPER từ MuJoCo Menagerie (giấy phép Apache-2.0, tải một lần, khoảng 45 MB). Các lệnh dưới đây chỉ tải thư mục `agilex_piper` ở commit `eea4c74` của Menagerie, là bản đã dùng để kiểm thử demo, nên bản Menagerie mới hơn không làm đổi hành vi của robot:

```bash
git init bai_piper/mujoco_menagerie
cd bai_piper/mujoco_menagerie
git sparse-checkout set agilex_piper
git fetch --depth 1 --filter=blob:none https://github.com/google-deepmind/mujoco_menagerie eea4c7431b63da8278b0ff31638e0b0e941cec0e
git checkout FETCH_HEAD
cd ../..
```

Nhận dạng bằng YOLO (cờ `--yolo` và thư mục `bai_yolo`) cần thêm PyTorch và Ultralytics. Không dùng `--yolo` thì không cần hai thư viện này.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # máy có GPU NVIDIA: dùng bản CUDA, ví dụ /whl/cu128
pip install ultralytics
```

Kiểm tra máy có đủ mạnh để chạy demo:

```bash
python demo/kiem_tra_may.py
```

## 2. Chạy nhanh

```bash
python demo/demo_live.py                    # demo tay 6DOF, mở cửa sổ, chạy liên tục
python demo/demo_live.py --piper            # demo với cánh tay AgileX PiPER
python demo/demo_live.py --piper --yolo     # PiPER, nhận dạng cốc bằng YOLO thay cho lọc màu
```

Mỗi lần chạy, robot mất khoảng 8 giây (PiPER) đến 10 giây (tay 6DOF) đầu để tự hiệu chỉnh encoder và camera. Sau đó robot mới bắt đầu xếp cốc.

### Phím trong demo (bấm khi cửa sổ viewer đang được chọn)

| Phím | Tác dụng |
|---|---|
| `Space` | Tạm dừng / chạy tiếp |
| `R` | Rải lại cốc ngẫu nhiên, chạy lại từ đầu |
| `1` `2` `3` | Dời cốc C1 / C2 / C3 sang chỗ khác (chỉ cốc chưa xếp, tay chưa cầm) |
| `T` | Làm đổ một cốc chưa xếp, robot tự dựng lại |
| `N` | Bật/tắt nhiễu camera mạnh (10 mm) |
| `E` | Bật/tắt lệch encoder 2° mọi khớp, robot tự hiệu chỉnh lại |
| `C` | Chuyển giữa bản nâng cấp và bản cũ để so sánh |
| `V` | Bật/tắt 6 khối nhiều cỡ, cùng màu 3 cốc. Lọc màu (mặc định) nhận nhầm khối là cốc; `--yolo` thì không |

Khối của phím `V` chỉ để nhìn, không va chạm: tay robot có thể đi xuyên qua khối. Khi cốc lăn tới sát một khối, demo tự dời khối đó đi chỗ khác.

### Tay cầm chơi game (chỉ Linux, `/dev/input/js*`)

Nếu có tay cầm, demo tự nhận khi mở cửa sổ (mapping theo Logitech Dual Action, xem `demo/tay_cam.py`).

| Nút | Tác dụng |
|---|---|
| `Start` | Bật chế độ lái tay (robot dừng tự xếp). Bấm lại: rải lại cốc, robot tự xếp từ đầu như phím `R` |
| Cần trái | Tay tiến/lùi, sang trái/phải |
| Cần phải (dọc) | Tay lên/xuống |
| `LB` / `RB` | Xoay cổ tay |
| Nút 2 / nút 3 | Đóng / mở kẹp |

### Tuỳ chọn khác của demo

```bash
python demo/demo_live.py --piper --thu 50          # chạy ngầm 50 lần, tự bấm phím phá ngẫu nhiên, đếm số lần đạt
python demo/demo_live.py --piper --yolo --khoi --thu 50   # như trên, bật sẵn 6 khối của phím V từ đầu
python demo/demo_live.py --quay demo.mp4           # quay video dự phòng theo kịch bản cố định
python demo/demo_live.py --seed 3                  # đổi bộ vị trí cốc ngẫu nhiên
```

`--thu` chỉ tự bấm các phím `1 2 3 T N E`, không bấm `V`. Muốn thử với khối thì thêm `--khoi`, hoặc dùng `bai_yolo/chan_doan_gap.py --phim-khach` (mục 3).

Kịch bản trình bày cho khách nằm trong [demo/KICH_BAN_DEMO.md](demo/KICH_BAN_DEMO.md).

### Bản demo gửi khách: `demo_piper/`

[demo_piper/](demo_piper/) là bản PiPER độc lập (một thư mục phẳng, khách tự tải Menagerie vào trong thư mục này). Cách cài và chạy nằm trong [demo_piper/README.md](demo_piper/README.md). Bản này không có phím `V`, tay cầm và `--yolo`.

Sau khi sửa một module trong `bai_*` mà `demo_piper` dùng, chạy `python dong_bo_demo_piper.py` để chép lại. `demo_piper.py`, `kiem_tra_may.py` và `README.md` trong `demo_piper/` được sửa tay, không đồng bộ tự động.

## 3. Các bài học

Nên đọc theo thứ tự. Thư mục nào có README thì README đó ghi kết quả và các bài học rút ra.

| Bài | Nội dung | Lệnh chạy thử |
|---|---|---|
| [bai_gap_do](bai_gap_do/) | Cánh tay 6 bậc tự do gắp và đặt vật: IK, lập quỹ đạo, kẹp bằng ma sát | `python bai_gap_do/gap_do.py --xem` |
| [bai_xep_coc](bai_xep_coc/) | Xếp 3 cốc thành kim tự tháp, chọn hướng kẹp tránh va chạm | `python bai_xep_coc/xep_coc.py --xem --ngau-nhien 5` |
| [bai_camera](bai_camera/) | Tìm cốc bằng camera RealSense giả lập (ảnh màu + độ sâu), điều khiển vòng kín, tự hiệu chỉnh | `python bai_camera/xep_coc_camera.py --xem --nang-cap --pha` |
| [bai_coc_nam](bai_coc_nam/) | Cốc bị đổ: gắp ngang thân, xoay bàn tay 90° để dựng lại | `python bai_coc_nam/coc_nam.py --xem --ngau-nhien 3` |
| [bai_do_ben](bai_do_ben/) | Thử độ bền: bơm 6 loại sai số, đo tỉ lệ thành công qua 1290 lần chạy | xem [bai_do_ben/README.md](bai_do_ben/README.md) |
| [bai_piper](bai_piper/) | Cánh tay thật AgileX PiPER: xếp cốc không camera, camera trên cao, camera cổ tay | `python bai_piper/xep_coc_piper_camera.py --xem --nang-cap --do-coc` |
| [bai_yolo](bai_yolo/) | Nhận dạng cốc và marker bằng YOLO-seg thay cho lọc màu HSV; chịu được đèn đổi màu và vật cùng màu cốc | xem bảng bên dưới |
| [bai_hoc_bat_chuoc](bai_hoc_bat_chuoc/) | PiPER v2: học bắt chước, chương trình v1 làm "thầy" sinh dữ liệu (mới có bước thu dữ liệu) | `python bai_hoc_bat_chuoc/thu_du_lieu.py --so-luot 200` |
| [demo](demo/) | Demo live cho khách | `python demo/demo_live.py` |

Mỗi script bài học nhận `--xem` để mở cửa sổ 3D. Không có `--xem` thì chương trình chạy ngầm rồi in kết quả `ĐẠT` hoặc `KHÔNG ĐẠT`.

Các tuỳ chọn hay dùng:
- `--ngau-nhien SEED`: rải cốc ngẫu nhiên theo một seed.
- `--nang-cap`: robot tự hiệu chỉnh lúc khởi động, chỉnh tay bằng camera trước khi thả cốc, và phát hiện cốc rơi.
- `--do-coc`, `--pha-do`, `--lech-encoder 2`: các tình huống phá (chỉ có ở bài PiPER).
- `--yolo`: nhận dạng bằng YOLO (có ở `bai_camera/xep_coc_camera.py`, `bai_piper/xep_coc_piper_camera.py`, `demo/demo_live.py`).
- `--gif`: xuất ảnh động (`gap_do.py`, `xep_coc.py`, `xep_coc_camera.py`).

### Các script trong `bai_yolo`

Kế hoạch, cách đánh giá và kết quả nằm trong [bai_yolo/plan_yolo.md](bai_yolo/plan_yolo.md). Model đã train (`bai_yolo/yolo_coc.pt`) có sẵn trong repo; chỉ cần train lại khi đổi cảnh.

| Script | Việc | Lệnh |
|---|---|---|
| `sinh_du_lieu.py` | Sinh ảnh tổng hợp + nhãn phân đoạn (có vật gây nhiễu cùng màu cốc) | `MUJOCO_GL=egl python bai_yolo/sinh_du_lieu.py --so-anh 3000` |
| `huan_luyen.py` | Train YOLOv8n-seg, chép model tốt nhất ra `yolo_coc.pt` | `python bai_yolo/huan_luyen.py --epoch 50` |
| `danh_gia.py` | IoU mặt nạ HSV và YOLO trên tập ảnh mới (seed khác lúc train) | `python bai_yolo/danh_gia.py --du-lieu bai_yolo/du_lieu_thu` |
| `so_sanh_hsv.py` | Vòng kiểm tra sau mỗi lần train: lệch marker, tự hiệu chỉnh, xếp tháp; in ĐẠT / CHƯA ĐẠT | `MUJOCO_GL=egl python bai_yolo/so_sanh_hsv.py` |
| `thu_nhieu.py` | Tay 6DOF, so HSV và YOLO dưới nhiễu đèn và khối cùng màu | `MUJOCO_GL=egl python bai_yolo/thu_nhieu.py --so-seed 10` |
| `chan_doan_khoi.py` | PiPER + 6 khối: vị trí cốc tìm được lệch bao nhiêu so với thật | `MUJOCO_GL=egl python bai_yolo/chan_doan_khoi.py --so-seed 40 --do 0.4` |
| `chan_doan_gap.py` | Chạy demo PiPER, mỗi lần robot ra tay gắp thì so đích với cốc và khối thật, in `NHAM` khi gắp sai | `MUJOCO_GL=egl python bai_yolo/chan_doan_gap.py --seed 1 --phim-khach` |

`chan_doan_gap.py --phim-khach` giả lập khách bấm `V T 1 2 3 N E` ngẫu nhiên bất cứ lúc nào. Thêm `--bo-phim T123NE` để chạy đối chứng không có `V` (cùng seed, cùng thời điểm bấm).

Biến môi trường của YOLO: `YOLO_MODEL` (đường dẫn model khác `yolo_coc.pt`), `YOLO_MARKER` (`lai` mặc định, `hop`, `mask`: cách lấy mặt nạ marker).

## 4. Tài liệu kế hoạch

| File | Nội dung |
|---|---|
| [KE_HOACH_DEMO.md](KE_HOACH_DEMO.md) | Kế hoạch 5 ngày chuẩn bị demo (đã xong) |
| [KE_HOACH_TIEP_THEO.md](KE_HOACH_TIEP_THEO.md) | Việc còn lại theo thứ tự ưu tiên |
| [KE_HOACH_ROBOT_THAT.md](KE_HOACH_ROBOT_THAT.md) | Chuyển sang PiPER thật + RealSense |
| [KE_HOACH_V2.md](KE_HOACH_V2.md) | PiPER v2: học bắt chước (ACT, LeRobot) |

## 5. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Chạy trên server không có màn hình bị lỗi OpenGL | Đặt `export MUJOCO_GL=egl` trước khi chạy. **Không** đặt biến này khi muốn mở cửa sổ `--xem`. |
| `--piper` báo thiếu file model | Chưa tải Menagerie: chạy các lệnh tải model PiPER ở mục 1. |
| `python: command not found` trên Linux | Dùng `python3` để tạo venv. Sau khi chạy `source venv/bin/activate`, lệnh `python` dùng được. |
| `ensurepip is not available` khi tạo venv | Ubuntu, Debian: chạy `sudo apt install python3-venv` rồi tạo lại venv. |
| Windows: `import mujoco` lỗi DLL | Dùng Python 64-bit và cài [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| `--yolo` báo `No module named 'ultralytics'` | Cài PyTorch và Ultralytics (mục 1). |
| Server/container: `import cv2` lỗi `libgthread-2.0.so.0` | Thay OpenCV bản có giao diện bằng bản headless: `pip uninstall -y opencv-python && pip install opencv-python-headless`. |
| Bật `V` mà robot gắp vào khối | Đang chạy lọc màu: thêm `--yolo`. Vẫn bị thì kiểm tra `YOLO_MODEL` và `bai_yolo/yolo_coc.pt` có phải model train có vật gây nhiễu không. |
| Bấm phím mà cảnh 3D bị đổi kiểu hiển thị | Bình thường: các phím demo trùng phím tắt của viewer MuJoCo, demo tự trả về như cũ. |
| Robot chạy chậm hơn thời gian thực | Chạy `python demo/kiem_tra_may.py` để xem máy có đủ mạnh không (mục GPU phải ghi tên card rời, không phải GPU tích hợp). |
