"""Đọc tay cầm chơi game trên Linux qua /dev/input/js* (không cần thư viện ngoài).

Đánh số theo Logitech Dual Action: trục 0-1 cần trái, 2-3 cần phải, 4-5 phím mũi tên;
nút 0-3 = 1 2 3 4, 4/5 = LB/RB, 6/7 = LT/RT, 8 = Back, 9 = Start.
"""

import glob
import os
import struct

SU_KIEN = struct.Struct("IhBB")   # thời điểm ms, giá trị, loại (1 nút, 2 trục, |0x80 trạng thái đầu), số


class TayCam:
    def __init__(self, duong_dan=None):
        ds = [duong_dan] if duong_dan else sorted(glob.glob("/dev/input/js*"))
        self.fd = None
        for p in ds:
            try:
                self.fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
                self.ten = p
                break
            except OSError:
                pass
        self.truc = [0.0] * 8
        self.nut = [0] * 16
        self.vua_bam = set()        # nút vừa nhấn kể từ lần doc() trước

    def co(self):
        return self.fd is not None

    def doc(self):
        """Đọc hết sự kiện đang chờ, cập nhật trạng thái. Trả về tập nút vừa nhấn."""
        self.vua_bam = set()
        while self.fd is not None:
            try:
                b = os.read(self.fd, SU_KIEN.size * 32)
            except BlockingIOError:
                break
            except OSError:               # rút tay cầm ra
                os.close(self.fd)
                self.fd = None
                break
            for i in range(0, len(b) - SU_KIEN.size + 1, SU_KIEN.size):
                _, v, loai, so = SU_KIEN.unpack_from(b, i)
                if loai & 0x02 and so < len(self.truc):
                    self.truc[so] = v / 32767.0
                elif loai & 0x01 and so < len(self.nut):
                    if v and not self.nut[so] and not loai & 0x80:
                        self.vua_bam.add(so)
                    self.nut[so] = v
        return self.vua_bam

    def truc_chet(self, i, nguong=0.12):
        """Giá trị trục i, bỏ vùng chết quanh 0 (cần analog không về đúng 0)."""
        v = self.truc[i]
        return 0.0 if abs(v) < nguong else (v - nguong * (1 if v > 0 else -1)) / (1 - nguong)
