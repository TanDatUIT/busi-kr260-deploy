# RUNBOOK — Chạy Bộ Thực Nghiệm GPU 100% OFFLINE trên Server Thầy (RTX 8000 48GB + RTX 3090 24GB qua RustDesk)

Tài liệu hướng dẫn từng bước từ máy có mạng -> truyền file qua **RustDesk** -> chạy **100% offline (0 internet)** trên server Ubuntu có **RTX 8000 + RTX 3090** -> nén gọn gói kết quả `< 50 MB` truyền ngược về máy cá nhân và nạp thẳng vào bitstream `Kria KR260 v3.1 (166.67 MHz)` (0 đổi RTL).

---

## Bước 1 — Tải gói Offline trên máy CÓ mạng (Laptop / PC cá nhân)

Tải từ GitHub Release công khai `v3.1-gpu-offline-suite` của repo `TanDatUIT/busi-kr260-deploy`:

- **Gói nén Linux (khuyên dùng):** `busi-gpu-offline-rtx8000-3090.tar.gz` (~38 MB)
- *(Hoặc bản Windows/GUI)*: `busi-gpu-offline-rtx8000-3090.zip` (~38 MB)
- **File kiểm toàn vẹn:** `SHA256SUMS_gpu_offline.txt`

Gói đã chứa sẵn toàn bộ **4 bộ dữ liệu y khoa** (`BUSI`, `BUS-BRA`, `BUS-UCLM`, `BrEaST` — đóng gói không rò rỉ bệnh nhân `2,666 train / 474 val / 122 + 256 + 63 hold-out`), trọng số baseline `mc_05x_out`, thư viện golden số nguyên Q16.16/Q1.8, và code **dual-backend (tự nhận PyTorch hoặc TensorFlow/Keras)** — **KHÔNG cần tải bất kỳ thư viện hay pretrained weight nào trên server thầy!**

---

## Bước 2 — Truyền file sang Server Ubuntu qua RustDesk

1. Mở **RustDesk**, kết nối vào server Ubuntu của thầy -> bấm biểu tượng **Transfer File** (Truyền tệp).
2. Chọn tạo thư mục trên server (ví dụ `~/TanDat_KLTN_GPU/`) và kéo 2 file sau sang:
   - `busi-gpu-offline-rtx8000-3090.tar.gz`
   - `SHA256SUMS_gpu_offline.txt`
3. Mở Terminal trên server Ubuntu và kiểm tra toàn vẹn file trước khi giải nén:

```bash
cd ~/TanDat_KLTN_GPU
sha256sum -c SHA256SUMS_gpu_offline.txt --ignore-missing
# Bắt buộc thấy: busi-gpu-offline-rtx8000-3090.tar.gz: OK
```

4. Giải nén:

```bash
tar -xzf busi-gpu-offline-rtx8000-3090.tar.gz
cd busi-gpu-offline-rtx8000-3090
```

---

## Bước 3 — Chọn môi trường Python có CUDA trên Server & Chạy Preflight

Server offline thường đã cài sẵn Conda hoặc venv chứa **PyTorch CUDA** hoặc **TensorFlow CUDA**. Tìm môi trường sẵn có:

```bash
nvidia-smi
which python3
conda env list 2>/dev/null || true
```

Kích hoạt môi trường có CUDA (ví dụ `conda activate pytorch` hoặc `source ~/venv/bin/activate`), rồi chạy kiểm tra tiền huấn luyện (`00` + `test_hw_parity.py`):

```bash
python3 00_preflight_offline.py
python3 test_hw_parity.py
```

**Tiêu chí PASS bắt buộc trước khi train:**
- `00_preflight_offline.py` in:
  - Thấy đủ 2 GPU (`RTX 8000` 48GB và `RTX 3090` 24GB) + tự gán `Train(02+03)=RTX 8000`, `Bench/Abl(01+04)=RTX 3090`.
  - `Dataset: PASS SHA-256 & 0% leakage | splits={'train': 2666, 'val': 474, 'test_busi': 122, 'test_breast': 256, 'test_busuclm': 63}`
  - `Backend: torch (cuda)` hoặc `tf (cuda)` (nếu muốn ép chọn backend cụ thể, thêm `--backend torch` hoặc `--backend tf`).
- `test_hw_parity.py` in: **`ALL HW PARITY TESTS PASS (0 LSB, 77103 words)`** (xác nhận cả Conv/Deconv `'same'` PyTorch và TF khớp tuyệt đối `0 LSB` với phần cứng KR260!).

---

## Bước 4 — Chạy Smoke Test nhanh (< 3 phút) để xác nhận toàn pipeline

```bash
bash run_all_offline.sh --smoke
```

Kết quả Smoke Test nằm ở `results_smoke/` (không ghi đè `results/`). Kiểm tra dòng cuối báo:
`ALL OFFLINE GPU EXPERIMENTS COMPLETED SUCCESSFULLY!`

---

## Bước 5 — Chạy Toàn Bộ Thực Nghiệm Full trong `tmux` (An toàn khi rớt RustDesk)

**Luôn chạy trong `tmux`** để lỡ mạng RustDesk ngắt giữa chừng thì quá trình train vẫn chạy bình thường trên server:

```bash
tmux new -s kltn_gpu
```

Bên trong phiên `tmux`, chạy lệnh **Dual-GPU Song Song** (RTX 8000 chạy `02 KD+QAT 3 seeds` + `03 4 SOTA baselines`, song song với RTX 3090 chạy `01 Benchmark 3 nền tảng` + `04 Ablation Bit-Width & Speckle`, sau đó chốt `01` uncontended 2 GPU + `04` trên KD + `05 Export 0-LSB & đóng gói`):

```bash
cd ~/TanDat_KLTN_GPU/busi-gpu-offline-rtx8000-3090
bash run_all_offline.sh --dual-gpu --seeds 3
```

*(Nếu chỉ dùng 1 GPU cụ thể, ví dụ GPU 0 RTX 8000: `bash run_all_offline.sh --single-gpu 0 --seeds 3`.)*

### Các phím tắt `tmux` cần nhớ:
- Thoát tạm mà vẫn giữ train chạy nền: bấm **`Ctrl + B`**, thả ra rồi bấm **`D`**.
- Quay lại xem tiến độ: `tmux attach -t kltn_gpu`.
- Xem log realtime từ cửa sổ khác: `tail -f logs/run_all_*.log`.
- Theo dõi 2 GPU: `watch -n 2 nvidia-smi`.

**Ước tính thời gian chạy Full trên RTX 8000 + RTX 3090:**
- `01` Benchmark 3 nền tảng (FP32/FP16, B=1/16, đo điện `nvidia-smi`): ~1–2 phút.
- `02` Multi-Center Teachers (`U-Net 2.0x` + `ResUNet-Deep`) + KD + QAT 9-bit 3 seeds (`spec_ae` & `spec_raw`): ~25–45 phút trên RTX 8000.
- `03` 4 SOTA Baselines từ đầu (`TinyU-Net`, `UNeXt`, `CMUNeXt`, `EGE-UNet`): ~15–25 phút trên RTX 8000.
- `04` Ablation Bit-width (`FP32..INT6`) + Speckle Curve (`α = 0..1.5`): ~3–5 phút.
- `05` Export Dual-Blob `77,103` words + tự kiểm `0 LSB` + Wilcoxon + nén gói trả về: ~2 phút.
- **Tổng cộng:** khoảng **~45–75 phút** cho toàn bộ bộ thực nghiệm!

---

## Bước 6 — Lấy gói kết quả `< 50 MB` qua RustDesk về máy cá nhân

Khi xong, script `05_export_and_verify_0lsb.py` đã tự động tạo sẵn:
- `results/RESULTS_GPU_SERVER_SUMMARY.md` — Đọc nhanh toàn bộ bảng kết quả & cổng Wilcoxon (`p < 0.05`).
- `results/kltn_gpu_server_results.tar.gz` (`< 50 MB`) — Gói duy nhất cần kéo về qua RustDesk!
- `results/kltn_gpu_server_results.tar.gz.sha256` — Mã kiểm toàn vẹn.

Trên RustDesk File Transfer, tải 2 file `kltn_gpu_server_results.tar.gz` và `kltn_gpu_server_results.tar.gz.sha256` về máy cá nhân.

### Kiểm tra sau khi nhận về máy cá nhân:
```bash
sha256sum -c kltn_gpu_server_results.tar.gz.sha256
tar -xzf kltn_gpu_server_results.tar.gz
cat kltn_gpu_server_results/RESULTS_GPU_SERVER_SUMMARY.md
```

Nếu `KD+QAT 0.5x` thắng baseline `mc_05x_out` có ý nghĩa thống kê (`p < 0.05`), bạn chỉ cần copy `kltn_gpu_server_results/vectors_05x_mc_kd/ddr_05x_spec_{ae,raw}.hex` sang thẻ SD / Kria KR260 chạy trực tiếp trên bitstream **`busi_ae_unet_v31_kr260_167m.bit.bin`** (**0 dòng RTL cần sửa, 0 cần build lại Vivado!**).
