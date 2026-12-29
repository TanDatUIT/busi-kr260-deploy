# Offline Ubuntu GPU Training & Benchmark Suite (RTX 8000 48GB + RTX 3090 24GB) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, locally verify, and publish a 100% offline (zero-internet) dual-backend (`PyTorch` + `TensorFlow/Keras`) Ubuntu GPU training, ablation, 3-platform benchmark, and bit-exact `0 LSB` hardware-export suite targeting an air-gapped server with NVIDIA RTX 8000 (48 GB) + RTX 3090 (24 GB) accessed via RustDesk, producing plug-and-play `0.5x` Dual-Blob weights (`77,103` words) for the frozen `KLTN_Final v3.1` Kria KR260 (`166.67 MHz`) bitstream with zero RTL changes.

**Architecture:** All 4 audit-verified ultrasound datasets (`BUSI`, `BUS-BRA`, `BUS-UCLM`, `BrEaST`) are packed locally into a single SHA-256-sealed `busi_mc_112x112_offline.npz` archive preserving exact patient-grouped zero-leakage splits (`2,666` train / `474` val / locked hold-out `BUSI 122`, `BrEaST 256`, `BUS-UCLM 63`), bundled together with frozen `mc_05x_out` baseline weights (both framework-independent NumPy `.npz` and `.keras`), verbatim integer golden references (`ae_int_ref_busi.py`, `unet_int_ref_busi.py`, `e2e_int_ref_busi.py`, `build_ddr_blob.py`, `postproc_ps.py`, `postproc_cc8.c`, `unet_layers_pkg.sv`), and 6 numbered experiment scripts (`00`..`05`) backed by a shared auto-detecting `torch|tf` library (`offline_lib/`). A bash orchestrator (`run_all_offline.sh`) executes the full pipeline in `--dual-gpu` (GPU 0 RTX 8000 for training `02`+`03`, GPU 1 RTX 3090 in parallel for benchmark/ablation `01`+`04`), `--single-gpu`, or `--smoke` mode inside `tmux`, and packages a `< 50 MB` return archive (`kltn_gpu_server_results.tar.gz`) for RustDesk transfer back.

**Tech Stack:** Python 3.10–3.12, NumPy, SciPy (optional fallback), PyTorch CUDA **or** TensorFlow 2.x/Keras 3 CUDA (auto-detected, zero internet), GCC (optional for `postproc_cc8.c`), `nvidia-smi`, Bash/`tmux`, `gh` CLI (release publishing on dev host only).

**Spec:** Swarm brief `#77` (`@gpu-builder`), `KLTN_Final` hardware ABI (`busi/src/rtl/unet/unet_layers_pkg.sv`, `busi/model/export_wp2_final.py`), Multi-Center protocol (`busi/experiments/exp_multicenter_qat_05x.py`), and `v3.0`/`v3.1` silicon records (`busi/results/v30_mc_silicon_kr260_02/silicon_verification_summary.json`, `busi/docs/FMAX_V31_MULTI_DIRECTION_PPA.md`).

## Global Constraints

- **Workspace Isolation:** Work strictly inside `KLTN_Final` (`branch kltn/final`); never modify `KLTN/`, `KLTN_agy/`, existing `v2.5..v3.1` RTL/bitstreams, or `busi/results/*`.
- **Zero Internet on Target Server:** Zero `pip install`, zero `http://`/`https://` downloads, zero pretrained backbone fetches (`timm`/`torchvision`/`keras.applications` weights forbidden) in any runtime script.
- **Zero Hardcoded Host Paths:** Zero occurrences of `/home/datdatarchlinux` anywhere in `busi/gpu_server_offline/`.
- **Exact Dataset Splits & Zero Leakage:** `2,666` train (`550` BUSI + `1,594` BUS-BRA + `522` BUS-UCLM), `474` val (`108` BUSI + `281` BUS-BRA + `85` BUS-UCLM), locked hold-outs `BUSI Test 122`, `BrEaST 256` (Poland external zero-shot), `BUS-UCLM 63` (5 author test patients: `COPE`, `ANFO`, `ELCO`, `CRCI`, `FLKA`); `BUSUCLM_HESN` excluded; RGBA->RGB mask conversion (`rgb.max(axis=-1) > 127`, never Alpha channel).
- **Frozen Hardware ABI (`v3.1` KR260 `0.5x`):** Conv-AE 6-layer `5x5 s2` (`8-16-8-16-8-1`, shifts `[8,9,9,9,9,9]`, ReLU `[1,1,1,1,1,0]`, `13,200` weights + `57` biases); U-Net `0.5x` 8-stage `5x5 s2` (`8-16-32-64`, shift `8`, `10,225` 144-bit weight words = `51,125` 32-bit beats + `177` biases); Q16.16 activation, Q1.8 9-bit signed weights `[-256, 255]/256`; Dual-Blob DDR `ddr_05x_spec_ae.hex` + `ddr_05x_spec_raw.hex` of exactly `77,103` 32-bit words (`308,412` bytes), `0 LSB` exact match against `e2e_int_ref_busi.py`.
- **Dual-Backend Support:** Every GPU script (`00`..`05`) supports `--backend auto|torch|tf` with identical data splits, metrics, and hardware export format.
- **Return Archive Size Cap:** `kltn_gpu_server_results.tar.gz` must stay `< 50 MB` for fast RustDesk transfer back.

## Review Focus

1. **PyTorch vs TF/RTL Asymmetric Padding Mismatch:** Standard PyTorch `Conv2d(k=5, s=2, p=2)` and `ConvTranspose2d(k=5, s=2, p=2, op=1)` shift feature maps by 1 pixel relative to TF `'same'` (`pad_t=1, pad_b=2, pad_l=1, pad_r=2`) and RTL `ae_engine_rt.sv`/`unet_conv_stage.sv`. Every PyTorch `Conv2d` must apply explicit `F.pad(x, (1, 2, 1, 2))` + `padding=0`, and every `ConvTranspose2d` must use `padding=1` followed by `[:, :, :-1, :-1]`, pinned by `test_hw_parity.py` to `0 LSB`.
2. **Offline Server Missing Either PyTorch or TensorFlow (or Missing SciPy/GCC):** If only one DL framework is installed (or `gcc`/`scipy` is absent), scripts must auto-detect and fall back cleanly without crashing on top-level imports; if neither framework sees CUDA, `00_preflight_offline.py` must fail fast with actionable diagnostics (unless `--cpu-smoke` is explicitly passed).
3. **GPU Index Ordering (RTX 8000 vs RTX 3090):** `nvidia-smi` PCI ordering may put RTX 3090 on index 0 and RTX 8000 on index 1 (or vice versa). `run_all_offline.sh --dual-gpu` must detect VRAM per GPU via `nvidia-smi` and automatically assign the larger-VRAM GPU (RTX 8000 48 GB) to heavy training (`02`+`03`) and the secondary GPU (RTX 3090 24 GB) to benchmark/ablation (`01`+`04`).
4. **Data Leakage or Corrupted Transfer over RustDesk:** Partial/corrupted `.zip`/`.tar.gz` transfers or accidental patient overlap must be caught immediately by `00_preflight_offline.py` via SHA-256 checksum verification against `dataset_manifest.json` and explicit set-intersection assertions (`train ∩ val == ∅`, `train ∩ test == ∅`, `val ∩ test == ∅` on both `patient_id` and `image_id`).
5. **Q1.8 Weight Range / Bias Overflow or Degenerate KD Student:** If QAT weights exceed `[-256, 255]/256`, biases aren't snapped to `1/256`, or KD underperforms the `mc_05x_out` baseline on `BrEaST 256`, `05_export_and_verify_0lsb.py` must flag the Wilcoxon gate explicitly in `RESULTS_GPU_SERVER_SUMMARY.md` and never silently claim an unproven improvement.

---

## Comprehensive Pre-Flight / Training / Post-Training Verification Checklist

### A. Pre-Flight Checklist (Offline Ubuntu Server via RustDesk)
- [ ] **Zero-Internet & File Transfer Integrity:** Verify `sha256sum -c SHA256SUMS` passes after RustDesk transfer of `busi-gpu-offline-rtx8000-3090.tar.gz` (or `.zip`).
- [ ] **GPU & CUDA Visibility:** `nvidia-smi` detects both RTX 8000 (48 GB) and RTX 3090 (24 GB) with healthy temperatures (`< 60°C` idle) and free VRAM (`> 20 GB` each).
- [ ] **Device Mapping Audit:** Confirm `00_preflight_offline.py` logs exact GPU index-to-name mapping (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), auto-assigning RTX 8000 (48 GB) to `02`/`03` and RTX 3090 (24 GB) to `01`/`04`.
- [ ] **Framework Auto-Detection:** Confirm `00_preflight_offline.py` detects CUDA-enabled `torch` and/or `tensorflow`, NumPy, SciPy (or pure-NumPy fallback), and `gcc` (for `postproc_cc8.c`).
- [ ] **System Resources & Persistence:** Confirm `>= 20 GB` free disk space (`df -h .`), `>= 16 GB` free host RAM (`free -h`), and `tmux` session active so RustDesk disconnects cannot kill training.
- [ ] **Data Leakage & Checksum Audit:** Confirm `busi_mc_112x112_offline.npz` passes SHA-256 against `dataset_manifest.json` and assertions verify:
  - Train = `2,666` (`550` BUSI + `1,594` BUS-BRA + `522` BUS-UCLM)
  - Val = `474` (`108` BUSI + `281` BUS-BRA + `85` BUS-UCLM)
  - Hold-out Tests = `BUSI Test 122`, `BrEaST 256` (Poland external), `BUS-UCLM 63` (5 hold-out patients)
  - `BUSUCLM_HESN` = `0` images (excluded); RGBA->RGB mask binarization locked; `0` patient/cluster overlap across train/val/test.
- [ ] **Hardware ABI & Parity Gate:** Run `python3 test_hw_parity.py` on the server before training — confirms `0 LSB` mismatch against `e2e_int_ref_busi.py`, exact `77,103`-word Dual-Blob DDR layout, and PyTorch/TF Conv/Deconv `'same'` padding parity.

### B. Training & Experiment Execution Checklist
- [ ] **Smoke Gate First:** Run `bash run_all_offline.sh --smoke` (`< 3 min`) and verify all 6 scripts (`00`..`05`) exit `0` before launching full multi-hour training.
- [ ] **Gate 1 — 3-Platform GPU Benchmark (`01_bench_gpu_3platform.py`):**
  - Benchmark `batch=1` (real-time clinical stream) and `batch=16` (throughput) on EACH GPU (`RTX 8000`, `RTX 3090`) in `FP32` and `FP16` for `AE -> U-Net 0.5x` and `BYPASS_AE`.
  - Record real `nvidia-smi --query-gpu=power.draw` (idle baseline, active total board power, active delta power, mJ/image).
  - Verify comparison table includes exact silicon baselines: `ARM Cortex-A53 KR260 (2.65 / 3.84 FPS)`, `FPGA v3.0 100MHz (44.42 / 64.28 FPS, 39 mW IP SAIF)`, `FPGA v3.1 166.67MHz (73.87 / 106.27 FPS, 86 mW IP SAIF)`.
- [ ] **Gate 2 — Multi-Center Teacher + KD + BN-Fold + QAT 9-bit (`02_train_kd_qat_05x.py`):**
  - Train Teachers 100% from scratch (`U-Net 2.0x (32-64-128-256)` + `ResUNet-Deep`) on the `2,666` train / `474` val split (zero downloads).
  - Distill (Logit KL/BCE + Multi-Scale Feature MSE) into hardware Student `0.5x (8-16-32-64)` for BOTH `spec_ae` and `spec_raw`, fold BN (`max_diff < 1e-4`), run QAT 9-bit `Q1.8` (`[-256, 255]/256`) across `--seeds 3`.
  - Verify checkpoint selection uses FP-aware validation metric (`val_lesion_dice - 0.5 * val_norm_fp_ratio`) and NEVER inspects hold-out tests during training.
- [ ] **Gate 3 — SOTA Lightweight Baselines From Scratch (`03_train_sota_baselines.py`):**
  - Train `TinyU-Net`, `UNeXt`, `CMUNeXt`, `EGE-UNet` 100% from scratch on the identical `2,666 / 474` split.
  - Evaluate Zero-Shot on `BrEaST 256`, `BUS-UCLM 63`, `BUSI Test 122` reporting Params, MACs/FLOPs, Mean/Median Dice, Det@IoU>=0.5, Normal Clean (CC8).
- [ ] **Gate 4 — Bit-Width & Speckle Noise Ablation (`04_ablation_bits_noise.py`):**
  - Bit-width sweep: `FP32`, `INT16`, `Q1.8 (9-bit)`, `INT8`, `INT7`, `INT6` on `BrEaST 256` & `BUSI Test 122`.
  - Continuous speckle curve: `alpha in {0.0, 0.25, 0.5, 0.75, 1.0, 1.5}` comparing `AE->UNet` (`spec_ae`) vs `BYPASS_AE` (`spec_raw`) with paired Wilcoxon p-values.

### C. Post-Training & Return Packaging Checklist (`05_export_and_verify_0lsb.py`)
- [ ] **Hardware ABI Lock:** Verify `vectors_05x_mc_kd/ddr_05x_spec_ae.hex` and `ddr_05x_spec_raw.hex` each contain exactly `77,103` 32-bit hex words (`13,200 + 57 + 51,125 + 177 + 12,544`), matching `v3.1` KR260 bitstream with 0 RTL changes.
- [ ] **Bit-Exact `0 LSB` Self-Test:** Verify `e2e_05x_ae_exp_0..4.hex`, `e2e_05x_bypass_ae_exp_0..4.hex`, `e2e_05x_bypass_raw_exp_0..4.hex` match `e2e_int_ref_busi.py` with `0 LSB` error across all `25,088` output words.
- [ ] **Statistical Acceptance Check:** Record paired Wilcoxon signed-rank test (`KD+QAT 0.5x` vs frozen `mc_05x_out` baseline) on `BrEaST 256`, `BUS-UCLM 63`, and `BUSI Test 122` in `RESULTS_GPU_SERVER_SUMMARY.md` (`p < 0.05` clearly marked PASS/NOT-SIGNIFICANT).
- [ ] **Silicon-Ready Batches:** Generate `batches_mc_kd/kv260_batch_mc05x_kd_{busi_test122,breast256,bus_uclm63}_{ae,raw}.npz` ready to drop directly into `v3.1` KR260 deployment.
- [ ] **Compact RustDesk Return Archive:** Verify `kltn_gpu_server_results.tar.gz` `< 50 MB` with `kltn_gpu_server_results.tar.gz.sha256` and complete logs/JSON/MD/vectors/batches inside.

---

## Implementation Tasks

### Task 1: Offline Dataset & Frozen Baseline Packer (`pack_offline_bundle.py`)

**Files:**
- Create: `busi/gpu_server_offline/pack_offline_bundle.py`
- Output: `busi/gpu_server_offline/data/busi_mc_112x112_offline.npz`, `dataset_manifest.json`, `baseline_mc05x_weights.npz`, `baseline_keras/*.keras`, `mc_05x_results.json`, `x_q_ref/x_q_0..4.hex`, plus verbatim `offline_lib/` integer reference copies.

**Interfaces:**
- Consumes: `busi/experiments/exp_multicenter_qat_05x.py` (`load_external_subset`, `patient_grouped_train_val_split`, `BUSUCLM_TEST_PATIENTS`, `BUSUCLM_EXCLUDE_PATIENTS`, `CLS_MAP`), `busi/model/v2/common_v2.py` (`load_data`, `manifest_split`), `busi/model/v2/exp_ablation_ae_breast.py` (`load_breast_dataset`), `busi/experiments/mc_05x_out/*.keras`.
- Produces: `busi_mc_112x112_offline.npz` with keys `train_{imgs,masks,labels,pids,img_ids,sources}`, `val_{imgs,masks,labels,pids,img_ids,sources}`, `test_busi_{imgs,masks,labels,pids,img_ids}`, `test_breast_{imgs,masks,labels,pids,img_ids}`, `test_busuclm_{imgs,masks,labels,pids,img_ids}` (all `imgs` uint8 `(N,112,112,1)`, `masks` uint8 `{0,1}`), and `baseline_mc05x_weights.npz` with Q1.8 integer & float weights for AE + U-Net `spec_ae` + U-Net `spec_raw`.

- [ ] **Step 1:** Implement `pack_offline_bundle.py` using exact loaders & split seed `42` from `exp_multicenter_qat_05x.py`, enforcing assertions on exact split counts (`2666`, `474`, `122`, `256`, `63`), `0` HESN images, and `0` patient/cluster overlap across splits.
- [ ] **Step 2:** Export `mc_05x_out` `.keras` models into pure-NumPy `baseline_mc05x_weights.npz` (exact `(kh,kw,Cin,Cout)` integer `w9`/`b9` + float32 arrays) and copy `.keras`, `mc_05x_results.json`, `x_q_0..4.hex`, and integer reference modules into `offline_lib/`.
- [ ] **Step 3:** Run `~/.venvs/kltn-gpu/bin/python busi/gpu_server_offline/pack_offline_bundle.py` and verify `busi_mc_112x112_offline.npz` size (`~15–40 MB`), SHA-256 in `dataset_manifest.json`, and `0` leakage.

### Task 2: Shared Dual-Backend Library & Hardware Parity Unit Test (`offline_lib/` + `test_hw_parity.py`)

**Files:**
- Create: `busi/gpu_server_offline/offline_lib/__init__.py`
- Create: `busi/gpu_server_offline/offline_lib/backend.py`
- Create: `busi/gpu_server_offline/offline_lib/data_offline.py`
- Create: `busi/gpu_server_offline/offline_lib/hw_export_ref.py`
- Create: `busi/gpu_server_offline/offline_lib/hw_models_tf.py`
- Create: `busi/gpu_server_offline/offline_lib/hw_models_torch.py`
- Test: `busi/gpu_server_offline/test_hw_parity.py`

**Interfaces:**
- `backend.py`: `select_backend(requested: str, allow_cpu: bool) -> dict`, `query_nvidia_gpus() -> list[dict]`, `GpuPowerMonitor(gpu_index: int, interval_s: float)` context manager.
- `data_offline.py`: `load_offline_dataset(data_dir: Path, verify_sha256: bool = True) -> dict`, `add_speckle(img, alpha, rng)`, `augment_batch(xb, yb, rng)`, `per_image_minmax(imgs)`.
- `hw_export_ref.py`: `load_baseline_qp(data_dir: Path) -> tuple`, `eval_int_probs(probs, masks, labels) -> tuple[dict, np.ndarray]`, `wilcoxon_signed_rank(a, b) -> dict`, `export_dual_blob_05x(qp_ae, qp_un_ae, qp_un_raw, x_q_dir, out_dir, ...) -> dict`, `np_conv_same_fp32`, `np_deconv_same_fp32`.
- `hw_models_tf.py` & `hw_models_torch.py`: identical API for `build_ae_05x`, `build_unet_05x`, `build_teacher_unet2x`, `build_teacher_resunet`, `build_sota_model(name)` (`tinyunet`, `unext`, `cmunext`, `egeunet`), `fold_bn_to_plain`, `extract_qp_unet`, `extract_qp_ae`, `set_unet_from_qp`, `set_ae_from_qp`.

- [ ] **Step 1:** Write `offline_lib/{backend,data_offline,hw_export_ref,hw_models_tf,hw_models_torch}.py` with explicit PyTorch `'same'` asymmetric padding (`F.pad(x, (1,2,1,2))` for stride-2 `5x5` conv; `F.conv_transpose2d(..., stride=2, padding=1)[:, :, :-1, :-1]` for stride-2 `5x5` deconv).
- [ ] **Step 2:** Write `test_hw_parity.py` asserting: (a) dataset SHA-256 & 0% leakage, (b) TF `mc_05x_out` weights -> `e2e_int_ref_busi.py` `0 LSB` & `77,103`-word Dual-Blob exact match, (c) PyTorch padding/transpose math equivalence to `0 LSB` (executed in pure-NumPy always + real `torch` when installed), (d) BN-folding `< 1e-4` max diff.
- [ ] **Step 3:** Run `~/.venvs/kltn-gpu/bin/python busi/gpu_server_offline/test_hw_parity.py` — expected `ALL HW PARITY TESTS PASS (0 LSB, 77103 words)`.

### Task 3: Offline Experiment Scripts `00` through `05`

**Files:**
- Create: `busi/gpu_server_offline/00_preflight_offline.py`
- Create: `busi/gpu_server_offline/01_bench_gpu_3platform.py`
- Create: `busi/gpu_server_offline/02_train_kd_qat_05x.py`
- Create: `busi/gpu_server_offline/03_train_sota_baselines.py`
- Create: `busi/gpu_server_offline/04_ablation_bits_noise.py`
- Create: `busi/gpu_server_offline/05_export_and_verify_0lsb.py`

**Interfaces:**
- All scripts accept `--backend auto|torch|tf`, `--out-dir <path>`, `--smoke` (where applicable), and use relative `Path(__file__).resolve().parent` discovery (zero hardcoded paths).
- `02_train_kd_qat_05x.py` outputs `kd_qat_05x/best_kd_05x_weights.npz` + `kd_qat_05x_report.json` consumed by `05_export_and_verify_0lsb.py`.
- `05_export_and_verify_0lsb.py` aggregates reports from `00`..`04`, exports `vectors_05x_mc_kd/` + `batches_mc_kd/`, runs `0 LSB` self-test & Wilcoxon comparison against `mc_05x_results.json`, writes `RESULTS_GPU_SERVER_SUMMARY.md`, and creates `kltn_gpu_server_results.tar.gz` (`< 50 MB`) + `.sha256`.

- [ ] **Step 1:** Implement `00_preflight_offline.py` and `01_bench_gpu_3platform.py` (including real silicon reference rows for ARM Cortex-A53 KR260, FPGA v3.0 100MHz, FPGA v3.1 166.67MHz).
- [ ] **Step 2:** Implement `02_train_kd_qat_05x.py` (dual-backend Teacher `U-Net 2.0x` + `ResUNet-Deep` from scratch -> Logit + Multi-Scale Feature KD -> BN-Fold -> QAT 9-bit Q1.8 STE -> multi-seed `--seeds 3`).
- [ ] **Step 3:** Implement `03_train_sota_baselines.py` (`TinyU-Net`, `UNeXt`, `CMUNeXt`, `EGE-UNet` from scratch in both `torch` and `tf`, reporting Params, MACs, Dice, Det@IoU>=0.5, Normal Clean CC8 across all 3 hold-out test sets).
- [ ] **Step 4:** Implement `04_ablation_bits_noise.py` (Bit-width `FP32/INT16/Q1.8/INT8/INT7/INT6` + Speckle `alpha=0.0..1.5` with paired Wilcoxon p-values).
- [ ] **Step 5:** Implement `05_export_and_verify_0lsb.py` (Dual-Blob `77,103`-word export, `0 LSB` check, Wilcoxon gate vs `mc_05x_out`, `RESULTS_GPU_SERVER_SUMMARY.md`, `< 50 MB` return archive).

### Task 4: Orchestrator, Operator Runbook & Full Local Verification

**Files:**
- Create: `busi/gpu_server_offline/run_all_offline.sh`
- Create: `busi/gpu_server_offline/RUNBOOK_OFFLINE_UBUNTU_GPU.md`

- [ ] **Step 1:** Write `run_all_offline.sh` supporting `--smoke`, `--dual-gpu` (auto-detecting RTX 8000 / largest VRAM for `02`+`03` and secondary GPU RTX 3090 in parallel for `01`+`04`), `--single-gpu <id>`, `--backend auto|torch|tf`, `--python <bin>`, `logs/` tee logging, and zero network calls.
- [ ] **Step 2:** Write `RUNBOOK_OFFLINE_UBUNTU_GPU.md` in clear Vietnamese covering GitHub download on internet PC -> RustDesk transfer -> SHA-256 check -> unzip -> preflight -> `tmux` execution -> return archive transfer.
- [ ] **Step 3:** Run `python3 -m py_compile` on every `.py` file under `busi/gpu_server_offline/`.
- [ ] **Step 4:** Run static hygiene audit (`grep` for `/home/datdatarchlinux`, `http://`, `https://`, `pip install` in runtime scripts).
- [ ] **Step 5:** Run full local smoke test on RTX 3060: `bash busi/gpu_server_offline/run_all_offline.sh --smoke --python ~/.venvs/kltn-gpu/bin/python`, verifying exit 0 across `00`..`05`, `77,103`-word Dual-Blob `.hex`, `0 LSB` parity, and `< 50 MB` return tarball.

### Task 5: Self-Contained Release Packaging & GitHub Publication (`TanDatUIT/busi-kr260-deploy`)

**Files:**
- Output: `busi/deploy/busi-gpu-offline-rtx8000-3090.zip`
- Output: `busi/deploy/busi-gpu-offline-rtx8000-3090.tar.gz`
- Output: `busi/deploy/SHA256SUMS_gpu_offline.txt`

- [ ] **Step 1:** Package `busi/gpu_server_offline/` (excluding local smoke outputs/caches/`__pycache__`) plus `PLAN_OFFLINE_GPU_RTX8000_3090.md` into `busi-gpu-offline-rtx8000-3090.zip` and `busi-gpu-offline-rtx8000-3090.tar.gz` (+ `SHA256SUMS_gpu_offline.txt`) under `KLTN_Final/busi/deploy/`.
- [ ] **Step 2:** Verify clean unzip of the archive into a temporary directory and confirm `00_preflight_offline.py` + `test_hw_parity.py` pass directly from the extracted archive.
- [ ] **Step 3:** Publish GitHub Release `v3.1-gpu-offline-suite` on `TanDatUIT/busi-kr260-deploy` via `gh release create`, attaching `.zip`, `.tar.gz`, `SHA256SUMS_gpu_offline.txt`, `PLAN_OFFLINE_GPU_RTX8000_3090.md`, and `RUNBOOK_OFFLINE_UBUNTU_GPU.md`, and verify `HTTP/2 200` on asset downloads.
