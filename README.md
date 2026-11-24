# busi-kr260-deploy

Deploy & silicon verification package for `busi_ae_soc` (`v2` AE->U-Net, `v1` baseline, `v1-qat` Stage C, ARM Cortex-A53 baseline, and 378-image BUSI+BrEaST bit-exact batches) on AMD-Xilinx Kria KV260 / KR260 (`xck26-sfvc784-2LV-c`).

## Quick Start on KR260 / KV260
```bash
git clone https://github.com/TanDatUIT/busi-kr260-deploy.git ~/TanDat/busi-kr260-deploy
cd ~/TanDat/busi-kr260-deploy
sudo bash scripts/01_check_board.sh
sudo bash scripts/run_all.sh
```
Logs and output `.npz` files are saved to `logs/` (gitignored so `git pull` stays clean).
