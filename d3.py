#!/usr/bin/env python3
"""Diagnostic isolation test for v3.1 KR260-01 tail mismatch (read-only AFI + outw alignment)."""
import base64, os, sys, time

sys.path.insert(0, "busi/deploy")
import run_kv260 as R

ARCH = "v31-kr260-05x"
VDIR = "busi/tb/vectors_05x_mc"
CFG0 = dict(R.ARCH_CFG[ARCH])


def dump_afi(fd):
    regs = [
        ("FPD_SLCR.afi_fs", 0xFD615000),
        ("AFIFM2.RDCTRL",   0xFD380000),
        ("AFIFM2.RDISSUE",  0xFD380004),
        ("AFIFM2.RDQOS",    0xFD380008),
        ("AFIFM2.RDDEBUG",  0xFD380010),
        ("AFIFM2.WRCTRL",   0xFD380014),
        ("AFIFM2.WRISSUE",  0xFD380018),
        ("AFIFM2.WRQOS",    0xFD38001C),
        ("AFIFM2.WRDEBUG",  0xFD380024),
    ]
    vals = [f"{nm}=0x{R._devmem_rd32(fd, ad):08X}" for nm, ad in regs]
    print("[afi] " + " ".join(vals[:4]))
    print("[afi] " + " ".join(vals[4:]))


def run_seq(b, ddr_raw, exps, outw, seq, label, do_srst=False):
    c = dict(CFG0, outw=outw)
    last_burst = ((outw * 4) + 12544 * 4) % 1024 // 4
    print(f"\n=== {label} | outw={outw} (0x{outw*4:05x}) tail_burst_w={last_burst or 256} ===")
    for k, idx in enumerate(seq):
        if do_srst and k == 0:
            b.wr_csr(R.REG_CR, 0x2)
            time.sleep(0.002)
            b.write_ddr_words(0, ddr_raw)
        # Pre-check sentinel write on first run of each sequence
        if k == 0:
            b.write_ddr_words(outw, [0xDEADC0DE] * c["n_out"])
            pre = b.read_ddr_words(outw + 12496, 48)
            pre_dc = sum(1 for x in pre if x == 0xDEADC0DE)
            print(f"  [pre-check] sentinel 0xDEADC0DE in tail[12496..12543]: {pre_dc}/48")
        res = R.run_single_image(
            b, ARCH, c, VDIR, idx, "e2e_05x_bypass_raw_exp_",
            skip_w=(k > 0 and not do_srst), bypass_ae=True
        )
        g = b.read_ddr_words(outw, 12544)
        exp = exps[idx]
        bad = [(i, g[i], exp[i]) for i in range(12544) if g[i] != exp[i]]
        dc = sum(1 for _, x, _ in bad if x == 0xDEADC0DE)
        time.sleep(0.05)
        g2 = b.read_ddr_words(outw, 12544)
        bad2 = [i for i in range(12544) if g2[i] != exp[i]]
        span = f"[{bad[0][0]}..{bad[-1][0]}]" if bad else "[]"
        samp = " ".join(f"@{i}:{x:x}!={y:x}" for i, x, y in bad[:4])
        print(
            f"  k={k} img={idx} cyc={res['cyc_cnt']} img_err={res['err_img']} "
            f"bad={len(bad)} dead={dc} after50ms={len(bad2)} span={span} {samp}"
        )


def main():
    ddr_raw = R.read_hex_words(os.path.join(VDIR, CFG0["ddr_raw"]), CFG0["ddr_words"])
    exps = [
        R.read_hex_words(os.path.join(VDIR, f"e2e_05x_bypass_raw_exp_{i}.hex"), CFG0["n_out"])
        for i in range(5)
    ]
    max_words = 77824 + CFG0["n_out"] + 64
    b = R.SysfsHugepageBackend(None, R.DEFAULT_CSR_BASE, max_words)
    try:
        print(f"[env] phys_addr=0x{b.phys_addr:08X} max_words={max_words}")
        dump_afi(b.csr_fd)
        b.write_ddr_words(0, ddr_raw)
        # Test 1: 4KB-aligned outw=77824 (NO 48w tail burst; all 49 bursts = 256w)
        run_seq(b, ddr_raw, exps, 77824, [0, 1, 2, 3, 4], "T1 4KB-aligned (256w bursts)")
        # Test 2: shifted +16w outw=77120 (tail burst = 64w [12480..12543])
        run_seq(b, ddr_raw, exps, 77120, [0, 1, 0], "T2 shifted +16w (64w tail)")
        # Test 3: original outw=77104 (tail burst = 48w [12496..12543])
        run_seq(b, ddr_raw, exps, 77104, [0, 1, 0], "T3 original (48w tail)")
        # Test 4: original outw=77104 after SOFT_RESET
        run_seq(b, ddr_raw, exps, 77104, [0, 1], "T4 original + SOFT_RESET", do_srst=True)
        dump_afi(b.csr_fd)
    finally:
        b.close()


if __name__ == "__main__":
    main()
