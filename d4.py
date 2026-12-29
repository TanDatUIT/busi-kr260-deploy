#!/usr/bin/env python3
"""Binary isolation test on KR260-01: /dev/mem O_SYNC vs HugePage + v3.1 vs v3.0 @ 100 MHz."""
import gzip, mmap, os, struct, sys, urllib.request

sys.path.insert(0, "busi/deploy")
import run_kv260 as R

VDIR = "busi/tb/vectors_05x_mc"
V30_URL = "https://github.com/TanDatUIT/busi-kr260-deploy/releases/download/v3.1-fmax-kr260-mc-05x/v30_kr260.bit.bin.gz"


def devmem_read_words(fd, phys_addr, count):
    """Uncached O_SYNC physical read directly from /dev/mem (bypasses ARM64 L1/L2 cache)."""
    page_base = phys_addr & ~0xFFF
    off = phys_addr - page_base
    map_len = ((off + count * 4 + 0xFFF) & ~0xFFF)
    mm = mmap.mmap(fd, map_len, mmap.MAP_SHARED, mmap.PROT_READ, offset=page_base)
    try:
        return list(struct.unpack_from(f"<{count}I", mm, off))
    finally:
        mm.close()


def test_bit(label, arch, bit_bin, ddr_raw, exps):
    print(f"\n================ {label} ({arch}) ================")
    cfg0 = dict(R.ARCH_CFG[arch])
    max_words = 77824 + cfg0["n_out"] + 64
    b = R.SysfsHugepageBackend(bit_bin, R.DEFAULT_CSR_BASE, max_words)
    try:
        print(f"[env] phys=0x{b.phys_addr:08X} bit={bit_bin}")
        b.write_ddr_words(0, ddr_raw)
        for ow, tag in ((77824, "4KB-aligned"), (77104, "orig-48w")):
            c = dict(cfg0, outw=ow)
            for k, idx in enumerate((0, 1, 0)):
                R.run_single_image(
                    b, arch, c, VDIR, idx, "e2e_05x_bypass_raw_exp_",
                    skip_w=(k > 0), bypass_ae=True
                )
                g_hp = b.read_ddr_words(ow, 12544)
                tail_phys = b.phys_addr + (ow + 12480) * 4
                g_dm = devmem_read_words(b.csr_fd, tail_phys, 64)
                exp = exps[idx]
                bad_hp = [i for i in range(12544) if g_hp[i] != exp[i]]
                dc_hp = sum(1 for i in bad_hp if g_hp[i] == 0xDEADC0DE)
                bad_dm = [12480 + j for j in range(64) if g_dm[j] != exp[12480 + j]]
                dc_dm = sum(1 for j in range(64) if g_dm[j] == 0xDEADC0DE)
                hp_vs_dm = sum(1 for j in range(64) if g_hp[12480 + j] != g_dm[j])
                print(
                    f"  [{tag}] k={k} img={idx} | HP: bad={len(bad_hp)} dead={dc_hp} "
                    f"| DEVMEM_OSYNC_tail64: bad={len(bad_dm)} dead={dc_dm} | hp!=dm:{hp_vs_dm} "
                    f"| dm[48..50]={[hex(x) for x in g_dm[48:51]]} exp={[hex(x) for x in exp[12528:12531]]}"
                )
    finally:
        b.close()


def main():
    print("[cmdline] " + open("/proc/cmdline").read().strip())
    cfg = R.ARCH_CFG["v31-kr260-05x"]
    ddr_raw = R.read_hex_words(os.path.join(VDIR, cfg["ddr_raw"]), cfg["ddr_words"])
    exps = [
        R.read_hex_words(os.path.join(VDIR, f"e2e_05x_bypass_raw_exp_{i}.hex"), cfg["n_out"])
        for i in range(2)
    ]

    # 1) Test currently-deployed v3.1 (166.67 MHz PLLE4_ADV)
    test_bit("TEST A: v3.1 166.67 MHz PLLE4", "v31-kr260-05x", cfg["bit_bin"], ddr_raw, exps)

    # 2) Fetch v3.0 (100 MHz, 0-PLL, proven 892/892=0 LSB on KR260-02) and test on THIS KR260-01!
    v30_gz = "/tmp/v30_kr260.bit.bin.gz"
    v30_bin = "/tmp/v30_kr260.bit.bin"
    if not os.path.isfile(v30_bin):
        print(f"\n[dl] fetching {V30_URL}")
        urllib.request.urlretrieve(V30_URL, v30_gz)
        with gzip.open(v30_gz, "rb") as fin, open(v30_bin, "wb") as fout:
            fout.write(fin.read())
    test_bit("TEST B: v3.0 100 MHz 0-PLL on KR260-01", "v30-kr260-05x", v30_bin, ddr_raw, exps)


if __name__ == "__main__":
    main()
