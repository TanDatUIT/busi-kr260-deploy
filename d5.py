#!/usr/bin/env python3
"""Safe read-only OS/AFI/dmesg/memory inspection on KR260-01 (no TZ-protected DDRC reads)."""
import ctypes, os, subprocess, sys

sys.path.insert(0, "busi/deploy")
import run_kv260 as R


def sh(cmd):
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.stdout.strip()


def main():
    print("=== [1] Safe AFI registers ===")
    fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    try:
        for nm, ad in [
            ("FPD_SLCR.afi_fs", 0xFD615000),
            ("AFIFM2.RDCTRL",   0xFD380000),
            ("AFIFM2.RDISSUE",  0xFD380004),
            ("AFIFM2.RDQOS",    0xFD380008),
            ("AFIFM2.RDDEBUG",  0xFD380010),
            ("AFIFM2.WRCTRL",   0xFD380014),
            ("AFIFM2.WRISSUE",  0xFD380018),
            ("AFIFM2.WRQOS",    0xFD38001C),
            ("AFIFM2.WRDEBUG",  0xFD380024),
        ]:
            print(f"  {nm:16s} (0x{ad:08X}) = 0x{R._devmem_rd32(fd, ad):08X}")
    finally:
        os.close(fd)

    print("\n=== [2] uptime & kernel ===")
    print(sh("uptime; uname -a"))
    print("\n=== [3] /proc/iomem (System RAM / reserved) ===")
    print(sh("grep -iE 'System RAM|reserved|cma|fpga' /proc/iomem | head -n 20"))
    print("\n=== [4] lsmod ===")
    print(sh("lsmod"))
    print("\n=== [5] non-kernel processes ===")
    print(sh("ps -eo pid,user,rss,args | grep -v '\\[' | head -n 25"))
    print("\n=== [6] dmesg (fpga/afi/zocl/cma/ddr/xrt/smmu/pcie) ===")
    print(sh("dmesg | grep -iE 'fpga|afi|zocl|cma|ddr|xrt|smmu|zynq|err|warn' | tail -n 30"))
    print("\n=== [7] /dev/udmabuf* / /dev/dri* / /lib/firmware ===")
    print(sh("ls -la /dev/udmabuf* /dev/dri* 2>&1; ls -lt /lib/firmware | head -n 10"))


if __name__ == "__main__":
    main()
