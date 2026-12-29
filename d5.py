#!/usr/bin/env python3
"""Read-only PS/DDRC/AFIFM2/OS state inspection on KR260-01."""
import os, subprocess, sys

sys.path.insert(0, "busi/deploy")
import run_kv260 as R


def sh(cmd):
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.stdout.strip()


def main():
    fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    try:
        groups = [
            ("FPD_SLCR_AFI", 0xFD615000, [0x00, 0x04, 0x08, 0x0C, 0x10, 0x14]),
            ("AFIFM2_HP0",   0xFD380000, [0x00, 0x04, 0x08, 0x10, 0x14, 0x18, 0x1C, 0x24]),
            ("DDRC_CORE",    0xFD070000, [0x00, 0x04, 0x250, 0x254, 0x3FC, 0x400]),
            ("DDRC_PORT3",   0xFD070000, [0x614, 0x618, 0x6A0, 0x6A4, 0x6A8, 0x6AC, 0x6B0]),
        ]
        for name, base, offs in groups:
            parts = []
            for o in offs:
                v = R._devmem_rd32(fd, base + o)
                parts.append(f"+0x{o:03X}=0x{v:08X}")
            print(f"[{name}] " + " ".join(parts))
    finally:
        os.close(fd)

    print("\n--- lsmod ---")
    print(sh("lsmod"))
    print("\n--- uptime & ps (non-kernel) ---")
    print(sh("uptime"))
    print(sh("ps -eo pid,user,rss,args | grep -v '\\[' | head -n 25"))
    print("\n--- dmesg (fpga/afi/zocl/cma/ddr/xrt) ---")
    print(sh("dmesg | grep -iE 'fpga|afi|zocl|cma|ddr|xrt|smmu|err|warn' | tail -n 25"))


if __name__ == "__main__":
    main()
