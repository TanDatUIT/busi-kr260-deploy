#!/usr/bin/env python3
"""
run_kv260.py — Host runner on Kria KV260 PS (Linux) for busi_ae_soc_top (v2 AE->U-Net & v1 legacy).

Supports u-dma-buf (/dev/udmabuf0 + /dev/mem CSR) and PYNQ backends,
INA260 hwmon telemetry, full bit-exact verification, per-stage cycle counters (v2),
and CR.SKIP_WEIGHT_LOAD batch optimization.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import mmap
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUSI_ROOT = os.path.dirname(HERE)
DEFAULT_VEC_DIR = os.path.join(BUSI_ROOT, "tb", "vectors")

DEFAULT_CSR_BASE = 0xA000_0000
CSR_MAP_SIZE = 0x10000

# CSR offsets (busi_axilite_ctrl.sv)
REG_CR = 0x00
REG_SR = 0x04
REG_STAGE = 0x08
REG_CYCLE_CNT = 0x0C
REG_DMA_SRC = 0x10
REG_DMA_DST = 0x14
REG_DMA_LEN = 0x18
# v1 LeNet registers
REG_PRED_CLASS = 0x1C
REG_LOGIT_0 = 0x20
REG_LOGIT_1 = 0x24
REG_LOGIT_2 = 0x28
# Common + v2 per-stage cycle counters (Option A1)
REG_IRQ_EN = 0x2C
REG_CYC_AE = 0x30
REG_CYC_UNET = 0x34
REG_CYC_DMA = 0x38
REG_UNMAPPED_PROBE = 0xFC
UNMAPPED_MAGIC = 0xDEAD_BEEF

N_ACT = 12544
N_LOG = 3
DDR_LOW_LIMIT = 0x8000_0000
DEFAULT_CLK_HZ = 99_999_001.0
CLK_HZ = DEFAULT_CLK_HZ

ARCH_CFG = {
    "v2": {
        "bit": os.path.join(HERE, "busi_ae_unet_v2_kv260.bit"),
        "bit_bin": os.path.join(HERE, "busi_ae_unet_v2_kv260.bit.bin"),
        "ddr": "ddr_v2_ae_unet.hex",
        "exp_prefix": "e2e_v2_exp_",
        "ddr_words": 218279,
        "outw": 218304,
        "act_off": 205735,
        "n_out": 25088,
    },
    "v1": {
        "bit": os.path.join(HERE, "busi_ae_soc_kv260.bit"),
        "bit_bin": os.path.join(HERE, "busi_ae_soc_kv260.bit.bin"),
        "ddr": "ddr.hex",
        "exp_prefix": "e2e_exp_",
        "ddr_words": 386058,
        "outw": 386100,
        "act_off": 373514,
        "n_out": 25091,
    },
    "v1-qat": {
        "bit": os.path.join(HERE, "busi_ae_soc_kv260.bit"),
        "bit_bin": os.path.join(HERE, "busi_ae_soc_kv260.bit.bin"),
        "ddr": "ddr_v2b.hex",
        "exp_prefix": "e2e_exp_v2b_",
        "ddr_words": 386058,
        "outw": 386100,
        "act_off": 373514,
        "n_out": 25091,
    },
}

# Xilinx official PS<->PL AFI bus widths from Vivado 2022.2 psu_init.tcl (v1 & v2 identical)
AFI_CONFIGS = (
    (0xFD61_5000, 0x0000_0300, 0x0000_0000, "FPD_SLCR.afi_fs(HPM0=32b)"),
    (0xFD38_0000, 0x0000_0003, 0x0000_0001, "AFIFM2.RDCTRL(HP0=64b)"),
    (0xFD38_0014, 0x0000_0003, 0x0000_0001, "AFIFM2.WRCTRL(HP0=64b)"),
)
FPD_SLCR_WPROT0 = 0xFD61_0000
HUGEPAGE_2M = 2 * 1024 * 1024


def s32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x1_0000_0000 if (val & 0x8000_0000) else val


def read_hex_words(path: str, expected_len: int | None = None) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        words = [int(line.strip(), 16) & 0xFFFFFFFF for line in f if line.strip()]
    if expected_len is not None and len(words) != expected_len:
        raise ValueError(f"{path}: expected {expected_len} words, got {len(words)}")
    return words


def read_ina260_power() -> dict[str, float] | None:
    """Read INA260 telemetry from /sys/class/hwmon/hwmon* (xlnx_platformstats)."""
    for hw_dir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_path = os.path.join(hw_dir, "name")
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                name = f.read().strip().lower()
        except OSError:
            continue
        if "ina260" not in name:
            continue

        def _read_int(fname: str) -> int | None:
            try:
                with open(os.path.join(hw_dir, fname), "r", encoding="utf-8") as f:
                    return int(f.read().strip())
            except (OSError, ValueError):
                return None

        pw_uw = _read_int("power1_input")
        mv = _read_int("in1_input")
        ma = _read_int("curr1_input")
        if pw_uw is not None and pw_uw > 0:
            watts = pw_uw / 1e6
        elif mv is not None and ma is not None:
            watts = (mv * ma) / 1e6
        elif pw_uw is not None:
            watts = pw_uw / 1e6
        else:
            continue
        return {
            "hwmon": hw_dir,
            "watts": watts,
            "mv": float(mv) if mv is not None else 0.0,
            "ma": float(ma) if ma is not None else 0.0,
        }
    return None


def list_hwmon_names() -> list[str]:
    """List available sysfs hwmon devices for telemetry diagnostics."""
    names: list[str] = []
    for hw_dir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        base = os.path.basename(hw_dir)
        try:
            with open(os.path.join(hw_dir, "name"), "r", encoding="utf-8") as f:
                names.append(f"{base}:{f.read().strip()}")
        except OSError:
            continue
    return names


def measure_idle_power(samples: int = 10, interval_s: float = 0.1) -> dict | None:
    """Measure INA260 idle baseline averaged over multiple samples."""
    vals: list[float] = []
    mvs: list[float] = []
    mas: list[float] = []
    hwmon: str | None = None
    for idx in range(samples):
        pwr = read_ina260_power()
        if pwr is not None:
            hwmon = str(pwr["hwmon"])
            vals.append(float(pwr["watts"]))
            mvs.append(float(pwr["mv"]))
            mas.append(float(pwr["ma"]))
        if idx + 1 < samples:
            time.sleep(interval_s)
    if not vals:
        return None
    n = len(vals)
    return {
        "hwmon": hwmon,
        "n": n,
        "mean": sum(vals) / n,
        "min": min(vals),
        "max": max(vals),
        "mv_mean": sum(mvs) / n,
        "ma_mean": sum(mas) / n,
    }


class PowerSampler:
    """Background INA260 sampler for active power measurement during --bench."""

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.samples: list[float] = []
        self.hwmon: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            pwr = read_ina260_power()
            if pwr is not None:
                self.hwmon = str(pwr["hwmon"])
                self.samples.append(float(pwr["watts"]))
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self.hwmon = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples:
            return None
        n = len(self.samples)
        return {
            "hwmon": self.hwmon,
            "n": n,
            "mean": sum(self.samples) / n,
            "peak": max(self.samples),
            "min": min(self.samples),
        }


class UdmabufBackend:
    """Direct Linux u-dma-buf + /dev/mem CSR backend (O_SYNC uncached DMA)."""

    def __init__(self, csr_base: int, buf_bytes: int):
        phys_paths = [
            "/sys/class/u-dma-buf/udmabuf0/phys_addr",
            "/sys/class/udmabuf/udmabuf0/phys_addr",
        ]
        size_paths = [
            "/sys/class/u-dma-buf/udmabuf0/size",
            "/sys/class/udmabuf/udmabuf0/size",
        ]
        phys_file = next((p for p in phys_paths if os.path.exists(p)), None)
        if phys_file is None:
            raise RuntimeError("udmabuf0 sysfs phys_addr not found (is u-dma-buf loaded?)")

        with open(phys_file, "r", encoding="utf-8") as f:
            self.phys_addr = int(f.read().strip(), 0)

        size_file = next((p for p in size_paths if os.path.exists(p)), None)
        if size_file is not None:
            with open(size_file, "r", encoding="utf-8") as f:
                avail_size = int(f.read().strip(), 0)
            if avail_size < buf_bytes:
                raise RuntimeError(f"udmabuf0 size {avail_size} < required {buf_bytes}")

        assert self.phys_addr + buf_bytes <= DDR_LOW_LIMIT, (
            f"udmabuf phys_addr 0x{self.phys_addr:x} + {buf_bytes} exceeds 32-bit DDR_LOW (< 0x80000000)"
        )

        self.csr_base = csr_base
        self.bit_path = None
        self.clk_hz = DEFAULT_CLK_HZ
        self.buf_bytes = buf_bytes
        self.dma_fd = os.open("/dev/udmabuf0", os.O_RDWR | os.O_SYNC)
        self.dma_mm = mmap.mmap(
            self.dma_fd, buf_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0
        )
        self.csr_fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.csr_mm = mmap.mmap(
            self.csr_fd, CSR_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=csr_base
        )

    def wr_csr(self, off: int, val: int) -> None:
        struct.pack_into("<I", self.csr_mm, off, val & 0xFFFFFFFF)

    def rd_csr(self, off: int) -> int:
        return struct.unpack_from("<I", self.csr_mm, off)[0]

    def write_ddr_words(self, word_offset: int, words) -> None:
        byte_off = word_offset * 4
        if isinstance(words, (bytes, bytearray, memoryview)):
            data = words
        elif hasattr(words, "tobytes"):
            data = words.astype("<u4", copy=False).tobytes()
        else:
            data = struct.pack(f"<{len(words)}I", *[w & 0xFFFFFFFF for w in words])
        self.dma_mm[byte_off : byte_off + len(data)] = data

    def read_ddr_words(self, word_offset: int, count: int) -> list[int]:
        byte_off = word_offset * 4
        raw = self.dma_mm[byte_off : byte_off + count * 4]
        return list(struct.unpack(f"<{count}I", raw))

    def read_ddr_fast(self, word_offset: int, count: int) -> bytes:
        byte_off = word_offset * 4
        return self.dma_mm[byte_off : byte_off + count * 4]

    def close(self) -> None:
        for obj in (getattr(self, "dma_mm", None), getattr(self, "csr_mm", None)):
            if obj is not None:
                obj.close()
        for fd_attr in ("dma_fd", "csr_fd"):
            fd = getattr(self, fd_attr, None)
            if fd is not None:
                os.close(fd)


class PynqBackend:
    """PYNQ Overlay + pynq.allocate contiguous buffer backend."""

    def __init__(self, bit_path: str | None, csr_base: int, buf_words: int):
        import numpy as np
        from pynq import MMIO, Overlay, allocate

        self.np = np
        self.overlay = None
        if bit_path:
            if not os.path.isfile(bit_path):
                raise FileNotFoundError(f"Bitstream not found: {bit_path}")
            if bit_path.endswith(".bit"):
                hwh_path = os.path.splitext(bit_path)[0] + ".hwh"
                if not os.path.isfile(hwh_path):
                    raise FileNotFoundError(f"Matching .hwh not found: {hwh_path}")
            self.overlay = Overlay(bit_path)
            for name, info in self.overlay.ip_dict.items():
                if "busi_ae_soc" in name:
                    csr_base = int(info.get("phys_address", csr_base))
                    break

        self.bit_path = bit_path
        self.csr_base = csr_base
        try:
            self.buf = allocate(shape=(buf_words,), dtype=np.uint32, cacheable=False)
            self.cacheable = False
        except TypeError:
            self.buf = allocate(shape=(buf_words,), dtype=np.uint32)
            self.cacheable = True
        self.phys_addr = int(self.buf.physical_address)
        buf_bytes = buf_words * 4
        assert self.phys_addr + buf_bytes <= DDR_LOW_LIMIT, (
            f"PYNQ buf phys_addr 0x{self.phys_addr:x} + {buf_bytes} exceeds 32-bit DDR_LOW (< 0x80000000)"
        )
        self.mmio = MMIO(csr_base, CSR_MAP_SIZE)

        self.clk_hz = DEFAULT_CLK_HZ
        try:
            try:
                from pynq import Clocks
            except ImportError:
                from pynq.ps import Clocks
            fclk0_mhz = float(Clocks.fclk0_mhz)
            if 1.0 <= fclk0_mhz <= 1000.0:
                self.clk_hz = fclk0_mhz * 1e6
        except Exception:
            pass

    def wr_csr(self, off: int, val: int) -> None:
        self.mmio.write(off, val & 0xFFFFFFFF)

    def rd_csr(self, off: int) -> int:
        return int(self.mmio.read(off))

    def write_ddr_words(self, word_offset: int, words) -> None:
        if isinstance(words, self.np.ndarray) and words.dtype == self.np.uint32:
            arr = words
        else:
            arr = self.np.asarray(words, dtype=self.np.uint32)
        self.buf[word_offset : word_offset + len(arr)] = arr
        self.buf.flush()

    def read_ddr_words(self, word_offset: int, count: int) -> list[int]:
        self.buf.invalidate()
        return [int(x) for x in self.buf[word_offset : word_offset + count]]

    def read_ddr_fast(self, word_offset: int, count: int):
        self.buf.invalidate()
        return self.buf[word_offset : word_offset + count].copy()

    def close(self) -> None:
        if hasattr(self, "buf") and self.buf is not None:
            self.buf.freebuffer()


def _devmem_rd32(fd: int, addr: int) -> int:
    page = addr & ~0xFFF
    mm = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ, offset=page)
    try:
        return struct.unpack_from("<I", mm, addr - page)[0]
    finally:
        mm.close()


def _devmem_wr32(fd: int, addr: int, val: int) -> None:
    page = addr & ~0xFFF
    mm = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=page)
    try:
        struct.pack_into("<I", mm, addr - page, val & 0xFFFFFFFF)
    finally:
        mm.close()


def configure_zynqmp_afi(mem_fd: int) -> None:
    """Ensure ZynqMP PS<->PL AFI bus widths match Vivado BD (HPM0=32b, HP0=64b)."""
    for addr, mask, target, label in AFI_CONFIGS:
        cur = _devmem_rd32(mem_fd, addr)
        if (cur & mask) == (target & mask):
            print(f"[afi] {label}: OK (0x{cur:08X})")
            continue
        if (addr & ~0xFFFF) == (FPD_SLCR_WPROT0 & ~0xFFFF):
            wprot = _devmem_rd32(mem_fd, FPD_SLCR_WPROT0)
            if wprot & 0x1:
                _devmem_wr32(mem_fd, FPD_SLCR_WPROT0, 0)
        nxt = (cur & ~mask) | (target & mask)
        _devmem_wr32(mem_fd, addr, nxt)
        after = _devmem_rd32(mem_fd, addr)
        print(f"[afi] {label}: 0x{cur:08X} -> 0x{after:08X}")


def load_bitbin_fpga_manager(bit_bin_path: str) -> None:
    """Load full .bit.bin via Linux /sys/class/fpga_manager/fpga0/firmware."""
    if not os.path.isfile(bit_bin_path):
        raise FileNotFoundError(f"Bitstream .bit.bin not found: {bit_bin_path}")
    fw_name = f"busi_{os.path.basename(bit_bin_path)}"
    fw_dst = os.path.join("/lib/firmware", fw_name)
    os.makedirs("/lib/firmware", exist_ok=True)
    shutil.copy2(bit_bin_path, fw_dst)
    flags_path = "/sys/class/fpga_manager/fpga0/flags"
    if os.path.exists(flags_path):
        with open(flags_path, "w", encoding="utf-8") as f:
            f.write("0\n")
    with open("/sys/class/fpga_manager/fpga0/firmware", "w", encoding="utf-8") as f:
        f.write(fw_name + "\n")
    with open("/sys/class/fpga_manager/fpga0/state", "r", encoding="utf-8") as f:
        state = f.read().strip()
    if state != "operating":
        raise RuntimeError(f"fpga0 state='{state}' after loading {fw_name} (expected 'operating')")
    print(f"[fpga0] loaded {fw_name} (state={state})")


def ensure_arm64_cache_lib() -> ctypes.CDLL:
    """Compile (if needed) and load minimal ARM64 EL0 DC CIVAC helper shared library."""
    src = os.path.join(HERE, "arm64_cache.c")
    so_path = "/tmp/libbusi_arm64_cache.so"
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Missing cache helper source: {src}")
    need_build = (not os.path.isfile(so_path)) or (os.path.getmtime(src) > os.path.getmtime(so_path))
    if need_build:
        subprocess.run(
            ["gcc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", src, "-o", so_path],
            check=True,
        )
    lib = ctypes.CDLL(so_path)
    lib.arm64_dc_civac.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.arm64_dc_civac.restype = None
    lib.arm64_dc_cvac.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.arm64_dc_cvac.restype = None
    return lib


def read_pl0_clk_hz() -> float:
    """Read actual pl0_ref frequency from Linux clk_summary if readable."""
    clk_path = "/sys/kernel/debug/clk/clk_summary"
    try:
        with open(clk_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts and parts[0] == "pl0_ref" and len(parts) >= 4:
                    hz = float(parts[3])
                    if 1e6 <= hz <= 1e9:
                        return hz
    except OSError:
        pass
    return DEFAULT_CLK_HZ


class SysfsHugepageBackend:
    """Pure Linux sysfs fpga_manager + 2 MB HugePage (ARM64 DC CIVAC) + /dev/mem CSR backend."""

    MAP_PRIVATE = 0x02
    MAP_ANONYMOUS = 0x20
    MAP_HUGETLB = 0x40000
    PROT_READ = 0x1
    PROT_WRITE = 0x2

    def __init__(self, bit_bin_path: str | None, csr_base: int, buf_words: int):
        import numpy as np

        self.np = np
        self.bit_path = bit_bin_path
        self.csr_base = csr_base
        self.ptr = 0
        self.alloc_bytes = HUGEPAGE_2M
        self.csr_mm = None
        self.csr_fd = None

        buf_bytes = buf_words * 4
        if buf_bytes > HUGEPAGE_2M:
            raise RuntimeError(f"Requested DMA buffer {buf_bytes} bytes exceeds 2 MB HugePage")

        self.csr_fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        try:
            if bit_bin_path:
                load_bitbin_fpga_manager(bit_bin_path)
                configure_zynqmp_afi(self.csr_fd)

            self.clk_hz = read_pl0_clk_hz()
            self._cache = ensure_arm64_cache_lib()

            # Reserve 1x 2 MB HugePage if none free
            hp_dir = "/sys/kernel/mm/hugepages/hugepages-2048kB"
            with open(os.path.join(hp_dir, "free_hugepages"), "r", encoding="utf-8") as f:
                free_hp = int(f.read().strip())
            if free_hp < 1:
                with open(os.path.join(hp_dir, "nr_hugepages"), "r", encoding="utf-8") as f:
                    cur_nr = int(f.read().strip())
                with open(os.path.join(hp_dir, "nr_hugepages"), "w", encoding="utf-8") as f:
                    f.write(f"{cur_nr + 1}\n")
                time.sleep(0.05)
                with open(os.path.join(hp_dir, "free_hugepages"), "r", encoding="utf-8") as f:
                    free_hp = int(f.read().strip())
                if free_hp < 1:
                    raise RuntimeError("Failed to allocate 2 MB HugePage (free_hugepages=0)")

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_longlong,
            ]
            libc.mmap.restype = ctypes.c_void_p
            libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.mlock.restype = ctypes.c_int
            libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.munlock.restype = ctypes.c_int
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.munmap.restype = ctypes.c_int
            self._libc = libc

            flags = self.MAP_PRIVATE | self.MAP_ANONYMOUS | self.MAP_HUGETLB
            ptr = libc.mmap(None, self.alloc_bytes, self.PROT_READ | self.PROT_WRITE, flags, -1, 0)
            if not ptr or ptr == ctypes.c_void_p(-1).value:
                err = ctypes.get_errno()
                raise RuntimeError(f"mmap(MAP_HUGETLB, 2MB) failed: errno={err}")
            self.ptr = int(ptr)

            # Fault-in HugePage and pin in RAM
            ctypes.c_uint32.from_address(self.ptr).value = 0
            if libc.mlock(self.ptr, self.alloc_bytes) != 0:
                err = ctypes.get_errno()
                raise RuntimeError(f"mlock(2MB HugePage) failed: errno={err}")

            # Verify all 512 4KB sub-pages are present and strictly physically contiguous
            n_pages = self.alloc_bytes // 4096
            pm_fd = os.open("/proc/self/pagemap", os.O_RDONLY)
            try:
                raw_pm = os.pread(pm_fd, n_pages * 8, (self.ptr // 4096) * 8)
            finally:
                os.close(pm_fd)
            entries = struct.unpack(f"<{n_pages}Q", raw_pm)
            if not all((e >> 63) & 1 for e in entries):
                raise RuntimeError("HugePage pagemap check failed: page not present")
            pfns = [e & ((1 << 55) - 1) for e in entries]
            if pfns[0] == 0:
                raise RuntimeError("pagemap returned PFN=0 (must run with sudo/root)")
            if not all(pfns[k] == pfns[0] + k for k in range(n_pages)):
                raise RuntimeError("HugePage pagemap check failed: non-contiguous physical pages")

            self.phys_addr = pfns[0] * 4096
            assert self.phys_addr + buf_bytes <= DDR_LOW_LIMIT, (
                f"HugePage phys_addr 0x{self.phys_addr:x} + {buf_bytes} exceeds 32-bit DDR_LOW (< 0x80000000)"
            )

            self.buf = np.ctypeslib.as_array((ctypes.c_uint32 * buf_words).from_address(self.ptr))
            # Flush & invalidate any dirty zero cache lines from kernel clear_huge_page()
            self._cache.arm64_dc_civac(self.ptr, self.alloc_bytes)

            self.csr_mm = mmap.mmap(
                self.csr_fd, CSR_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=csr_base
            )
        except Exception:
            self.close()
            raise

    def wr_csr(self, off: int, val: int) -> None:
        struct.pack_into("<I", self.csr_mm, off, val & 0xFFFFFFFF)

    def rd_csr(self, off: int) -> int:
        return struct.unpack_from("<I", self.csr_mm, off)[0]

    def write_ddr_words(self, word_offset: int, words) -> None:
        if isinstance(words, self.np.ndarray) and words.dtype == self.np.uint32:
            arr = words
        else:
            arr = self.np.asarray(words, dtype=self.np.uint32)
        n = len(arr)
        self.buf[word_offset : word_offset + n] = arr
        self._cache.arm64_dc_civac(self.ptr + word_offset * 4, n * 4)

    def read_ddr_words(self, word_offset: int, count: int) -> list[int]:
        self._cache.arm64_dc_civac(self.ptr + word_offset * 4, count * 4)
        return [int(x) for x in self.buf[word_offset : word_offset + count]]

    def read_ddr_fast(self, word_offset: int, count: int):
        self._cache.arm64_dc_civac(self.ptr + word_offset * 4, count * 4)
        return self.buf[word_offset : word_offset + count].copy()

    def close(self) -> None:
        if getattr(self, "csr_mm", None) is not None:
            self.csr_mm.close()
            self.csr_mm = None
        if getattr(self, "csr_fd", None) is not None:
            os.close(self.csr_fd)
            self.csr_fd = None
        if getattr(self, "ptr", 0):
            try:
                self._libc.munlock(self.ptr, self.alloc_bytes)
                self._libc.munmap(self.ptr, self.alloc_bytes)
            finally:
                self.ptr = 0


def select_backend(
    mode: str,
    bit_path: str | None,
    default_bit: str,
    default_bit_bin: str,
    no_load_bit: bool,
    csr_base: int,
    buf_words: int,
):
    buf_bytes = buf_words * 4
    pynq_bit = None if no_load_bit else (bit_path or default_bit)
    sysfs_bin = None if no_load_bit else (bit_path if (bit_path and bit_path.endswith(".bin")) else default_bit_bin)
    if mode == "udmabuf":
        return UdmabufBackend(csr_base, buf_bytes)
    if mode == "pynq":
        return PynqBackend(pynq_bit, csr_base, buf_words)
    if mode == "sysfs":
        return SysfsHugepageBackend(sysfs_bin, csr_base, buf_words)
    if os.path.exists("/dev/udmabuf0") and not bit_path:
        return UdmabufBackend(csr_base, buf_bytes)
    try:
        return PynqBackend(pynq_bit, csr_base, buf_words)
    except ImportError:
        if os.path.exists("/sys/class/fpga_manager/fpga0"):
            return SysfsHugepageBackend(sysfs_bin, csr_base, buf_words)
        if os.path.exists("/dev/udmabuf0"):
            return UdmabufBackend(csr_base, buf_bytes)
        raise RuntimeError("Neither PYNQ nor /sys/class/fpga_manager/fpga0 nor /dev/udmabuf0 found")
    except Exception as pynq_exc:
        if os.path.exists("/dev/udmabuf0"):
            return UdmabufBackend(csr_base, buf_bytes)
        raise RuntimeError(f"PynqBackend init failed: {pynq_exc}") from pynq_exc


def csr_sanity_check(backend, arch: str) -> None:
    """Verify AXI4-Lite CSR unmapped magic, arch-specific 0x1C, and idle SR before DDR/DMA."""
    val_fc = backend.rd_csr(REG_UNMAPPED_PROBE)
    if val_fc != UNMAPPED_MAGIC:
        raise RuntimeError(
            f"CSR sanity-check FAILED: rd_csr(0xFC)=0x{val_fc:08X}, expected 0x{UNMAPPED_MAGIC:08X} "
            f"(check bitstream / pl_clk0 / CSR base 0x{backend.csr_base:08X})"
        )

    val_1c = backend.rd_csr(REG_PRED_CLASS)
    if arch == "v2" and val_1c != UNMAPPED_MAGIC:
        raise RuntimeError(
            f"CSR sanity-check FAILED for --arch v2: rd_csr(0x1C)=0x{val_1c:08X}, "
            f"expected 0x{UNMAPPED_MAGIC:08X} (wrong bitstream loaded? looks like v1 instead of v2)"
        )
    if arch != "v2" and val_1c == UNMAPPED_MAGIC:
        raise RuntimeError(
            f"CSR sanity-check FAILED for --arch {arch}: rd_csr(0x1C)=0x{UNMAPPED_MAGIC:08X} "
            f"(wrong bitstream loaded? looks like v2 instead of v1)"
        )

    sr = backend.rd_csr(REG_SR)
    if sr & 0x1:
        stage = backend.rd_csr(REG_STAGE)
        raise RuntimeError(
            f"CSR sanity-check FAILED: SR.BUSY=1 before start (SR=0x{sr:08X}, STAGE={stage}); "
            "aborting before DDR write/DMA — reload bitstream or reset PL"
        )
    if sr & 0x8:
        print(f"[WARN] SR.ERROR=1 sticky before start (SR=0x{sr:08X})")

    print(f"[sanity] CSR OK (0xFC=0x{val_fc:08X}, 0x1C=0x{val_1c:08X}, SR=0x{sr:08X})")


def run_single_image(
    backend,
    arch: str,
    cfg: dict,
    vec_dir: str,
    img_id: int,
    exp_prefix: str,
    skip_w: bool = False,
    timeout_s: float = 5.0,
) -> dict:
    act_off = cfg["act_off"]
    outw = cfg["outw"]
    n_out = cfg["n_out"]

    x_words = read_hex_words(os.path.join(vec_dir, f"x_q_{img_id}.hex"), N_ACT)
    exp_words = read_hex_words(os.path.join(vec_dir, f"{exp_prefix}{img_id}.hex"), n_out)

    backend.write_ddr_words(act_off, x_words)
    backend.write_ddr_words(outw, [0xDEAD_C0DE] * n_out)

    phys = backend.phys_addr
    backend.wr_csr(REG_DMA_SRC, phys)
    backend.wr_csr(REG_DMA_DST, phys + outw * 4)
    backend.wr_csr(REG_IRQ_EN, 1)
    backend.wr_csr(REG_SR, 0x2)  # W1C DONE
    t0 = time.perf_counter()
    cr_val = 0x5 if (arch == "v2" and skip_w) else 0x1
    backend.wr_csr(REG_CR, cr_val)

    while True:
        sr = backend.rd_csr(REG_SR)
        if sr & 0x8:
            raise RuntimeError(f"DMA/SoC error asserted on img {img_id} (SR=0x{sr:08x})")
        if sr & 0x2:
            break
        if time.perf_counter() - t0 > timeout_s:
            stage = backend.rd_csr(REG_STAGE)
            raise TimeoutError(f"Timeout waiting SR.DONE on img {img_id} (SR=0x{sr:08x}, STAGE={stage})")

    wall_s = time.perf_counter() - t0
    cyc_cnt = backend.rd_csr(REG_CYCLE_CNT)
    got_out = backend.read_ddr_words(outw, n_out)
    err_mask = sum(1 for i in range(N_ACT) if got_out[i] != exp_words[i])
    err_img = sum(1 for i in range(N_ACT) if got_out[N_ACT + i] != exp_words[N_ACT + i])

    clk_hz = getattr(backend, "clk_hz", DEFAULT_CLK_HZ)
    res = {
        "img_id": img_id,
        "cyc_cnt": cyc_cnt,
        "core_ms": (cyc_cnt / clk_hz) * 1e3,
        "wall_ms": wall_s * 1e3,
        "err_mask": err_mask,
        "err_img": err_img,
    }
    if arch == "v2":
        cyc_ae = backend.rd_csr(REG_CYC_AE)
        cyc_unet = backend.rd_csr(REG_CYC_UNET)
        cyc_dma = backend.rd_csr(REG_CYC_DMA)
        res.update(
            {
                "cyc_ae": cyc_ae,
                "cyc_unet": cyc_unet,
                "cyc_dma": cyc_dma,
                "ae_ms": (cyc_ae / clk_hz) * 1e3,
                "unet_ms": (cyc_unet / clk_hz) * 1e3,
                "dma_ms": (cyc_dma / clk_hz) * 1e3,
                "err_cyc": int(cyc_cnt != (cyc_ae + cyc_unet + cyc_dma + 1)),
            }
        )
    else:
        pred_cls = backend.rd_csr(REG_PRED_CLASS) & 0x3
        csr_logits = [backend.rd_csr(REG_LOGIT_0), backend.rd_csr(REG_LOGIT_1), backend.rd_csr(REG_LOGIT_2)]
        res.update(
            {
                "pred_class": pred_cls,
                "logits_s32": [s32(v) for v in csr_logits],
                "err_s2mm_log": sum(1 for i in range(N_LOG) if got_out[2 * N_ACT + i] != exp_words[2 * N_ACT + i]),
                "err_csr_log": sum(1 for i in range(N_LOG) if csr_logits[i] != exp_words[2 * N_ACT + i]),
            }
        )
    return res


def preload_input_for_backend(backend, words):
    """Pre-pack 12,544-word input once into backend-native contiguous representation."""
    if isinstance(backend, (PynqBackend, SysfsHugepageBackend)):
        return backend.np.ascontiguousarray(words, dtype=backend.np.uint32)
    if isinstance(backend, UdmabufBackend):
        if isinstance(words, (bytes, bytearray)):
            return words
        if hasattr(words, "tobytes"):
            return words.astype("<u4", copy=False).tobytes()
        return struct.pack(f"<{len(words)}I", *[int(w) & 0xFFFFFFFF for w in words])
    return words


def run_bench_image(
    backend,
    arch: str,
    cfg: dict,
    x_preloaded,
    skip_w: bool = False,
    timeout_s: float = 5.0,
) -> tuple[int, float]:
    """Pure HW+DMA benchmark iteration: preloaded RAM -> DDR -> CR.START -> poll -> fast DDR read."""
    outw = cfg["outw"]
    n_out = cfg["n_out"]
    phys = backend.phys_addr
    cr_val = 0x5 if (arch == "v2" and skip_w) else 0x1

    backend.write_ddr_words(cfg["act_off"], x_preloaded)
    backend.wr_csr(REG_DMA_SRC, phys)
    backend.wr_csr(REG_DMA_DST, phys + outw * 4)
    backend.wr_csr(REG_IRQ_EN, 1)
    backend.wr_csr(REG_SR, 0x2)  # W1C DONE
    t0 = time.perf_counter()
    backend.wr_csr(REG_CR, cr_val)

    while True:
        sr = backend.rd_csr(REG_SR)
        if sr & 0x8:
            raise RuntimeError(f"DMA/SoC error asserted during --bench (SR=0x{sr:08x})")
        if sr & 0x2:
            break
        if time.perf_counter() - t0 > timeout_s:
            stage = backend.rd_csr(REG_STAGE)
            raise TimeoutError(f"Timeout waiting SR.DONE during --bench (SR=0x{sr:08x}, STAGE={stage})")

    cyc_cnt = backend.rd_csr(REG_CYCLE_CNT)
    _ = backend.read_ddr_fast(outw, n_out) if hasattr(backend, "read_ddr_fast") else backend.read_ddr_words(outw, n_out)
    clk_hz = getattr(backend, "clk_hz", DEFAULT_CLK_HZ)
    return cyc_cnt, (cyc_cnt / clk_hz) * 1e3


def load_batch_npz(path: str) -> dict:
    """Load binary batch arrays from .npz (x_q [N,12544] uint32 + optional golden arrays)."""
    import numpy as np

    with np.load(path) as data:
        if "x_q" not in data:
            raise ValueError(f"{path}: missing required 'x_q' array")
        x_q = np.ascontiguousarray(data["x_q"], dtype=np.uint32)
        if x_q.ndim != 2 or x_q.shape[1] != N_ACT or x_q.shape[0] < 1:
            raise ValueError(f"{path}: x_q shape must be (N>=1, {N_ACT}), got {x_q.shape}")
        n = x_q.shape[0]
        batch = {"x_q": x_q, "n": n}
        for key, cols in (("exp_mask", N_ACT), ("exp_ae", N_ACT), ("exp_logits", N_LOG)):
            if key in data:
                arr = np.ascontiguousarray(data[key], dtype=np.uint32)
                if arr.shape != (n, cols):
                    raise ValueError(f"{path}: {key} shape must be ({n}, {cols}), got {arr.shape}")
                batch[key] = arr
    return batch


def run_batch_npz(
    backend,
    arch: str,
    cfg: dict,
    batch: dict,
    out_npz: str,
    no_skip_weight: bool,
    timeout_s: float = 5.0,
) -> int:
    """Execute N images from .npz batch, verify any supplied golden arrays (0 LSB), save hw_out.npz."""
    import numpy as np

    x_q = batch["x_q"]
    n = batch["n"]
    act_off = cfg["act_off"]
    outw = cfg["outw"]
    n_out = cfg["n_out"]
    phys = backend.phys_addr
    clk_hz = getattr(backend, "clk_hz", DEFAULT_CLK_HZ)

    out_mask = np.zeros((n, N_ACT), dtype=np.uint32)
    out_ae = np.zeros((n, N_ACT), dtype=np.uint32)
    cyc_tot = np.zeros(n, dtype=np.uint32)
    if arch == "v2":
        cyc_ae = np.zeros(n, dtype=np.uint32)
        cyc_unet = np.zeros(n, dtype=np.uint32)
        cyc_dma = np.zeros(n, dtype=np.uint32)
    else:
        out_logits = np.zeros((n, N_LOG), dtype=np.uint32)

    tot_errs = 0
    tot_mask_errs = 0
    tot_ae_errs = 0
    tot_cyc_errs = 0
    tot_log_errs = 0

    t_start = time.perf_counter()
    for i in range(n):
        use_skip = (arch == "v2") and (not no_skip_weight) and (i > 0)
        cr_val = 0x5 if use_skip else 0x1
        x_pre = preload_input_for_backend(backend, x_q[i])

        backend.write_ddr_words(act_off, x_pre)
        backend.wr_csr(REG_DMA_SRC, phys)
        backend.wr_csr(REG_DMA_DST, phys + outw * 4)
        backend.wr_csr(REG_IRQ_EN, 1)
        backend.wr_csr(REG_SR, 0x2)  # W1C DONE
        t0 = time.perf_counter()
        backend.wr_csr(REG_CR, cr_val)

        while True:
            sr = backend.rd_csr(REG_SR)
            if sr & 0x8:
                raise RuntimeError(f"DMA/SoC error asserted on batch[{i}] (SR=0x{sr:08x})")
            if sr & 0x2:
                break
            if time.perf_counter() - t0 > timeout_s:
                stage = backend.rd_csr(REG_STAGE)
                raise TimeoutError(f"Timeout waiting SR.DONE on batch[{i}] (SR=0x{sr:08x}, STAGE={stage})")

        cyc = backend.rd_csr(REG_CYCLE_CNT)
        cyc_tot[i] = cyc
        raw = backend.read_ddr_fast(outw, n_out) if hasattr(backend, "read_ddr_fast") else backend.read_ddr_words(outw, n_out)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            got = np.frombuffer(raw, dtype="<u4")
        else:
            got = np.asarray(raw, dtype=np.uint32)

        out_mask[i] = got[:N_ACT]
        out_ae[i] = got[N_ACT : 2 * N_ACT]

        img_errs = 0
        if "exp_mask" in batch:
            em = int(np.count_nonzero(out_mask[i] != batch["exp_mask"][i]))
            tot_mask_errs += em
            img_errs += em
        if "exp_ae" in batch:
            ea = int(np.count_nonzero(out_ae[i] != batch["exp_ae"][i]))
            tot_ae_errs += ea
            img_errs += ea

        if arch == "v2":
            c_ae = backend.rd_csr(REG_CYC_AE)
            c_un = backend.rd_csr(REG_CYC_UNET)
            c_dm = backend.rd_csr(REG_CYC_DMA)
            cyc_ae[i] = c_ae
            cyc_unet[i] = c_un
            cyc_dma[i] = c_dm
            ec = int(cyc != (c_ae + c_un + c_dm + 1))
            tot_cyc_errs += ec
            img_errs += ec
        else:
            csr_log = np.asarray(
                [backend.rd_csr(REG_LOGIT_0), backend.rd_csr(REG_LOGIT_1), backend.rd_csr(REG_LOGIT_2)],
                dtype=np.uint32,
            )
            out_logits[i] = csr_log
            if "exp_logits" in batch:
                el = int(np.count_nonzero(got[2 * N_ACT : 2 * N_ACT + N_LOG] != batch["exp_logits"][i]))
                el += int(np.count_nonzero(csr_log != batch["exp_logits"][i]))
                tot_log_errs += el
                img_errs += el

        tot_errs += img_errs
        if i == 0 or (i + 1) % 25 == 0 or (i + 1) == n or img_errs > 0:
            core_ms = (cyc / clk_hz) * 1e3
            print(f"[batch {i + 1}/{n}] cyc={cyc} ({core_ms:.2f} ms core) img_errs={img_errs}")

    dt_s = time.perf_counter() - t_start
    save_dict = {
        "out_mask": out_mask,
        "out_ae": out_ae,
        "cyc_tot": cyc_tot,
        "clk_hz": np.asarray([clk_hz], dtype=np.float64),
    }
    if arch == "v2":
        save_dict.update({"cyc_ae": cyc_ae, "cyc_unet": cyc_unet, "cyc_dma": cyc_dma})
    else:
        save_dict["out_logits"] = out_logits
    np.savez(out_npz, **save_dict)

    print(
        f"[batch summary] {n} imgs in {dt_s:.2f}s ({(dt_s / n) * 1e3:.2f} ms/img, {n / dt_s:.2f} FPS) | "
        f"errs(mask={tot_mask_errs}, ae={tot_ae_errs}, cyc={tot_cyc_errs}, logits={tot_log_errs}) | saved={out_npz}"
    )
    return tot_errs


def count_image_errors(res: dict, arch: str) -> int:
    if arch == "v2":
        return res["err_mask"] + res["err_img"] + res["err_cyc"]
    return res["err_mask"] + res["err_img"] + res["err_s2mm_log"] + res["err_csr_log"]


def main() -> int:
    ap = argparse.ArgumentParser(description="KV260 PS runner for busi_ae_soc_top (v2, v1, v1-qat)")
    ap.add_argument("--arch", choices=("v2", "v1", "v1-qat"), default="v2", help="Hardware architecture preset (default: v2 AE->UNet)")
    ap.add_argument("--backend", choices=("auto", "pynq", "sysfs", "udmabuf"), default="auto")
    ap.add_argument("--bit", default=None, help="Path to .bit/.xsa")
    ap.add_argument("--no-load-bit", action="store_true", help="Do not load bitstream in PynqBackend when --bit is omitted")
    ap.add_argument("--ddr", default=None, help="Override DDR hex filename/path")
    ap.add_argument("--exp-prefix", default=None, help="Override expected golden hex prefix")
    ap.add_argument("--base", default=f"0x{DEFAULT_CSR_BASE:08X}", help="AXI4-Lite CSR base address")
    ap.add_argument("--vectors", default=DEFAULT_VEC_DIR, help="Directory containing DDR and golden hex vectors")
    ap.add_argument("--images", nargs="+", type=int, default=[0, 2], help="Image indices to run (default: 0 2)")
    ap.add_argument("--all", action="store_true", help="Run all 5 images (0..4)")
    ap.add_argument("--batch-npz", default=None, help="Binary .npz batch (x_q [N,12544] uint32 + optional exp_mask/exp_ae)")
    ap.add_argument("--out-npz", default="hw_out.npz", help="Output .npz path when --batch-npz is used (default: hw_out.npz)")
    ap.add_argument("--no-skip-weight", action="store_true", help="Disable CR.SKIP_WEIGHT_LOAD on v2 images 2..N")
    ap.add_argument("--bench", type=int, default=0, help="Pure HW+DMA benchmark iterations using preloaded RAM inputs")
    ap.add_argument("--dry-run", action="store_true", help="Verify vectors & layout without accessing FPGA hardware")
    args = ap.parse_args()

    cfg = ARCH_CFG[args.arch]
    ddr_name = args.ddr or cfg["ddr"]
    ddr_path = ddr_name if os.path.isabs(ddr_name) else os.path.join(args.vectors, ddr_name)
    exp_prefix = args.exp_prefix or cfg["exp_prefix"]
    buf_words = cfg["outw"] + cfg["n_out"]
    buf_bytes = buf_words * 4

    img_ids = list(range(5)) if args.all else args.images
    csr_base = int(args.base, 0)

    ddr_words = read_hex_words(ddr_path, cfg["ddr_words"])
    batch = load_batch_npz(args.batch_npz) if args.batch_npz else None

    if batch is None:
        for img_id in img_ids:
            read_hex_words(os.path.join(args.vectors, f"x_q_{img_id}.hex"), N_ACT)
            exp = read_hex_words(os.path.join(args.vectors, f"{exp_prefix}{img_id}.hex"), cfg["n_out"])
            if args.dry_run:
                if args.arch == "v2":
                    print(f"[dry-run v2] img {img_id}: vectors OK ({cfg['n_out']} words)")
                else:
                    exp_logits = [s32(exp[2 * N_ACT + k]) for k in range(N_LOG)]
                    print(f"[dry-run {args.arch}] img {img_id}: vectors OK ({cfg['n_out']} words), exp_logits={exp_logits}")
    elif args.dry_run:
        opt_keys = [k for k in ("exp_mask", "exp_ae", "exp_logits") if k in batch]
        print(
            f"[dry-run {args.arch}] batch={args.batch_npz}: {batch['n']} images OK "
            f"(golden={opt_keys or 'none'}), out_npz={args.out_npz}"
        )

    if args.dry_run:
        pwr = read_ina260_power()
        ina_str = f"{pwr['watts']:.3f}W" if pwr else "n/a (not on board)"
        print(
            f"[dry-run {args.arch}] ddr={os.path.basename(ddr_path)} ({len(ddr_words)} words), "
            f"buf_bytes={buf_bytes}, csr_base=0x{csr_base:08X}, ina260={ina_str}"
        )
        return 0

    try:
        backend = select_backend(
            args.backend, args.bit, cfg["bit"], cfg["bit_bin"], args.no_load_bit, csr_base, buf_words
        )
    except (RuntimeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    try:
        print(
            f"[kv260 {args.arch}] backend={type(backend).__name__} phys_addr=0x{backend.phys_addr:08X} "
            f"buf_bytes={buf_bytes} csr_base=0x{backend.csr_base:08X} "
            f"clk_mhz={backend.clk_hz / 1e6:.6f} bit={backend.bit_path or 'none'}"
        )
        try:
            csr_sanity_check(backend, args.arch)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

        backend.write_ddr_words(0, ddr_words)

        tot_errs = 0
        if batch is not None:
            tot_errs += run_batch_npz(backend, args.arch, cfg, batch, args.out_npz, args.no_skip_weight)
        else:
            for idx, img_id in enumerate(img_ids):
                use_skip = (args.arch == "v2") and (not args.no_skip_weight) and (idx > 0)
                res = run_single_image(backend, args.arch, cfg, args.vectors, img_id, exp_prefix, skip_w=use_skip)
                img_errs = count_image_errors(res, args.arch)
                if args.arch == "v2":
                    print(
                        f"[img {img_id}] tot={res['cyc_cnt']} ({res['core_ms']:.2f} ms, wall {res['wall_ms']:.2f} ms) | "
                        f"AE={res['ae_ms']:.2f}ms UNet={res['unet_ms']:.2f}ms DMA={res['dma_ms']:.2f}ms | "
                        f"errs(mask={res['err_mask']}, img={res['err_img']}, cyc={res['err_cyc']})"
                    )
                else:
                    print(
                        f"[img {img_id}] cyc={res['cyc_cnt']} ({res['core_ms']:.2f} ms core, {res['wall_ms']:.2f} ms wall) "
                        f"| pred={res['pred_class']} logits={res['logits_s32']} "
                        f"| errs(mask={res['err_mask']}, img={res['err_img']}, s2mm_log={res['err_s2mm_log']}, csr_log={res['err_csr_log']})"
                    )
                tot_errs += img_errs

        if args.bench > 0:
            # KV-02: pre-load uint32 inputs in RAM before power sampling; zero SD I/O or sentinel overhead inside loop
            if batch is not None:
                n_pre = min(args.bench, batch["n"])
                bench_inputs = [preload_input_for_backend(backend, batch["x_q"][k]) for k in range(n_pre)]
            else:
                bench_inputs = [
                    preload_input_for_backend(
                        backend, read_hex_words(os.path.join(args.vectors, f"x_q_{img_id}.hex"), N_ACT)
                    )
                    for img_id in img_ids
                ]

            idle_pwr = measure_idle_power(samples=10, interval_s=0.1)
            sampler = PowerSampler(interval_s=0.02)
            core_ms_sum = 0.0
            n_bench_in = len(bench_inputs)
            bench_use_skip = (args.arch == "v2") and (not args.no_skip_weight)
            sampler.start()
            t_b0 = time.perf_counter()
            try:
                for k in range(args.bench):
                    _, c_ms = run_bench_image(
                        backend, args.arch, cfg, bench_inputs[k % n_bench_in], skip_w=bench_use_skip
                    )
                    core_ms_sum += c_ms
            finally:
                active_pwr = sampler.stop()
            dt_per_img = (time.perf_counter() - t_b0) / args.bench
            fps = 1.0 / dt_per_img
            avg_core_ms = core_ms_sum / args.bench

            pwr_ok = (
                idle_pwr is not None
                and active_pwr is not None
                and idle_pwr["mean"] > 0.0
                and active_pwr["mean"] > 0.0
            )
            if pwr_ok:
                p_idle = idle_pwr["mean"]
                p_act = active_pwr["mean"]
                p_peak = active_pwr["peak"]
                delta_p = p_act - p_idle
                mj_total = p_act * dt_per_img * 1e3
                mj_delta = delta_p * dt_per_img * 1e3
                print(
                    f"[power] INA260 ({active_pwr['hwmon'] or idle_pwr['hwmon']}): "
                    f"Idle={p_idle:.3f} W (n={idle_pwr['n']}), "
                    f"Active mean={p_act:.3f} W / peak={p_peak:.3f} W (n={active_pwr['n']}), "
                    f"dP={delta_p:+.3f} W"
                )
                print(
                    f"[bench] {args.bench} runs (pure HW+DMA, preloaded RAM): "
                    f"{dt_per_img * 1e3:.2f} ms/img ({fps:.2f} FPS) | "
                    f"core_avg={avg_core_ms:.2f} ms | "
                    f"Energy: SOM_total={mj_total:.2f} mJ/img, dP={mj_delta:+.2f} mJ/img"
                )
            else:
                if idle_pwr is not None:
                    print(f"[power] INA260 idle snapshot: {idle_pwr['mean']:.3f} W (n={idle_pwr['n']})")
                if active_pwr is not None:
                    print(
                        f"[power] INA260 active snapshot: mean={active_pwr['mean']:.3f} W / "
                        f"peak={active_pwr['peak']:.3f} W (n={active_pwr['n']})"
                    )
                print(f"[power] INA260 unavailable or 0 W; hwmon list: {list_hwmon_names()}")
                print(
                    f"[bench] {args.bench} runs (pure HW+DMA, preloaded RAM): "
                    f"{dt_per_img * 1e3:.2f} ms/img ({fps:.2f} FPS) | core_avg={avg_core_ms:.2f} ms"
                )
        else:
            pwr = read_ina260_power()
            if pwr is not None and pwr["watts"] > 0.0:
                print(
                    f"[power] INA260 (idle snapshot, {pwr['hwmon']}): "
                    f"{pwr['watts']:.3f} W ({pwr['mv']:.1f} mV, {pwr['ma']:.1f} mA)"
                )
            else:
                print(f"[power] INA260 unavailable or 0 W; hwmon list: {list_hwmon_names()}")

        print(f"RESULT: {'PASS (0 LSB)' if tot_errs == 0 else f'FAIL (tot_errs={tot_errs})'}")
        return 0 if tot_errs == 0 else 1
    finally:
        backend.close()


if __name__ == "__main__":
    sys.exit(main())
