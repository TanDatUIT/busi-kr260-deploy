#!/usr/bin/env bash
# 01_check_board.sh — Read-only pre-flight check on KR260/KV260 (does NOT touch PL).
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  echo "[ERROR] Please run with sudo: sudo bash $0 $*" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/01_check_board.log"

exec > >(tee "$LOG") 2>&1

echo "=== [01_check_board] $(date '+%Y-%m-%d %H:%M:%S %z') ==="
echo "ROOT=$ROOT"
uname -a
grep -E '^(PRETTY_NAME|VERSION)=' /etc/os-release || true
ip -br a

echo "--- PL Clock (pl0_ref) ---"
grep -E "pl0_ref|pl1_ref" /sys/kernel/debug/clk/clk_summary 2>/dev/null || echo "clk_summary not readable"

echo "--- FPGA Manager & Reserved Memory & CMA ---"
cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo "fpga0 not found"
grep -iE "cma|hugepages" /proc/meminfo | head -n 10
ls -la /sys/firmware/devicetree/base/reserved-memory/buffer@0/ 2>/dev/null || true

echo "--- HWMON (INA260 check) ---"
for h in /sys/class/hwmon/hwmon*; do
  [ -d "$h" ] || continue
  echo "$h: name=$(cat "$h/name" 2>/dev/null || echo '?') pw=$(cat "$h/power1_input" 2>/dev/null || echo '-') mV=$(cat "$h/in1_input" 2>/dev/null || echo '-') mA=$(cat "$h/curr1_input" 2>/dev/null || echo '-')"
done

echo "--- PS<->PL AFI Registers (read-only) & HugePage + ARM64 DC CIVAC Self-Test ---"
python3 - "$ROOT/busi/deploy" <<'PY'
import ctypes, mmap, os, struct, subprocess, sys, time

deploy_dir = sys.argv[1]
fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
try:
    for addr, name in (
        (0xFD615000, "FPD_SLCR.afi_fs (bits[9:8]=00 -> HPM0 32b)"),
        (0xFD380000, "AFIFM2.RDCTRL   (bits[1:0]=01 -> HP0  64b)"),
        (0xFD380014, "AFIFM2.WRCTRL   (bits[1:0]=01 -> HP0  64b)"),
    ):
        page = addr & ~0xFFF
        mm = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ, offset=page)
        val = struct.unpack_from("<I", mm, addr - page)[0]
        mm.close()
        print(f"  0x{addr:08X} {name}: 0x{val:08X}")
finally:
    os.close(fd)

# Test compiling arm64_cache.c and allocating 1x 2 MB HugePage + pagemap contiguity + DC CIVAC
src = os.path.join(deploy_dir, "arm64_cache.c")
so_path = "/tmp/libbusi_arm64_cache.so"
subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", src, "-o", so_path], check=True)
lib = ctypes.CDLL(so_path)
lib.arm64_dc_civac.argtypes = [ctypes.c_uint64, ctypes.c_size_t]

hp_dir = "/sys/kernel/mm/hugepages/hugepages-2048kB"
free_hp = int(open(os.path.join(hp_dir, "free_hugepages")).read().strip())
if free_hp < 1:
    cur_nr = int(open(os.path.join(hp_dir, "nr_hugepages")).read().strip())
    open(os.path.join(hp_dir, "nr_hugepages"), "w").write(f"{cur_nr + 1}\n")
    time.sleep(0.05)

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.mmap.restype = ctypes.c_void_p
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

SZ = 2 * 1024 * 1024
ptr = libc.mmap(None, SZ, 3, 0x02 | 0x20 | 0x40000, -1, 0)
assert ptr and ptr != ctypes.c_void_p(-1).value, f"mmap failed errno={ctypes.get_errno()}"
try:
    ctypes.c_uint32.from_address(ptr).value = 0x12345678
    assert libc.mlock(ptr, SZ) == 0, f"mlock failed errno={ctypes.get_errno()}"
    pm = os.open("/proc/self/pagemap", os.O_RDONLY)
    raw = os.pread(pm, 512 * 8, (ptr // 4096) * 8)
    os.close(pm)
    entries = struct.unpack("<512Q", raw)
    assert all((e >> 63) & 1 for e in entries), "page not present"
    pfns = [e & ((1 << 55) - 1) for e in entries]
    assert pfns[0] != 0 and all(pfns[k] == pfns[0] + k for k in range(512)), "not contiguous!"
    phys = pfns[0] * 4096
    assert phys + SZ <= 0x80000000, f"phys 0x{phys:X} >= 2GB"
    lib.arm64_dc_civac(ptr, SZ)
    print(f"  HugePage 2MB OK: phys_addr=0x{phys:08X} (512/512 contiguous, < 2GB, DC CIVAC OK)")
finally:
    libc.munlock(ptr, SZ)
    libc.munmap(ptr, SZ)
PY

echo "=== CHECK_BOARD: OK (log: $LOG) ==="
