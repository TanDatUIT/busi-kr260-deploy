/* arm64_cache.c — Minimal EL0 ARMv8 data-cache maintenance helper for DMA buffers. */
#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__)
static size_t arm64_dcache_line_size(void) {
    uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    unsigned int dminline = (unsigned int)((ctr >> 16) & 0xFu);
    size_t sz = (size_t)4u << dminline;
    return (sz >= 16u && sz <= 256u) ? sz : 64u;
}
#endif

void arm64_dc_civac(uintptr_t addr, size_t len) {
#if defined(__aarch64__)
    if (len == 0u) return;
    size_t line = arm64_dcache_line_size();
    uintptr_t p = addr & ~(uintptr_t)(line - 1u);
    uintptr_t end = addr + len;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; p < end; p += line) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)addr;
    (void)len;
#endif
}

void arm64_dc_cvac(uintptr_t addr, size_t len) {
#if defined(__aarch64__)
    if (len == 0u) return;
    size_t line = arm64_dcache_line_size();
    uintptr_t p = addr & ~(uintptr_t)(line - 1u);
    uintptr_t end = addr + len;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; p < end; p += line) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)addr;
    (void)len;
#endif
}
