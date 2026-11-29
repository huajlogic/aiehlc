/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* One launch of the jev prefill blob: 1024 Q4G64 chunks in natural order (row block x 4 + K chunk) -> the DDR image
 * the prefill kernel's plan reads (src/APP/jev/aie/jev_prefill_kernel.cc, JP_W8PRE + JP_W8HC + JP_R = 2): per
 * (row block, K chunk, half) the half's int4 tiles, its 128 int16 conversion factors and the 16 row scales, in the
 * kernel's chunk order (JP_WIDXH), put in DDR order by the plan's own aiehlc_plan_arrange.
 * Build: cc -O2 -shared -fPIC -include <lib build>/aiehlc_plan.h jev_prefill_arrange.c -o arrange.so */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CB 8704
#define HB 4416
#define JR 2
#define WIDXH(rb, kc, h) ((((rb) / JR * 4 + (kc)) * 2 + (h)) * JR + (rb) % JR)

/* the kernel's int8 conversion of one chunk (the same arithmetic as jev_prefill_host.h jph_prechunk) */
static void prechunk(const uint8_t *ch, uint8_t *out) {
    const uint8_t *sb = ch + 8192;
    int16_t fq[256];
    float pw[16];
    memcpy(out, ch, 8192);
    for (int n = 0; n < 16; n++) {
        int mx = 0;
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            mx = b > mx ? b : mx;
        }
        const int pf = ((mx >> 7) & 0xFF) + ((mx & 0x7F) != 0);
        const uint32_t pb = (uint32_t)(pf - 4 > 0 ? pf - 4 : 0) << 23;
        memcpy(&pw[n], &pb, 4);
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            const int e = (b >> 7) & 0xFF, m = e ? ((b & 0x7F) | 0x80) : 0, sh = e - pf + 4;
            int q = 0;
            if (sh >= 0)
                q = m << sh;
            else if (sh > -16) {
                const int k = -sh, h = 1 << (k - 1), r = m & ((1 << k) - 1);
                q = (m >> k) + (r > h || (r == h && ((m >> k) & 1)));
            }
            fq[g * 16 + n] = (int16_t)q;
        }
    }
    memcpy(out + 8192, fq, 512);
    memcpy(out + 8704, pw, 64);
}

long jp_image_bytes(void) { return aiehlc_plan_bytes(0); }

/* nat: 1024 chunks (8704 B) in natural order; dst: jp_image_bytes() bytes */
void jp_launch(const uint8_t *nat, uint8_t *dst) {
    static uint8_t logical[2048 * HB], tmp[8768];
    for (int rb = 0; rb < 256; rb++)
        for (int kc = 0; kc < 4; kc++) {
            prechunk(nat + (size_t)(rb * 4 + kc) * CB, tmp);
            for (int h = 0; h < 2; h++) {
                uint8_t *o = logical + (size_t)WIDXH(rb, kc, h) * HB;
                memcpy(o, tmp + h * 4096, 4096);
                memcpy(o + 4096, tmp + 8192 + h * 256, 256);
                memcpy(o + 4352, tmp + 8704, 64);
            }
        }
    aiehlc_plan_arrange(0, logical, dst);
}
