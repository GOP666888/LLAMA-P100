#pragma once

// Pascal sm_60 Q4_K MMVQ kernel ported from Kmic-68/llama.cpp p100-optimizations.
// Only selected for pure sm_60 builds; all other types keep upstream kernels.

#include "vecdotq.cuh"

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600

// c += a.lo*b.lo + a.hi*b.hi, signed 16-bit halves (multiply half of dp4a on sm_60)
static __device__ __forceinline__ int p100_mad16x2(const int a, const int b, int c) {
    asm("{ .reg .s16 al,ah,bl,bh;\n\t"
        "mov.b32 {al,ah}, %1;\n\t"
        "mov.b32 {bl,bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\t"
        "mad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+r"(c) : "r"(a), "r"(b));
    return c;
}

// q8_1 int -> (256*y0, 256*y2) and sext (y1, y3) as 16-bit halves
static __device__ __forceinline__ void p100_k45_y(const int u, int & y02, int & y13) {
    asm("prmt.b32 %0, %1, 0, 0x2404;" : "=r"(y02) : "r"(u));
    asm("prmt.b32 %0, %1, 0, 0xB391;" : "=r"(y13) : "r"(u));
}

// chunk j's two sub-block scales from the three 32-bit words of block.scales
static __device__ __forceinline__ void p100_k45_scales(const int w1, const int w2, const int w3, const int j, int sc[2], int m[2]) {
    const int jm = j & 1;
    const uint32_t s0 = ((uint32_t) w1 >> (16*jm)) & 0xffff;
    const uint32_t s2 = ((uint32_t) w2 >> (16*jm)) & 0xffff;
    const uint32_t s4 = ((uint32_t) w3 >> (16*jm)) & 0xffff;
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    const uint32_t a0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
    const uint32_t a1 = ((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
    sc[0] = a0 & 0xff; sc[1] = (a0 >> 8) & 0xff;
    m[0]  = a1 & 0xff; m[1]  = (a1 >> 8) & 0xff;
}

// Q4_K. Element = dm.x*sc*q - dm.y*m. VDR=4 gives one thread 16 consecutive
// values of each sub-block. Integer arithmetic is exact; only float order differs.
static __device__ __forceinline__ float p100_k4_dot(
    const uint8_t * blk, const block_q8_1 * __restrict__ bq8_1, const int iqs) {

    // block_q4_K is dm, scales[12], qs[128]; size 144, 16-byte multiple.
    const uint8_t * qs = blk + 16;
    const int4 hdr = *(const int4 *) blk;

    const int j = iqs / 8;        // 32-byte chunk: sub-blocks 2j and 2j+1
    const int h = (iqs / 4) % 2;  // which 16 values of each sub-block

    const int4 v4 = *(const int4 *) (qs + 32*j + 16*h);
    const int  v[4] = { v4.x, v4.y, v4.z, v4.w };

    int ua[4], ub[4], dsa, dsb;
    {
        const char * yp = (const char *) bq8_1 + 2*j*(int) sizeof(block_q8_1);
        const int * pa = (const int *) (yp + 4 + 16*h);
        const int * pb = (const int *) (yp + 40 + 16*h);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            ua[l] = pa[l];
            ub[l] = pb[l];
        }
        dsa = *(const int *) yp;
        dsb = *(const int *) (yp + 36);
    }

    int accA = 0, accB = 0; // 256*sum(q*y)
    // sums of y for min term from same halves; offsets cancel exactly
    int tA = -4*(0x8000 + 0x80), tB = -4*(0x8000 + 0x80);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        int a02, a13, b02, b13;
        p100_k45_y(ua[l], a02, a13);
        p100_k45_y(ub[l], b02, b13);

        int lo02 = v[l] & 0x000F000F;
        int lo13 = v[l] & 0x0F000F00;
        const int t = v[l] >> 4;
        int hi02 = t & 0x000F000F;
        int hi13 = t & 0x0F000F00;

        accA = p100_mad16x2(lo02, a02, accA);
        accA = p100_mad16x2(lo13, a13, accA);
        accB = p100_mad16x2(hi02, b02, accB);
        accB = p100_mad16x2(hi13, b13, accB);

        tA += ((a02 ^ 0x8000) >> 8) + (a13 ^ 0x8000);
        tB += ((b02 ^ 0x8000) >> 8) + (b13 ^ 0x8000);
    }

    const int loA = (tA << 16) >> 16, loB = (tB << 16) >> 16;
    const int sumA = (loA + ((tA - loA) >> 16)) << 8; // 256*S
    const int sumB = (loB + ((tB - loB) >> 16)) << 8;

    int sc[2], m[2];
    p100_k45_scales(hdr.y, hdr.z, hdr.w, j, sc, m);

    const float d8a = __half2float(__ushort_as_half((unsigned short) (dsa & 0xffff)));
    const float d8b = __half2float(__ushort_as_half((unsigned short) (dsb & 0xffff)));
    const float2 dmf = __half22float2(*(const half2 *) &hdr.x);

    const float sumf_d = d8a * (float) (accA * sc[0]) + d8b * (float) (accB * sc[1]);
    const float sumf_m = d8a * (float) (sumA * m[0])  + d8b * (float) (sumB * m[1]);

    return (1.0f/256.0f) * (dmf.x*sumf_d - dmf.y*sumf_m);
}

#define VDR_Q4_K_Q8_1_MMVQ_P100 4

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_p100(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q4_K * bq = (const block_q4_K *) vbq + kbx;
    static_assert(sizeof(block_q4_K) == 144, "q4_K layout");
    return p100_k4_dot((const uint8_t *) bq, bq8_1, iqs);
}

#endif // __CUDA_ARCH_LIST__ == 600
