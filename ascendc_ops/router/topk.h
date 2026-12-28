#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;
using U = uint32_t;
using W = uint64_t;
using BF = bfloat16_t;
union Bits { U u; float f; };
#define GM(T,x) reinterpret_cast<__gm__ T*>(x)
#define L1(x) reinterpret_cast<__cbuf__ BF*>(uintptr_t(x))
#define EVENT(a,b) do { set_flag(a,b,EVENT_ID0); wait_flag(a,b,EVENT_ID0); } while(0)

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float hi(U x) {
    Bits b;
    b.u = x & 0xffff0000u;
    return b.f;
}
__SIMT_DEVICE_FUNCTIONS_DECL__ inline float lo(U x) { return hi(x << 16); }
__SIMT_DEVICE_FUNCTIONS_DECL__ inline U rounded(float x) {
    Bits b;
    b.f = x;
    return (b.u + 0x7fffu + ((b.u >> 16) & 1u)) & 0xffff0000u;
}

// Each VBS record contains a float and an index. Merge contiguous sorted
// runs to 128, then retain only 32 candidates from each sorted run.
__aicore__ inline void merge(__ubuf__ float *out, __ubuf__ float *in,
                             U stride, U len, U lists, U repeats) {
    __ubuf__ float *src[4] = {in, in+2*stride, in+4*stride,
                              lists == 4 ? in+6*stride : in};
    vmrgsort4(out, src, W(len)*0x0001000100010001ull, (((1u<<lists)-1)<<8)|repeats);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __ubuf__ U *select32(__ubuf__ U *buf, U width, U rows) {
    if ASCEND_IS_AIC { return buf; }
    U size = width*rows;
    auto scores = reinterpret_cast<__ubuf__ float*>(buf);
    auto a = scores + 2*size;
    auto b = a + 2*size;
    PipeBarrier<PIPE_V>();
    vbs(a, scores, buf+size, W(size/32)<<56);
    PipeBarrier<PIPE_V>();
    merge(b,a,32,32,4,size/128);
    // VBS and the first merge still process all rows in bulk. Finish the
    // last 1..3 runs separately, preserving the existing 512-element hierarchy.
    U groups=width/512, tail=(width%512)/128;
    if (!tail) {
        for (U i=0;i<size;i+=512) merge(a+2*i,b+2*i,128,32,4,1);
        if (width==512) return reinterpret_cast<__ubuf__ U*>(a);
        for (U r=0;r<rows;r++)
            merge(b+2*r*width,a+2*r*width,512,32,groups,1);
        return reinterpret_cast<__ubuf__ U*>(b);
    }
    if (width==128) return reinterpret_cast<__ubuf__ U*>(b);
    for (U r=0;r<rows;r++) {
        auto dst=a+2*r*width;
        auto src=b+2*r*width;
        for (U g=0;g<groups;g++) merge(dst+1024*g,src+1024*g,128,32,4,1);
        if (tail>1) merge(dst+1024*groups,src+1024*groups,128,32,tail,1);
        if (groups) {
            auto last=(tail==1 ? src : dst)+1024*groups;
            __ubuf__ float *parts[4]={dst,groups==1 ? last : dst+1024,last,dst};
            vmrgsort4(scores+2*r*width,parts,0x0020002000200020ull,groups==1?0x301:0x701);
            PipeBarrier<PIPE_V>();
        }
    }
    return reinterpret_cast<__ubuf__ U*>(groups ? scores : a);
}
