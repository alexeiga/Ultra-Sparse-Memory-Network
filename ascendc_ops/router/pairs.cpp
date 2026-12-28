#include "scoring.h"

template<U Threads> __simt_vf__ __launch_bounds__(1024)
void candidates(__gm__ W *axes, __ubuf__ U *buf,
                U tokens, U live, U k, U width) {
    for (U i=threadIdx.x; i<4*width; i+=Threads) {
        U r=i/width, j=i%width;
        bool valid=r<live && j<k*k;
        U x=U(axes[valid ? r*k+j/k : 0]);
        U y=U(axes[tokens*k+(valid ? r*k+j%k : 0)]);
        buf[8*width+i]=x;
        buf[12*width+i]=y;
    }
}
template<U Threads> __simt_vf__ __launch_bounds__(128)
void winners(__gm__ W *axes, __gm__ W *shuffle, __ubuf__ U *pairs, __ubuf__ U *sorted,
             __gm__ W *ids, __gm__ U *scores, U tokens, U live, U n, U k, U width) {
    U r=threadIdx.x/32, lane=threadIdx.x%32;
    if (r<live && lane<k) {
        U j=sorted[2*(r*width+lane)+1];
        if (j>=k*k) j=0;
        U row=U(axes[r*k+j/k]>>32), col=U(axes[(tokens+r)*k+j%k]>>32);
        ids[r*k+lane]=shuffle[row<n && col<n ? row*n+col : 0];
        scores[r*k+lane]=pairs[r*width+j];
    }
}

extern "C" __global__ __aicore__ void router_pairs(GM_ADDR axes, GM_ADDR cores,
        GM_ADDR shuffle, GM_ADDR ids, GM_ADDR scores, uint32_t tokens, uint32_t n, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ U buf[28*1024];
    U width=(k*k+127)/128*128;
    Bits w[8];
    #pragma unroll
    for (U z=0;z<4;z++) {
        U pair=GM(U,cores)[z];
        w[z*2].u=pair<<16;
        w[z*2+1].u=pair&0xffff0000u;
    }
    for (U base=get_block_idx()*4;base<tokens;base+=56*4) {
        auto input=GM(W,axes)+base*k;
        Simt::VF_CALL<candidates<1024>>(Simt::Dim3(1024,1,1),input,buf,
                                       tokens,tokens-base,k,width);
        PipeBarrier<PIPE_V>();
        rerank(buf,width,k*k,w[0].f,w[1].f,w[2].f,w[3].f,w[4].f,w[5].f,w[6].f,w[7].f);
        auto sorted=select32(buf,width,4);
        Simt::VF_CALL<winners<128>>(Simt::Dim3(128,1,1),input,GM(W,shuffle),buf+24*width,sorted,
                                    GM(W,ids)+base*k,GM(U,scores)+base*k,tokens,tokens-base,n,k,width);
        PipeBarrier<PIPE_V>();
    }
    pipe_barrier(PIPE_ALL);
}
