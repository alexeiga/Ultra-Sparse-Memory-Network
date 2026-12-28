#include "topk.h"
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
// SIMT supplies the two packed operands for each candidate. Reuse sort
// workspace until VBS starts. SIMD evaluates 64 bilinear forms per iteration.
__simd_callee__ inline void round_bf(vector_f32 &x,vector_bool mask) {
    vector_bf16 tmp;
    vcvt(tmp,x,mask,ROUND_R,RS_DISABLE,PART_EVEN);
    vcvt(x,tmp,mask,PART_EVEN);
}
__simd_callee__ inline void score_channel(vector_f32 &s,vector_f32 x0,vector_f32 x1,
        vector_f32 y0,vector_f32 y1,float a,float b,float c,float d,vector_bool mask) {
    vector_f32 l,r,t;
    vmuls(l,x0,a,mask,MODE_ZEROING);
    vmuls(t,x1,c,mask,MODE_ZEROING);
    vadd(l,l,t,mask,MODE_ZEROING);
    vmuls(r,x0,b,mask,MODE_ZEROING);
    vmuls(t,x1,d,mask,MODE_ZEROING);
    vadd(r,r,t,mask,MODE_ZEROING);
    round_bf(l,mask);
    round_bf(r,mask);
    vmul(l,l,y0,mask,MODE_ZEROING);
    vmul(r,r,y1,mask,MODE_ZEROING);
    vadd(s,l,r,mask,MODE_ZEROING);
    round_bf(s,mask);
}
__simd_vf__ inline void rerank(__ubuf__ U* buf,U width,U count,
        float a,float b,float c,float d,float e,float f,float g,float h) {
    U all=64;
    vector_bool mask=plt_b32(all,POST_UPDATE);
    vector_u32 high;
    vdup(high,0xffff0000u,mask,MODE_ZEROING);
    vector_f32 neg;
    vdup(neg,-__builtin_inff(),mask,MODE_ZEROING);
    for (U r=0;r<4;r++) {
        U active=count;
        for (U j=0;j<width;j+=64) {
            U i=r*width+j;
            vector_bool valid=plt_b32(active,POST_UPDATE);
            vector_f32 x0,x1,y0,y1,s,t,sum;
            vector_u32 x,y,packed;
            vector_s32 ix;
            vlds(x,buf+8*width+i,0,NORM);
            vlds(y,buf+12*width+i,0,NORM);
            vshls((vector_u32&)x0,x,16,mask,MODE_ZEROING);
            vand((vector_u32&)x1,x,high,mask,MODE_ZEROING);
            vshls((vector_u32&)y0,y,16,mask,MODE_ZEROING);
            vand((vector_u32&)y1,y,high,mask,MODE_ZEROING);
            score_channel(s,x0,x1,y0,y1,a,b,c,d,mask);
            score_channel(t,x0,x1,y0,y1,e,f,g,h,mask);
            vadd(sum,s,t,mask,MODE_ZEROING);
            round_bf(sum,mask);
            vsel(sum,sum,neg,valid);
            vshrs(packed,(vector_u32&)s,16,mask,MODE_ZEROING);
            vor(packed,packed,(vector_u32&)t,mask,MODE_ZEROING);
            vci(ix,int32_t(j),INC_ORDER);
            vsts(sum,(__ubuf__ float*)(buf+i),0,NORM_B32,mask);
            vsts(ix,(__ubuf__ int32_t*)(buf+4*width+i),0,NORM_B32,mask);
            vsts(packed,buf+24*width+i,0,NORM_B32,mask);
        }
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
