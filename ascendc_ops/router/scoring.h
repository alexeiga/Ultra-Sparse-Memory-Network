#pragma once
#include "topk.h"

// Each 32-bit QK word holds the two BF16 ranks for one key.
__simd_vf__ inline void score_simd(__ubuf__ U* qk, __ubuf__ U* buf,
                                   U n, U pitch, U width, float u, float v) {
    U all=64;
    vector_bool full=plt_b32(all,POST_UPDATE);
    vector_f32 neg;
    vdup(neg,-__builtin_inff(),full,MODE_ZEROING);
    for (U row=0;row<2;row++) {
        U active=n;
        for (U j=0;j<width;j+=64) {
            vector_bool valid=plt_b32(active,POST_UPDATE);
            vector_bf16 bf;
            vector_u32 pair,mask;
            vector_f32 x,y,sum;
            vector_s32 index;
            vlds(pair,qk+row*pitch+(j<pitch?j:0),0,NORM);
            vshls((vector_u32&)x,pair,16,full,MODE_ZEROING);
            vdup(mask,0xffff0000u,full,MODE_ZEROING);
            vand((vector_u32&)y,pair,mask,full,MODE_ZEROING);
            vmuls(x,x,u,full,MODE_ZEROING);
            vmuls(y,y,v,full,MODE_ZEROING);
            vadd(sum,x,y,full,MODE_ZEROING);
            vcvt(bf,sum,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(sum,bf,full,PART_EVEN);
            vsel(sum,sum,neg,valid);
            vci(index,int32_t(j),INC_ORDER);
            vsts(sum,(__ubuf__ float*)(buf+row*width+j),0,NORM_B32,full);
            vsts(index,(__ubuf__ int32_t*)(buf+(row+2)*width+j),0,NORM_B32,full);
        }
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
