#include "scoring.h"

template<U Threads> __simt_vf__ __launch_bounds__(64)
void export_axis(__ubuf__ U *qk, __ubuf__ U *sorted, __ubuf__ W *out,
                 U pitch, U width, U k, U live) {
    U row=threadIdx.x/32, lane=threadIdx.x%32;
    if (row<live && lane<k) {
        U j=sorted[2*(row*width+lane)+1];
        if (j>=pitch) j=0;
        out[row*k+lane]=(W(j)<<32) | qk[row*pitch+j];
    }
}

template<U Threads> __simt_vf__ __launch_bounds__(1024)
void candidates(__ubuf__ W *axes, __ubuf__ U *buf,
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
void winners(__ubuf__ W *axes, __gm__ W *shuffle, __ubuf__ U *pairs, __ubuf__ U *sorted,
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

// One record is two U words. Gather the dot products at even offsets.
// The column list begins eight tokens after the corresponding row list.
template<U Shift> __simd_vf__ inline void gather_scores(__ubuf__ U* records, U live,__ubuf__ U* buf,U width,U count,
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
            vector_u32 lane,rows,cols,bits;
            vci((vector_s32&)lane,int32_t(j),INC_ORDER);
            vdup(bits,U((1u<<Shift)-1),mask,MODE_ZEROING);
            vand(cols,lane,bits,mask,MODE_ZEROING);
            vshrs(rows,lane,Shift,mask,MODE_ZEROING);
            vshls(rows,rows,1,mask,MODE_ZEROING);
            vshls(cols,cols,1,mask,MODE_ZEROING);
            U offset=(r<live?r:0)*(2u<<Shift);
            vgather2(x,records+offset,rows,mask);
            vgather2(y,records+offset+(16u<<Shift),cols,mask);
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
// Query [T,2,D]. Key rows [2,2*pitch,D] interleave the two Tucker ranks.
// Fixpipe sends M/2 tokens directly to each AIV. Invalid tail rows are
// duplicated from a valid query, never read from beyond the input.
extern "C" __global__ __aicore__ void router_fused(GM_ADDR query, GM_ADDR keys,
        GM_ADDR uv, GM_ADDR cores, GM_ADDR shuffle, GM_ADDR ids, GM_ADDR scores, uint32_t tokens, uint32_t n, uint32_t d, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    U pitch=(n+63)/64*64, width=(n+127)/128*128;

    U first=get_block_idx();
    constexpr U M=16;
    U tiles=(tokens+M-1)/M;
    // Two successive axis jobs on this same physical block per tile.
    U jobs=first+56*((tiles+27-first)/28);
    // Alternating UB slots allow Cube to start the next job while both
    // Vector cores finish the previous shortlist. Flags are per slot.
    constexpr U slotWords=8*1536;
    if ASCEND_IS_AIC {
        set_atomic_none(); set_fpc(0); set_loop3_para(1);
        auto a=(__ca__ BF*)0;
        auto b=(__cb__ BF*)0;

        U tile=d<=256 ? 128 : 64;
        for (U job=first; job<jobs; job+=28) {
            U slot=((job-first)/28)%2;
            U axis=slot, base=(first+28*((job-first)/56))*M;
            auto q=GM(BF,query)+(base*2+axis)*d;
            set_mte2_nz_para((W(16)<<32)|(W(1)<<16)|1);
            if (base+M<=tokens)
                copy_gm_to_cbuf_multi_nd2nz(L1(0),q,0,4*d,0,M,d,0,false);
            else {
                for (U i=0;i<M;i++)
                    copy_gm_to_cbuf_align_v2(reinterpret_cast<__cbuf__ uint8_t*>(L1(i*32)),reinterpret_cast<__gm__ uint8_t*>(q+(base+i<tokens?i:0)*2*d),
                        0,d/16,32,0,0,true,0,32,512);
            }
            EVENT(PIPE_MTE2,PIPE_MTE1);
            load_cbuf_to_ca(a,L1(0),0,0,1,d/16,1,1,0);
            set_mte2_nz_para((W(tile)<<32)|(W(1)<<16)|1);
            // Two L1 key buffers, one L0B tile and two L0C accumulators.
            // Return each buffer to its producer as soon as its consumer finishes.
            for (U j=0,h=0;j<2*pitch;j+=tile,h^=1) {
                auto ev=static_cast<event_t>(h);
                auto key=L1(16384+h*65536);
                auto c=(__cc__ float*)(uintptr_t)(h*8192);
                if (j>=2*tile) wait_flag(PIPE_MTE1,PIPE_MTE2,ev);
                copy_gm_to_cbuf_multi_nd2nz(key,GM(BF,keys)+(axis*2*pitch+j)*d,
                                             0,2*d,0,tile,d,0,false);
                EVENT(PIPE_MTE2,PIPE_MTE1);
                if (j) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
                load_cbuf_to_cb(b,key,0,0,tile/16,d/16,tile/16,tile/16,0);
                if (j+2*tile<2*pitch) set_flag(PIPE_MTE1,PIPE_MTE2,ev);
                EVENT(PIPE_MTE1,PIPE_M);
                if (j>=2*tile) wait_flag(PIPE_FIX,PIPE_M,ev);
                mad(c,a,b,M,d,tile,0,false,false,true);
                if (j+tile<2*pitch) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
                EVENT(PIPE_M,PIPE_FIX);
                if (!j && job>=first+56) {
                    wait_intra_block(PIPE_FIX,4+slot);
                    wait_intra_block(PIPE_FIX,20+slot);
                }
                // Dual-destination Fixpipe cannot convert FP32 to BF16.
                for (U sub=0; sub<2; sub++)
                    copy_matrix_cc_to_ub((__ubuf__ BF*)(uintptr_t)(slot*slotWords*4+2*j),c+sub*(M/2)*16,0,tile,M/2,2*pitch,16,0,sub!=0,0,0,
                    uint64_t(QuantMode_t::F322BF16),0,false,true,uint64_t(QuantMode_post::NoConv),
                    0,false,false,0,false,false,false,false,false,false);
                if (j+2*tile<2*pitch) set_flag(PIPE_FIX,PIPE_M,ev);
            }
            set_intra_block(PIPE_FIX,1+slot);
            set_intra_block(PIPE_FIX,17+slot);
            pipe_barrier(PIPE_ALL);
        }
    }
    if ASCEND_IS_AIV {
        // 96 KiB QK, 112 KiB shared sort workspace, 4 KiB shortlists.
        __ubuf__ U scratch[2*slotWords+28*1024+1024];
        auto buf=scratch+2*slotWords;
        auto lists=reinterpret_cast<__ubuf__ W*>(buf+28*1024);
        U pairWidth=(k*k+127)/128*128;
        Bits w[8];
        #pragma unroll
        for (U z=0;z<4;z++) {
            U pair=GM(U,cores)[z];
            w[z*2].u=pair<<16;
            w[z*2+1].u=pair&0xffff0000u;
        }

        for (U job=first; job<jobs; job+=28) {
            U slot=((job-first)/28)%2;
            U axis=slot, base=(first+28*((job-first)/56))*M+get_subblockid()*(M/2);
            U weight=GM(U,uv)[axis];
            Bits u,v;
            u.u=weight<<16;
            v.u=weight&0xffff0000u;
            wait_intra_block(PIPE_V,1+slot);
            for (U r=0;r<M/2 && base+r<tokens;r+=2) {
                auto qk=scratch+slot*slotWords+r*pitch;
                score_simd(qk,buf,n,pitch,width,u.f,v.f);
                auto sorted=select32(buf,width,2);
                Simt::VF_CALL<export_axis<64>>(Simt::Dim3(64,1,1),qk,sorted,
                    lists+(axis*8+r)*k,pitch,width,k,tokens-base-r);
                PipeBarrier<PIPE_V>();
            }
            // Release QK buffers before reranking so Cube can prepare the next tile.
            if (job+56<jobs) set_intra_block(PIPE_V,4+slot);
            if (axis==1) {
                for (U t=base;t<base+8 && t<tokens;t+=4) {
                    auto input=lists+(t-base)*k;
                    U live=tokens-t;
                    if (k==32) gather_scores<5>((__ubuf__ U*)input,live,buf,pairWidth,k*k,w[0].f,w[1].f,w[2].f,w[3].f,w[4].f,w[5].f,w[6].f,w[7].f);
                    else if (k==16) gather_scores<4>((__ubuf__ U*)input,live,buf,pairWidth,k*k,w[0].f,w[1].f,w[2].f,w[3].f,w[4].f,w[5].f,w[6].f,w[7].f);
                    else {
                        Simt::VF_CALL<candidates<1024>>(Simt::Dim3(1024,1,1),input,buf,8,live,k,pairWidth);
                        PipeBarrier<PIPE_V>();
                        rerank(buf,pairWidth,k*k,w[0].f,w[1].f,w[2].f,w[3].f,w[4].f,w[5].f,w[6].f,w[7].f);
                    }
                    auto winnersSorted=select32(buf,pairWidth,4);
                    Simt::VF_CALL<winners<128>>(Simt::Dim3(128,1,1),input,GM(W,shuffle),buf+24*pairWidth,winnersSorted,
                        GM(W,ids)+t*k,GM(U,scores)+t*k,8,live,n,k,pairWidth);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }
    pipe_barrier(PIPE_ALL);
}
