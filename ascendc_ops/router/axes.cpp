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
template<U Threads> __simt_vf__ __launch_bounds__(64)
void export_axis(__ubuf__ U *qk, __ubuf__ U *sorted, __gm__ W *out,
                 U pitch, U width, U k, U live) {
    U row=threadIdx.x/32, lane=threadIdx.x%32;
    if (row<live && lane<k) {
        U j=sorted[2*(row*width+lane)+1];
        if (j>=pitch) j=0;
        out[row*k+lane]=(W(j)<<32) | qk[row*pitch+j];
    }
}

// Query [T,2,D]. Key rows [2,2*pitch,D] interleave the two Tucker ranks.
// Fixpipe sends eight tokens directly to each AIV. Invalid tail rows are
// duplicated from a valid query, never read from beyond the input.
extern "C" __global__ __aicore__ void router_axes(GM_ADDR query, GM_ADDR keys,
        GM_ADDR uv, GM_ADDR axes, uint32_t tokens, uint32_t n, uint32_t d, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    U pitch=(n+63)/64*64, width=(n+127)/128*128;
    U jobs=(tokens+15)/16*2;
    U first=get_block_idx();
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
            U axis=job%2, base=job/2*16;
            auto q=GM(BF,query)+(base*2+axis)*d;
            set_mte2_nz_para((W(16)<<32)|(W(1)<<16)|1);
            if (base+16<=tokens)
                copy_gm_to_cbuf_multi_nd2nz(L1(0),q,0,4*d,0,16,d,0,false);
            else {
                for (U i=0;i<16;i++)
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
                mad(c,a,b,16,d,tile,0,false,false,true);
                if (j+tile<2*pitch) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
                EVENT(PIPE_M,PIPE_FIX);
                if (!j && job>=first+56) {
                    wait_intra_block(PIPE_FIX,4+slot);
                    wait_intra_block(PIPE_FIX,20+slot);
                }
                // Dual-destination Fixpipe cannot convert FP32 to BF16.
                for (U sub=0; sub<2; sub++)
                    copy_matrix_cc_to_ub((__ubuf__ BF*)(uintptr_t)(slot*slotWords*4+2*j),c+sub*128,0,tile,8,2*pitch,16,0,sub!=0,0,0,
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
        __ubuf__ U scratch[2*slotWords+6*2*1536];
        auto buf=scratch+2*slotWords;
        for (U job=first; job<jobs; job+=28) {
            U slot=((job-first)/28)%2;
            U axis=job%2, base=job/2*16+get_subblockid()*8;
            U weight=GM(U,uv)[axis];
            Bits u,v;
            u.u=weight<<16;
            v.u=weight&0xffff0000u;
            wait_intra_block(PIPE_V,1+slot);
            for (U r=0;r<8 && base+r<tokens;r+=2) {
                auto qk=scratch+slot*slotWords+r*pitch;
                score_simd(qk,buf,n,pitch,width,u.f,v.f);
                auto sorted=select32(buf,width,2);
                Simt::VF_CALL<export_axis<64>>(Simt::Dim3(64,1,1),qk,sorted,
                    GM(W,axes)+(axis*tokens+base+r)*k,pitch,width,k,tokens-base-r);
                PipeBarrier<PIPE_V>();
            }
            if (job+56<jobs) set_intra_block(PIPE_V,4+slot);
        }
    }
    pipe_barrier(PIPE_ALL);
}
