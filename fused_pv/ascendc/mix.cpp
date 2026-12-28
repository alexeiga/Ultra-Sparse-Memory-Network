#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
using namespace AscendC;
using U=uint32_t;
using W=uint64_t;
constexpr U K=PV_K, D=PV_D, N=PV_N, L=PV_L;
constexpr U lanes=512/K, words=D/4, loads=words/lanes, panels=D/16;
constexpr U tileBytes=4*K*D*2, accBytes=16*4*D*4;
// Retain the measured 192-wide L1 placement and SIMT argument layout.
constexpr U vOffset=D==192 ? 57344 : 0, sOffset=vOffset+tileBytes;
constexpr U stride=D==192 ? 114688 : tileBytes+1024;
static_assert(K*lanes==512 && words==loads*lanes);
static_assert(tileBytes<=65536 && 2*accBytes<=262144 && 2*stride<=524288);
union Bits { U u; float f; };
union Vec { W bits; U pair[2]; };
#define RNE(x) (((x)+0x7fffu+(((x)>>16)&1u))&0xffff0000u)
#define UB(type,x) reinterpret_cast<__ubuf__ type*>(uintptr_t(x))
#define L1(type,x) reinterpret_cast<__cbuf__ type*>(uintptr_t(x))
#define GM(type,x) reinterpret_cast<__gm__ type*>(x)
// One SIMT invocation generates the two score channels for two tokens. Retain BF16
// rounding at both boundaries used by the upstream CUDA forward.
template<unsigned Threads> __simt_vf__ __launch_bounds__(1024)
void scale(__gm__ W* ids, __gm__ W* p, __gm__ W* q, __gm__ U* scores,
           __ubuf__ float*, __ubuf__ uint16_t* wt, __ubuf__ W*,
           __ubuf__ float*, __gm__ uint16_t*, U live, U offset, U) {
    U tid=threadIdx.x, u=tid/512, i=tid%512;
    U k=i/lanes, lane=i%lanes, src=u<live?u:0;
    Bits gate;
    U row=U(ids[src*K+k])%L+offset;
    if(row>=N)row-=N;
    Vec a[loads],x[loads];
    #pragma unroll
    for(U j=0;j<loads;j++) {
        x[j].bits=q[src*words+j*lanes+lane];
        a[j].bits=p[row*words+j*lanes+lane];
    }
    float sum=0;
    #pragma unroll
    for(U j=0;j<2*loads;j++) {
        U qi=x[j/2].pair[j%2], pi=a[j/2].pair[j%2];
        Bits q0,q1,p0,p1;
        q0.u=qi<<16; q1.u=qi&0xffff0000u;
        p0.u=pi<<16; p1.u=pi&0xffff0000u;
        sum+=q0.f*p0.f+q1.f*p1.f;
    }
    #pragma unroll
    for(int d=lanes/2;d;d/=2) sum+=asc_shfl_down(sum,d,lanes);
    gate.f=asc_shfl(sum,0,lanes);
    U s=scores[src*K+k];
    gate.u=RNE(gate.u);
    Bits lo,hi;
    lo.u=s<<16; hi.u=s&0xffff0000u;
    lo.f*=gate.f; hi.f*=gate.f;
    lo.u=RNE(lo.u); hi.u=RNE(hi.u);
    if(!lane) {
        // NZ score tiles. Each AIV supplies four useful rows and four zero rows.
        U pos=(k/16)*128+u*32+k%16;
        wt[pos]=u<live?uint16_t(lo.u>>16):0;
        wt[pos+16]=u<live?uint16_t(hi.u>>16):0;
        wt[pos+64]=0; wt[pos+80]=0;
    }
}

#define EVENT(a,b,e) do {set_flag(a,b,e);wait_flag(a,b,e);} while(0)
#define BOTH_WAIT(pipe,id) do {wait_intra_block(pipe,id);wait_intra_block(pipe,16+id);} while(0)
#define BOTH_SET(pipe,id) do {set_intra_block(pipe,id);set_intra_block(pipe,16+id);} while(0)
#define FIX_ARGS(conv) uint64_t(QuantMode_t::conv),0,false,true,uint64_t(QuantMode_post::NoConv),0,false,false,0,false,false,false,false,false,false

extern "C" __global__ __aicore__ void ENTRY(GM_ADDR ids, GM_ADDR p, GM_ADDR v,
        GM_ADDR q, GM_ADDR scores, GM_ADDR out, uint32_t tokens,uint32_t offset) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    U start=get_block_idx()*4;
    constexpr U step=28*4;
    if ASCEND_IS_AIV {
        __ubuf__ W scratch[128];
        U sub=get_subblockid(), turn=0;
        for(U base=start;base<tokens;base+=step,turn++) {
            U h=turn%2, slot=h*stride, t=base+2*sub;
            U live=t>=tokens?0:(tokens-t>=2?2:1), src=live?t:base;
            auto ev=static_cast<event_t>(h);
            auto *buf=scratch+h*64;
            if(turn>=2) wait_flag(PIPE_MTE3,PIPE_V,ev);
            Simt::VF_CALL<scale<1024>>(Simt::Dim3(1024,1,1),GM(W,ids)+src*K,GM(W,p),GM(W,q)+src*words,
                GM(U,scores)+src*K,reinterpret_cast<__ubuf__ float*>(buf),
                reinterpret_cast<__ubuf__ uint16_t*>(buf),buf,reinterpret_cast<__ubuf__ float*>(buf),
                GM(uint16_t,out)+src*D,live,offset,sub);
            EVENT(PIPE_V,PIPE_MTE3,ev);
            if(turn>=2) wait_intra_block(PIPE_MTE3,4+h);
            for(U z=0;z<2;z++)
                copy_ubuf_to_cbuf(L1(uint8_t,slot+sOffset+sub*128+z*256),
                    reinterpret_cast<__ubuf__ uint8_t*>(buf+z*16),0,K/16,4,4,12);
            set_intra_block(PIPE_MTE3,2+h);
            if(base+2*step<tokens) set_flag(PIPE_MTE3,PIPE_V,ev);
        }
        pipe_barrier(PIPE_ALL);
    }
    if ASCEND_IS_AIC {
        set_atomic_none(); set_fpc(0);
        U turn=0;
        for(U base=start;base<tokens;base+=step,turn++) {
            U h=turn%2, slot=h*stride, live=tokens-base<4?tokens-base:4;
            auto ev=static_cast<event_t>(h);
            if(turn>=2) wait_flag(PIPE_MTE1,PIPE_MTE2,ev);
            #pragma unroll 1
            for(U t=0;t<4;t++) {
                auto *idx=GM(W,ids)+(base+(t<live?t:0))*K;
                #pragma unroll 8
                for(U k=0;k<K;k++) {
                    U row=U(idx[k])%L+offset;
                    if(row>=N) row-=N;
                    copy_gm_to_cbuf_align_v2(L1(uint8_t,slot+vOffset+t*K*D*2+k*32),
                        v+W(row)*D*2,0,panels,32,0,0,true,0,32,K*32);
                }
            }
            EVENT(PIPE_MTE2,PIPE_MTE1,ev);
            auto *a=(__ca__ bfloat16_t*)(uintptr_t)(h*1024);
            auto *b=(__cb__ bfloat16_t*)0;
            auto *c=(__cc__ float*)(uintptr_t)(h*accBytes);
            BOTH_WAIT(PIPE_MTE1,2+h);
            if(turn) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
            load_cbuf_to_ca(a,L1(bfloat16_t,slot+sOffset),0,0,1,K/16,1,1,0);
            load_cbuf_to_cb(b,L1(bfloat16_t,slot+vOffset),0,0,K/16,4*panels,K/16,4*panels,1);
            if(base+2*step<tokens) {
                BOTH_SET(PIPE_MTE1,4+h);
                set_flag(PIPE_MTE1,PIPE_MTE2,ev);
            }
            EVENT(PIPE_MTE1,PIPE_M,ev);
            if(turn>=2) wait_flag(PIPE_FIX,PIPE_M,ev);
            mad(c,a,b,16,K,4*D,0,false,false,true);
            if(base+step<tokens) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
            EVENT(PIPE_M,PIPE_FIX,ev);
            set_loop3_para((uint64_t(D/2)<<32)|(uint64_t(D/2+1)<<16)|(2*live));
            copy_matrix_cc_to_gm(GM(bfloat16_t,out)+base*D,c,0,D/2,1,D/2,16,0,0,0,FIX_ARGS(F322BF16));
            if(base+2*step<tokens) set_flag(PIPE_FIX,PIPE_M,ev);
        }
        pipe_barrier(PIPE_ALL);
    }
}
