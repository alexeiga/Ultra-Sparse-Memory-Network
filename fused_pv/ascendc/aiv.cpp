#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
using namespace AscendC;
constexpr unsigned D=PV_D, K=PV_K, N=PV_N, L=PV_L;
union Bits { uint32_t u; float f; };
union Vec { uint64_t bits; uint32_t pair[2]; };
#define BF_RNE(x) (((x) + 0x7fffu + (((x)>>16)&1u)) & 0xffff0000u)

// Two tokens per VF. A half warp handles 192 features, a full warp handles 512.
constexpr unsigned BATCH=2, SPLIT=D==192?2:1;
constexpr unsigned lanes=512/K, words=D/4, loads=words/lanes;
static_assert(lanes*K==512 && loads*lanes==words && D*SPLIT<=512);
static_assert(BATCH*K*D*sizeof(float)<=64*1024);
template<unsigned Batch, unsigned Split>
__simt_vf__ __launch_bounds__(1024)
void wide(__gm__ uint64_t *ids, __gm__ uint64_t *p, __gm__ uint64_t *v,
          __gm__ uint64_t *q, __gm__ uint32_t *scores, __gm__ uint16_t *out,
          __ubuf__ float *tmp, unsigned offset, unsigned live) {
    unsigned tid=threadIdx.x, token=tid/512, i=tid%512;
    unsigned k=i/lanes, lane=i%lanes;
    unsigned src=token<live?token:0;
    unsigned row=uint32_t(ids[src*K+k])%L+offset;
    if(row>=N) row-=N;
    unsigned base=row*words+lane;
    uint32_t s=scores[src*K+k];
    Vec a[loads], b[loads], x[loads];
    #pragma unroll
    for(int j=0;j<loads;++j) {
        x[j].bits=q[src*words+j*lanes+lane];
        a[j].bits=p[base+j*lanes];
        b[j].bits=v[base+j*lanes];
    }
    float sum=0;
    #pragma unroll
    for(int j=0;j<2*loads;++j) {
        Bits q0,q1,p0,p1;
        uint32_t qi=x[j/2].pair[j%2],pi=a[j/2].pair[j%2];
        q0.u=qi<<16; q1.u=qi&0xffff0000u;
        p0.u=pi<<16; p1.u=pi&0xffff0000u;
        sum+=q0.f*p0.f+q1.f*p1.f;
    }
    #pragma unroll
    for(int d=lanes/2;d;d/=2) sum+=asc_shfl_down(sum,d,lanes);
    Bits gate,lo,hi;
    gate.f=asc_shfl(sum,0,lanes);
    gate.u=BF_RNE(gate.u);
    lo.u=s<<16; hi.u=s&0xffff0000u;
    lo.f*=gate.f; hi.f*=gate.f;
    lo.u=BF_RNE(lo.u); hi.u=BF_RNE(hi.u);
    #pragma unroll
    for(int j=0;j<2*loads;++j) {
        uint32_t vi=b[j/2].pair[j%2];
        Bits v0,v1;
        v0.u=vi<<16; v1.u=vi&0xffff0000u;
        unsigned word=j/2*lanes+lane;
        float scale=word<words/2?lo.f:hi.f;
        unsigned pos=(token*K+k)*D+word+(D/2)*(j%2);
        tmp[pos]=v0.f*scale;
        tmp[pos+words]=v1.f*scale;
    }
    asc_syncthreads();
    if(i<D*Split && token<live) {
        unsigned col=i/Split, part=i%Split;
        float acc=0;
        #pragma unroll
        for(unsigned j=0;j<K/Split;++j) acc+=tmp[(token*K+j*Split+part)*D+col];
        #pragma unroll
        for(int d=Split/2;d;d/=2) acc+=asc_shfl_down(acc,d,32);
        if(!part) {
            Bits result; result.f=acc;
            out[token*D+(col%words)*4+col/words]=uint16_t(BF_RNE(result.u)>>16);
        }
    }
}
extern "C" __global__ __aicore__ void ENTRY(GM_ADDR ids, GM_ADDR p, GM_ADDR v,
        GM_ADDR q, GM_ADDR scores, GM_ADDR out, uint32_t tokens, uint32_t offset) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ float partial[BATCH*K*D];
    for(unsigned t=get_block_idx()*BATCH;t<tokens;t+=56*BATCH) {
        Simt::VF_CALL<wide<BATCH,SPLIT>>(Simt::Dim3(512*BATCH,1,1),
            reinterpret_cast<__gm__ uint64_t *>(ids)+t*K,
            reinterpret_cast<__gm__ uint64_t *>(p),reinterpret_cast<__gm__ uint64_t *>(v),
            reinterpret_cast<__gm__ uint64_t *>(q)+t*words,
            reinterpret_cast<__gm__ uint32_t *>(scores)+t*K,
            reinterpret_cast<__gm__ uint16_t *>(out)+t*D,partial,offset,tokens-t);
    }
    pipe_barrier(PIPE_ALL);
}
