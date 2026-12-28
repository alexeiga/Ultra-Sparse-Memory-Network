#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// One block per token. Each warp handles one or two selections.
using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
constexpr int D = PV_D, K = PV_K, N = PV_N, L = PV_L;
constexpr int Groups = 16, W = 32, M = D / (2*W);
static_assert(D % (2*W) == 0 && K % Groups == 0);
static_assert(Groups * D * sizeof(float) <= 32768);

struct Row {
    B2 x[M];
    __device__ __forceinline__ int index(int j, int lane) const {
        return W*j + lane;
    }
    __device__ __forceinline__ void read(const B2 *base, int lane) {
        #pragma unroll
        for (int j=0; j<M; ++j) x[j] = base[index(j,lane)];
    }
};

__global__ void fused_pv(const int64_t *__restrict__ ids,
                         const B2 *__restrict__ p, const B2 *__restrict__ v,
                         const B2 *__restrict__ query, const B2 *__restrict__ scores,
                         B *__restrict__ out, unsigned offset) {
    constexpr int count = K / Groups;
    static_assert(K % Groups == 0 && W*Groups <= 1024);
    int t = blockIdx.x, tid = threadIdx.x, group = tid/W, lane = tid%W;
    __shared__ float part[Groups][D];
    Row q;
    q.read(query + t*(D/2), lane);
    float2 acc[M] = {};
    // Unroll a few independent row pairs to overlap their memory requests.
    #pragma unroll 4
    for (int j=0; j<count; ++j) {
        int entry = t*K + j*Groups + group;
        unsigned row = unsigned(ids[entry]) % L + offset;
        if (row >= N) row -= N;
        B2 route = scores[entry];
        Row a, b;
        a.read(p + row*(D/2), lane);
        b.read(v + row*(D/2), lane);
        float dot = 0.0f;
        #pragma unroll
        for (int i=0; i<M; ++i) {
            float2 x = __bfloat1622float2(q.x[i]), y = __bfloat1622float2(a.x[i]);
            dot = fmaf(x.x,y.x,dot);
            dot = fmaf(x.y,y.y,dot);
        }
        #pragma unroll
        for (int d=W/2; d; d/=2) dot += __shfl_down_sync(0xffffffff,dot,d,W);
        float gate = __bfloat162float(__float2bfloat16_rn(__shfl_sync(0xffffffff,dot,0,W)));
        float2 s = __bfloat1622float2(route);
        s = __bfloat1622float2(__floats2bfloat162_rn(gate*s.x,gate*s.y));
        #pragma unroll
        for (int i=0; i<M; ++i) {
            float factor = b.index(i,lane) < D/4 ? s.x : s.y;
            float2 y = __bfloat1622float2(b.x[i]);
            acc[i].x = fmaf(y.x,factor,acc[i].x);
            acc[i].y = fmaf(y.y,factor,acc[i].y);
        }
    }
    // Planar partials avoid stride-two shared stores for the 32-lane layout.
    #pragma unroll
    for (int i=0; i<M; ++i) {
        int col = q.index(i,lane);
        if (col < D/2) {
            part[group][col] = acc[i].x;
            part[group][col+D/2] = acc[i].y;
        }
    }
    __syncthreads();
    for (int col=tid; col<D; col+=W*Groups) {
        float sum=0;
        #pragma unroll
        for (int g=0; g<Groups; ++g) sum+=part[g][col];
        out[t*D + (col%(D/2))*2 + col/(D/2)]=__float2bfloat16_rn(sum);
    }
}

extern "C" int launch_pv(cudaStream_t stream,
        const int64_t *ids, const B2 *p, const B2 *v, const B2 *q,
        const B2 *s, B *out, int tokens, int offset) {
    if (tokens==0) return 0;
    if (offset<0 || offset>=N || tokens<0) return cudaErrorInvalidValue;
    fused_pv<<<tokens,W*Groups,0,stream>>>(ids,p,v,q,s,out,offset);
    return cudaGetLastError();
}
