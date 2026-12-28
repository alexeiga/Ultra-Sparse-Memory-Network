#pragma once
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
using namespace AscendC;
using Word = uint64_t;
constexpr unsigned batch = 4, siblings = 2, blocks = 28;
constexpr unsigned selections = UM_K, width = UM_D;
constexpr bool gate = GATE_OP;
constexpr unsigned rows = gate ? UM_TILE : selections;
constexpr unsigned features = gate ? width : UM_TILE;
constexpr unsigned slices = gate ? selections / rows : width / features;
constexpr unsigned threads = gate ? 256 : 1024;
constexpr unsigned inner = gate ? features : rows;
constexpr unsigned outCols = gate ? rows : features, outRows = gate ? 1 : 4;
constexpr unsigned vectorRows = rows / 2, words = features / 4;
constexpr unsigned panels = features / 16, matrixBytes = 2 * rows * features;
constexpr unsigned bBytes = batch * matrixBytes, aBytes = 16 * inner * 2;
constexpr unsigned slot = bBytes + aBytes, cBytes = 16 * batch * outCols * 4;
constexpr unsigned bDepth = gate ? 2 : 1;
constexpr unsigned ubRows = gate ? vectorRows : rows;
// Each AIV supplies two tokens. P packs rows in UB, V leaves holes for MTE2.
constexpr unsigned dataWords = siblings * ubRows * words;
constexpr unsigned auxWords = aBytes / (2 * sizeof(Word));
constexpr unsigned metaWords = siblings * rows / 2;
constexpr unsigned stride = dataWords + auxWords + metaWords;
constexpr unsigned invalid = 0xffffffffu;
static_assert(selections % 16 == 0 && width % 16 == 0);
static_assert(rows % 16 == 0 && features % 16 == 0);
static_assert(selections % rows == 0 && width % features == 0);
static_assert(bDepth * bBytes <= 64*1024 && 2*aBytes <= 64*1024);
static_assert(2*cBytes <= 256*1024 && 2*slot <= 512*1024);
static_assert(2*stride*sizeof(Word) <= 256*1024);

// C-F require power-of-two layer sizes and a nonwrapping layer view.
template<unsigned Width> __simt_vf__ __launch_bounds__(threads)
void gather(__gm__ Word *table, __gm__ uint16_t *input, __ubuf__ Word *tile,
            unsigned lane, unsigned live, unsigned firstFeature) {
    auto *meta = reinterpret_cast<__ubuf__ uint32_t *>(tile + dataWords + auxWords);
    unsigned j = threadIdx.x;
    for (unsigned pos = j; pos < vectorRows*words; pos += Width) {
        unsigned k = pos / words, w = pos % words;
        unsigned offset = (w/4)*ubRows*4 + k*4 + w%4;
        unsigned r0 = meta[k], r1 = meta[rows+k];
        // Metadata stores a row index in bits 0..28 and the V group above it.
        unsigned col = firstFeature/4 + w;
        Word x = table[(r0 & 0x1fffffffu)*(width/4)+col];
        Word y = table[(r1 & 0x1fffffffu)*(width/4)+col];
        tile[offset] = x;
        tile[ubRows*words+offset] = y;
    }
    if constexpr (gate) {
        auto *query = reinterpret_cast<__gm__ Word *>(input);
        for (unsigned i=j;i<auxWords;i+=Width) {
            unsigned q = (i/words)*2+lane, w=i%words;
            tile[dataWords+(w/4)*32+(i/words)*4+w%4] =
                q<live ? query[q*words+w] : 0;
        }
    } else {
        auto *a = reinterpret_cast<__ubuf__ uint16_t *>(tile+dataWords);
        // Eight 16-element chunks per token at K=32, four per K panel.
        for (unsigned i=j;i<8*rows;i+=Width) {
            unsigned u=i/(4*rows), p=i%(4*rows);
            unsigned k=(p/64)*16+p%16, g=(p/16)%4;
            unsigned t=2*u+lane;
            a[i]=(t<live && (meta[u*rows+k]>>29)==g) ? input[t*selections+k] : 0;
        }
    }
}

#define PTR(space,type,off) reinterpret_cast<space type *>(uintptr_t(off))
// Valid IDs only. Unused padding parameters keep a common C-F ABI.
extern "C" __global__ __aicore__ void UM_ENTRY(GM_ADDR ids, GM_ADDR table,
        GM_ADDR input, GM_ADDR out, GM_ADDR zero, uint32_t tokens,
        uint32_t maskArg, uint32_t bitsArg, uint32_t pad) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const unsigned mask=maskArg, bits=bitsArg;
    const unsigned start=get_block_idx(), end=((tokens+3)/4)*slices;
    if ASCEND_IS_AIV {
        __ubuf__ Word buffer[2*stride];
        unsigned lane=get_subblockid(), turn=0;
        for (unsigned work=start;work<end;work+=blocks,++turn) {
            unsigned base=work/slices*4, slice=work%slices;
            unsigned live=tokens-base<4 ? tokens-base:4, h=turn%2;
            event_t ev=static_cast<event_t>(h);
            auto *tile=buffer+h*stride;
            if (turn>=2) {
                wait_flag(PIPE_MTE3,PIPE_V,ev);
                wait_flag(PIPE_V,PIPE_S,ev);
            }
            auto *meta=reinterpret_cast<volatile __ubuf__ uint32_t *>(tile+dataWords+auxWords);
            #pragma unroll
            for (unsigned u=0;u<2;u++) {
                unsigned t=2*u+lane;
                auto *idx=reinterpret_cast<__gm__ uint32_t *>(ids)
                    +(base+(t<live?t:0))*selections+(gate?slice*rows:0);
                #pragma unroll 8
                for(unsigned k=0;k<(gate?vectorRows:rows);k++) {
                    unsigned id=idx[k], r=id & mask;
                    unsigned group=gate?0:id>>bits;
                    meta[u*rows+k]=r|(group<<29);
                }
            }
            set_flag(PIPE_S,PIPE_V,ev);
            wait_flag(PIPE_S,PIPE_V,ev);
            Simt::VF_CALL<gather<threads>>(Simt::Dim3(threads,1,1),
                reinterpret_cast<__gm__ Word *>(table),
                reinterpret_cast<__gm__ uint16_t *>(input)+base*(gate?width:selections),
                tile,lane,live,gate?0:slice*features);
            if(work+2*blocks<end) set_flag(PIPE_V,PIPE_S,ev);
            set_flag(PIPE_V,PIPE_MTE3,ev);
            wait_flag(PIPE_V,PIPE_MTE3,ev);
            if(!h) wait_intra_block(PIPE_MTE3,1);
            else wait_intra_block(PIPE_MTE3,2);
            auto *aux=reinterpret_cast<__ubuf__ uint8_t *>(tile+dataWords);
            for(unsigned u=0;u<2;u++) {
                unsigned t=2*u+lane;
                auto *src=reinterpret_cast<__ubuf__ uint8_t *>(tile+u*ubRows*words);
                unsigned at=gate?t*rows*32:t*matrixBytes;
                copy_ubuf_to_cbuf(PTR(__cbuf__,uint8_t,h*slot+at),src,0,panels,vectorRows,
                    ubRows-vectorRows,(gate?4:1)*rows-vectorRows);
                if constexpr (!gate) {
                    copy_ubuf_to_cbuf(PTR(__cbuf__,uint8_t,h*slot+bBytes+t*128),
                        aux+u*rows*8,0,rows/16,4,0,12);
                }
            }
            if constexpr (gate) {
                copy_ubuf_to_cbuf(PTR(__cbuf__,uint8_t,h*slot+bBytes+lane*32),
                    aux,0,features/2,1,0,1);
            }
            set_intra_block(PIPE_MTE3,0);
            if(work+2*blocks<end) set_flag(PIPE_MTE3,PIPE_V,ev);
        }
        pipe_barrier(PIPE_ALL);
    }
    if ASCEND_IS_AIC {
        set_atomic_none();
        set_fpc(0);
        unsigned turn=0;
        for(unsigned work=start;work<end;work+=blocks,++turn) {
            unsigned base=work/slices*4, slice=work%slices;
            unsigned live=tokens-base<4 ? tokens-base:4, h=turn%2;
            if(!turn) {
                set_intra_block(PIPE_MTE1,1);
                set_intra_block(PIPE_MTE1,17);
                if(work+blocks<end) {
                    set_intra_block(PIPE_MTE1,2);
                    set_intra_block(PIPE_MTE1,18);
                }
            }
            event_t ev=static_cast<event_t>(h),reuse=static_cast<event_t>(2+h);
            if(turn>=2) wait_flag(PIPE_MTE1,PIPE_MTE2,reuse);
            #pragma unroll 1
            for(unsigned t=0;t<4;t++) {
                auto *idx=reinterpret_cast<__gm__ uint32_t *>(ids)
                    +(base+(t<live?t:0))*selections+(gate?slice*rows:0);
                #pragma unroll 8
                for(unsigned k=vectorRows;k<rows;k++) {
                    unsigned r=idx[k] & mask;
                    auto *src=table+(uint64_t(r)*width+(gate?0:slice*features))*2;
                    unsigned at=gate?t*rows*32:t*matrixBytes;
                    copy_gm_to_cbuf_align_v2(PTR(__cbuf__,uint8_t,h*slot+at+k*32),
                        src,0,panels,32,0,0,true,0,32,(gate?4:1)*rows*32);
                }
            }
            set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
            wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
            wait_intra_block(PIPE_MTE1,0);
            wait_intra_block(PIPE_MTE1,16);
            auto *a=PTR(__ca__,bfloat16_t,h*aBytes);
            auto *b=PTR(__cb__,bfloat16_t,(turn%bDepth)*bBytes);
            auto *c=PTR(__cc__,float,h*cBytes);
            event_t be=static_cast<event_t>(turn%bDepth);
            if(turn>=bDepth) wait_flag(PIPE_M,PIPE_MTE1,be);
            load_cbuf_to_ca(a,PTR(__cbuf__,bfloat16_t,h*slot+bBytes),0,0,1,inner/16,1,1,0);
            if constexpr (gate) {
                load_cbuf_to_cb(b,PTR(__cbuf__,bfloat16_t,h*slot),
                    0,0,4*rows/16,panels,4*rows/16,4*rows/16,0);
            } else {
                load_cbuf_to_cb(b,PTR(__cbuf__,bfloat16_t,h*slot),
                    0,0,rows/16,4*panels,rows/16,4*panels,1);
            }
            set_flag(PIPE_MTE1,PIPE_M,ev);
            if(work+2*blocks<end) {
                set_flag(PIPE_MTE1,PIPE_MTE2,reuse);
                if(!h) {
                    set_intra_block(PIPE_MTE1,1);
                    set_intra_block(PIPE_MTE1,17);
                } else {
                    set_intra_block(PIPE_MTE1,2);
                    set_intra_block(PIPE_MTE1,18);
                }
            }
            if(turn>=2) wait_flag(PIPE_FIX,PIPE_M,ev);
            wait_flag(PIPE_MTE1,PIPE_M,ev);
            mad(c,a,b,16,inner,batch*outCols,0,false,false,true);
            if(work+bDepth*blocks<end) set_flag(PIPE_M,PIPE_MTE1,be);
            set_flag(PIPE_M,PIPE_FIX,ev);
            wait_flag(PIPE_M,PIPE_FIX,ev);
            // Move one block right and outRows down for each successive token.
            constexpr unsigned pitch=gate?selections:4*width;
            set_loop3_para((uint64_t(pitch)<<32)|(uint64_t(outCols+outRows)<<16)|live);
            auto *dst=reinterpret_cast<__gm__ bfloat16_t *>(out)+base*pitch+slice*outCols;
            copy_matrix_cc_to_gm(dst,c,0,outCols,outRows,gate?selections:width,16,0,0,0,
                uint64_t(QuantMode_t::F322BF16),0,false,true,
                uint64_t(QuantMode_post::NoConv),0,false,false,0,
                false,false,false,false,false,false);
            if(work+2*blocks<end) set_flag(PIPE_FIX,PIPE_M,ev);
        }
        pipe_barrier(PIPE_ALL);
    }
}
