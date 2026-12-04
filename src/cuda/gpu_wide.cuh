#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace ozwide {
// Products are integer multiples of 2^-2148. Even INT_MAX products of
// maximum finite doubles fit in 4196+31=4227 magnitude bits.
constexpr int limbs = 133;
__device__ inline void addword(unsigned* acc,int word,unsigned value) {
    while (value && word < limbs) {
        unsigned old=acc[word]; acc[word] += value;
        value=acc[word++] < old;
    }
}
__device__ inline void decode(unsigned long long u,unsigned long long& mant,int& exponent) {
    unsigned e=(u>>52)&2047;
    mant=u&0xfffffffffffffULL;
    if(e) mant|=1ULL<<52;
    exponent=e?int(e)-1075:-1074;
}
__device__ inline bool bit(const unsigned* x,int i) { return (x[i/32]>>(i%32))&1; }
__device__ inline double round_sum(unsigned* pos,const unsigned* neg) {
    int cmp=0;
    for(int i=limbs-1;i>=0;--i) if(pos[i]!=neg[i]) { cmp=pos[i]>neg[i]?1:-1; break; }
    if(!cmp) return 0.;
    unsigned long long sign=cmp<0?1ULL<<63:0;
    unsigned borrow=0;
    for(int i=0;i<limbs;++i) {
        unsigned a=cmp>0?pos[i]:neg[i], b=cmp>0?neg[i]:pos[i];
        unsigned next=(a<b) || (borrow && a==b);
        pos[i]=a-b-borrow; borrow=next;
    }
    int word=limbs-1;
    while(!pos[word]) --word;
    int top=32*word+31-__clz(pos[word]);
    int high=top-2148;
    if(high>1023) return __longlong_as_double(sign | 0x7ff0000000000000ULL);
    int dropped=high < -1022 ? 1074 : top-52;
    unsigned long long v=0;
    for(int i=top;i>=dropped;--i) v=(v<<1)|bit(pos,i);
    if(bit(pos,dropped-1)) {
        bool sticky=false;
        for(int i=0;i<(dropped-1)/32 && !sticky;++i) sticky=pos[i]!=0;
        unsigned mask=(1u<<((dropped-1)%32))-1;
        sticky |= (pos[(dropped-1)/32]&mask)!=0;
        if(sticky || (v&1)) ++v;
    }
    if(high < -1022) return __longlong_as_double(sign|v);
    if(v==(1ULL<<53)) { ++high; v>>=1; }
    return __longlong_as_double(sign | (static_cast<unsigned long long>(high+1023)<<52) | (v&0xfffffffffffffULL));
}
__global__ void fallback_kernel(const double* a,const double* bt,double* c,int n,int k,
                                const int* ri,const int* ci,int rows,int cols) {
    const std::size_t t = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<std::size_t>(rows) * cols) return;
    const int local_i = static_cast<int>(t / cols);
    const int local_j = static_cast<int>(t % cols);
    const int i = ri ? ri[local_i] : local_i;
    const int j = ci ? ci[local_j] : local_j;
    unsigned pos[limbs]={}, neg[limbs]={};
    for(int h=0;h<k;++h) {
        unsigned long long x=__double_as_longlong(a[(size_t)i*k+h]), y=__double_as_longlong(bt[(size_t)j*k+h]);
        unsigned long long mx,my; int ex,ey;
        decode(x,mx,ex); decode(y,my,ey);
        if(!mx || !my) continue;
        unsigned* acc=((x^y)>>63)?neg:pos;
        unsigned long long lo=mx*my, hi=__umul64hi(mx,my);
        const unsigned terms[4]={(unsigned)lo,(unsigned)(lo>>32),(unsigned)hi,(unsigned)(hi>>32)};
        int offset=ex+ey+2148, shift=offset%32, base=offset/32;
        for(int u=0;u<4;++u) {
            addword(acc,base+u,terms[u]<<shift);
            if(shift) addword(acc,base+u+1,terms[u]>>(32-shift));
        }
    }
    c[(size_t)i*n+j]=round_sum(pos,neg);
}
inline void rectangle(const double* a,const double* bt,double* c,int /*m*/,int n,int k,
                      const int* ri,const int* ci,int rows,int cols,cudaStream_t s=0) {
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("wide accumulator requires positive rectangle dimensions");
    const std::size_t outputs = static_cast<std::size_t>(rows) * cols;
    const std::size_t blocks = (outputs + 63) / 64;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("wide accumulator rectangle exceeds CUDA grid capacity");
    fallback_kernel<<<static_cast<unsigned>(blocks),64,0,s>>>(a,bt,c,n,k,ri,ci,rows,cols);
    cudaError_t e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}
