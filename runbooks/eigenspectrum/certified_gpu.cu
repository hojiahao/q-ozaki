// GPU entry point used by the end-to-end eigenspectrum benchmark.
#include "gpu_methods.cuh"
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
namespace {
using ozbench::detail::cuda_check;
using ozbench::Method;
struct WorkingSet {
    int m, n, k;
    ozbench::GpuMethods engine;
    ozbench::detail::Buffer<double> left, transposed_right, result;
    WorkingSet(int m_,int n_,int k_) : m(m_), n(n_), k(k_), engine(m,n,k) {
        left.reserve(std::size_t(m)*k); transposed_right.reserve(std::size_t(n)*k);
        result.reserve(std::size_t(m)*n);
    }
};
Method policy(int method) {
    switch(method) {
        case 0: return Method::global;
        case 8: return Method::group8;
        case 32: return Method::group32;
        case -1: return Method::automatic;
        default: throw std::invalid_argument("invalid policy");
    }
}
}
extern "C" const char* run_certified(const double* a,const double* bt,int m,int n,int k,
                                      int method,double* output,std::uint64_t* stats) {
    static thread_local std::unique_ptr<WorkingSet> current;
    static thread_local std::string error;
    try {
        if(m<=0 || n<=0 || k<=0) throw std::invalid_argument("invalid product dimensions");
        if(!current || current->m!=m || current->n!=n || current->k!=k)
            current=std::make_unique<WorkingSet>(m,n,k);
        auto& w=*current;
        cuda_check(cudaMemcpy(w.left.value,a,std::size_t(m)*k*sizeof(double),cudaMemcpyHostToDevice),"upload A");
        cuda_check(cudaMemcpy(w.transposed_right.value,bt,std::size_t(n)*k*sizeof(double),cudaMemcpyHostToDevice),"upload B transpose");
        w.engine.run(policy(method),w.left.value,w.transposed_right.value,w.result.value);
        cuda_check(cudaMemcpy(output,w.result.value,std::size_t(m)*n*sizeof(double),cudaMemcpyDeviceToHost),"download C");
        auto selected=w.engine.selected();
        stats[0]= selected==Method::global ? 0 : (selected==Method::group8 ? 8 : 32);
        return nullptr;
    } catch(const std::exception& e) { error=e.what(); return error.c_str(); }
}
