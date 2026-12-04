#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#pragma STDC FENV_ACCESS ON
// Compile without contraction, reassociation, or fast math. Every arithmetic
// operation below uses the requested hardware rounding direction.
namespace {
void sparse(int n, const int* starts, const int* cols, const double* data,
            const double* x, double* result) {
    std::fill(result, result + std::size_t(n)*n, 0.0);
    for (int i=0;i<n;++i) {
        double* dst=result+std::size_t(i)*n;
        for (int t=starts[i];t<starts[i+1];++t) {
            const double* row=x+std::size_t(cols[t])*n;
            const double a=data[t];
            for (int j=0;j<n;++j) dst[j]+=a*row[j];
        }
    }
}
}
extern "C" int sparse_enclosure(int n,const int* starts,const int* cols,const double* data,
                                 const double* x,double* lower,double* upper) {
    int old=std::fegetround();
    if (std::fesetround(FE_DOWNWARD)) return -1;
    sparse(n,starts,cols,data,x,lower);
    if (std::fesetround(FE_UPWARD)) return -1;
    sparse(n,starts,cols,data,x,upper);
    return std::fesetround(old);
}
extern "C" int residual_enclosure(int n, const double* lambdas, const double* alo,
                                    const double* ahi,const double* blo,const double* bhi,
                                    double* rlo, double* rhi,double* berr,double* rerr) {
    int old=std::fegetround();
    if (std::fesetround(FE_DOWNWARD)) return -1;
    for(int i=0;i<n;++i) for(int j=0;j<n;++j){
        auto k=std::size_t(i)*n+j;
        const double q=-lambdas[j];
        rlo[k]=alo[k]+q*(q>=0?blo[k]:bhi[k]);
    }
    if (std::fesetround(FE_UPWARD)) return -1;
    for(int i=0;i<n;++i) {
        double eb=0,er=0;
        for(int j=0;j<n;++j) {
            auto k=std::size_t(i)*n+j;
            const double q=-lambdas[j];
            rhi[k]=ahi[k]+q*(q>=0?bhi[k]:blo[k]);
            eb+=bhi[k]-blo[k];
            er+=rhi[k]-rlo[k];
        }
        berr[i]=eb; rerr[i]=er;
    }
    return std::fesetround(old);
}
extern "C" int bound_rows(int n,const double* xt,const double* product,const double* errors,
                           int identity,double* bounds) {
    int old=std::fegetround();
    if (std::fesetround(FE_UPWARD)) return -1;
    const double inf=std::numeric_limits<double>::infinity();
    for(int i=0;i<n;++i) {
        double radius=0;
        for(int j=0;j<n;++j) {
            const auto k=std::size_t(i)*n+j;
            const double p=product[k];
            const double d=(identity && i==j)?1.0:0.0;
            // RN exact dot's immediate neighbors enclose the unrounded dot,
            // including gradual underflow. Both distances are evaluated upwards.
            radius+=std::max(std::nextafter(p,inf)-d,d-std::nextafter(p,-inf));
            radius+=std::abs(xt[k])*errors[j];
        }
        bounds[i]=radius;
    }
    return std::fesetround(old);
}
extern "C" int endpoints(int n,const double* lambda,const double* g,const double* r,
                          double* lower,double* upper,double* radii) {
    int old=std::fegetround();
    if (std::fesetround(FE_DOWNWARD)) return -1;
    volatile double denom=1.0-*std::max_element(g,g+n);
    if (!(denom>0)) {std::fesetround(old);return 1;}
    if (std::fesetround(FE_UPWARD)) return -1;
    double maxerr=*std::max_element(r,r+n)/denom;
    for(int i=0;i<n;++i) {
        radii[i]=r[i]+g[i]*maxerr;
        lower[i]=-(-lambda[i]+radii[i]);
        upper[i]=lambda[i]+radii[i];
    }
    return std::fesetround(old);
}
