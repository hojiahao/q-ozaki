// CPU audit for the frozen policy. Each case stores A and transposed B row-major.
#include "residue.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
struct Group { int width{}, count{}; };
using Bins = std::map<int,Group>;

Bins read_widths(std::ifstream& file, int vectors, int k) {
    Bins bins;
    std::vector<double> row(k);
    for (int i = 0; i < vectors; ++i) {
        file.read(reinterpret_cast<char*>(row.data()),k*sizeof(double));
        int w = residue::width(row.data(),row.size());
        auto& bin = bins[(w+7)/8];
        ++bin.count;
        bin.width = std::max(bin.width,w);
    }
    return bins;
}

std::uint64_t pad(int x,int unit) { return (x+unit-1)/unit*unit; }

void audit(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    std::uint32_t shape[4];
    file.read(reinterpret_cast<char*>(shape),sizeof(shape));
    const int m=shape[0], n=shape[1], k=shape[2];
    if (m<=0 || n<=0 || k<=0) throw std::invalid_argument("invalid matrix dimensions");
    auto rows=read_widths(file,m,k), cols=read_widths(file,n,k);
    const int q0=residue::channels(rows.rbegin()->second.width,cols.rbegin()->second.width,k);
    const std::uint64_t uniform=std::uint64_t(m)*n*k*std::max(0,q0);
    const std::uint64_t padded_uniform=pad(m,16)*pad(n,16)*pad(k,32)*std::max(0,q0);
    std::uint64_t grouped=0, padded_grouped=0;
    bool fallback=q0<0 || std::int64_t(k)*125*125>std::numeric_limits<int>::max();
    for (const auto& ri:rows) for(const auto& ci:cols) {
        const auto& r=ri.second;
        const auto& c=ci.second;
        const int q=residue::channels(r.width,c.width,k);
        if(q<0) { fallback=true; continue; }
        grouped+=std::uint64_t(r.count)*c.count*k*q;
        padded_grouped+=pad(r.count,16)*pad(c.count,16)*pad(k,32)*q;
    }
    std::cout<<path.stem().string()<<','<<m<<','<<n<<','<<k<<','<<rows.size()*cols.size()
             <<','<<fallback<<','<<uniform<<','<<grouped<<','<<padded_uniform<<','<<padded_grouped<<'\n';
}
}

int main(int argc,char** argv) {
    if(argc<2) return 1;
    std::cout<<"case,m,n,k,rectangles,fallback,uniform,grouped,padded_uniform,padded_grouped\n";
    try { for(int i=1;i<argc;++i) audit(argv[i]); }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
