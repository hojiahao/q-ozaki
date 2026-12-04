#include "exact.hpp"
#include "matmul.hpp"

#include <cmath>
#include <iostream>
#include <limits>

int main() {
    using std::vector;
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double large = std::numeric_limits<double>::max();
    const vector<double> a = {1,0x1p-53,tiny, large,tiny,-large, -tiny,0,0, 0,0,0};
    const vector<double> b = {1,0.5,large, 1,0,tiny, 1,0,large};
    for (auto width : {0u, 8u, 32u, std::numeric_limits<unsigned>::max()}) {
        const auto c = ozaki::matmul(a,b,4,3,3,width);
        for (std::size_t i=0; i<4; ++i) {
            vector<double> row(a.begin()+3*i, a.begin()+3*(i+1));
            for (std::size_t j=0; j<3; ++j) {
                vector<double> col = {b[j], b[3+j], b[6+j]};
                if (exact::bits(c[3*i+j]) != exact::bits(exact::dot(row,col)))
                    throw std::runtime_error("matrix product differs from exact dot");
            }
        }
    }
    if (ozaki::matmul({}, {}, 2, 3, 0) != vector<double>(6,0.0))
        throw std::runtime_error("empty reduction");
    try {
        ozaki::matmul({}, {}, 1, 1, 1);
        throw std::runtime_error("mismatched shape accepted");
    } catch (const std::invalid_argument&) {}
    std::cout << "Compared 48 rectangular outputs with exact dots; empty and malformed shapes checked.\n";
}
