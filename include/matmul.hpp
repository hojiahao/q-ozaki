#pragma once

#include <cstddef>
#include <vector>

namespace ozaki {

// A and B are row-major with shapes (m,k) and (k,n). A bin width of zero
// selects one uniform rectangle; positive widths partition row and column
// profiles in increments of that many bits. Every output is rounded once.
std::vector<double> matmul(const std::vector<double>& a,
                           const std::vector<double>& b,
                           std::size_t m, std::size_t n, std::size_t k,
                           unsigned bin_width = 0);

}  // namespace ozaki
