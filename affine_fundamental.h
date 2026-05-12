#pragma once

#include <iostream>
#include <variant>
#include <vector>

#include "affine_mapper.h"
#include <Eigen/Core>

namespace colmap {

class AffineFundamentalMatrixEstimator {
 public:
  using X_t = AffineMatch;
  using Y_t = int;
  using M_t = Eigen::Matrix<double, 3, 3>;

  static const int kMinNumSamples = 4;

  AffineFundamentalMatrixEstimator() = default;

  void Estimate(const std::vector<X_t>& matches,
                const std::vector<Y_t>& view_pair,  // 0: view 1-2, 1: view 1-3
                std::vector<M_t>* models) const;

  void Residuals(const std::vector<X_t>& matches,
                 const std::vector<Y_t>& view_pair,  // 0: view 1-2, 1: view 1-3
                 const M_t& F_A,
                 std::vector<double>* residuals) const;
};

bool EstimateAffineFundamentalMatrixRANSAC(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F_A,
    std::vector<char>* inlier_mask);

bool EstimateAffineFundamentalMatrixRANSAC13(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F_A,
    std::vector<char>* inlier_mask);

bool EstimateAffineFundamentalMatrixRANSACBoth(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F12,
    Eigen::Matrix<double, 3, 3>* F13,
    std::vector<char>* inlier_mask12,
    std::vector<char>* inlier_mask13);

}  // namespace colmap