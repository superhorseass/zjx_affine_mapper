// Copyright (c), ETH Zurich and UNC Chapel Hill.
// All rights reserved.
#pragma once
#include "affine_mapper.h"
#include <Eigen/Dense>
#define _USE_MATH_DEFINES
#include <cmath>
namespace colmap {
// Decompose affine motion into theta/delta/s/rho from affine fundamental matrix
bool DecomposeAffineMotion(const Eigen::Matrix<double, 3, 3>& F_A,
                           double* theta,
                           double* delta,
                           double* s);
// Decompose affine motion into theta/delta/s with optimal selection using
// reprojection error
bool DecomposeAffineMotionWithOptimalParams(
    const Eigen::Matrix<double, 3, 3>& F_A,
    const std::vector<AffineMatch>& matches,
    const AffineCameraMatrix& cam_in,
    double* theta,
    double* delta,
    double* s);
// 2D rotation matrix R(theta) (counter-clockwise)
Eigen::Matrix2d RotationMatrix2D(double theta);
// Compute mean reprojection error for inlier affine matches (three-view)
double ComputeReprojectionError(const std::vector<AffineMatch>& matches,
                                const AffineCameraMatrix& cam1,
                                const AffineCameraMatrix& cam2_params,
                                const AffineCameraMatrix& cam3_params);
// Compute mean reprojection error for inlier affine matches (two-view)
double ComputeTwoViewMeanReprojectionError(
    const std::vector<AffineMatch>& matches,
    const AffineCameraMatrix& cam1,
    const AffineCameraMatrix& cam2_params);
// Normalize angle to [-pi, pi]
double NormalizeAngle(double angle);
}  // namespace colmap