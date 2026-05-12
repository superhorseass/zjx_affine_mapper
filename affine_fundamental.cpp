#include "affine_fundamental.h"

#include <cmath>
#include <vector>

#include <Eigen/Dense>

namespace colmap {

// Helper function to compute normalization transformation matrix
static void ComputeNormalization(const std::vector<Eigen::Vector2d>& points,
                                 Eigen::Matrix3d& T) {
  if (points.empty()) {
    T.setIdentity();
    return;
  }

  // Compute the centroid of the points
  Eigen::Vector2d mean(0, 0);
  for (const auto& p : points) {
    mean += p;
  }
  mean /= static_cast<double>(points.size());

  // Compute average distance from points to the centroid
  double avg_dist = 0.0;
  for (const auto& p : points) {
    avg_dist += (p - mean).norm();
  }
  avg_dist /= static_cast<double>(points.size());

  // Scale factor to make average distance equal to sqrt(2) (unit circle radius)
  double scale = (avg_dist > 1e-9) ? (sqrt(2.0) / avg_dist) : 1.0;

  T << scale, 0, -scale * mean.x(), 0, scale, -scale * mean.y(), 0, 0, 1;
}

void AffineFundamentalMatrixEstimator::Estimate(
    const std::vector<X_t>& matches,
    const std::vector<Y_t>& view_pair,
    std::vector<M_t>* models) const {
  models->clear();

  // Determine which view pair to use: view_pair[0]==1 means using view 1 & 3,
  // otherwise view 1 & 2
  bool use_view13 = (!view_pair.empty() && view_pair[0] == 1);

  // Collect coordinates from the two views
  std::vector<Eigen::Vector2d> pts1, pts2;
  pts1.reserve(matches.size());
  pts2.reserve(matches.size());
  for (const auto& match : matches) {
    pts1.push_back(match.x1);
    if (use_view13) {
      pts2.push_back(match.x3);
    } else {
      pts2.push_back(match.x2);
    }
  }

  // Compute normalization transformation matrices
  Eigen::Matrix3d T1, T2;
  ComputeNormalization(pts1, T1);
  ComputeNormalization(pts2, T2);

  // Build the normalized linear system
  Eigen::Matrix<double, Eigen::Dynamic, 5> A(matches.size(), 5);
  for (size_t i = 0; i < matches.size(); ++i) {
    const auto& match = matches[i];

    // Original homogeneous coordinates
    Eigen::Vector3d x1_orig(match.x1.x(), match.x1.y(), 1.0);
    Eigen::Vector3d x2_orig;
    if (use_view13) {
      x2_orig = Eigen::Vector3d(match.x3.x(), match.x3.y(), 1.0);
    } else {
      x2_orig = Eigen::Vector3d(match.x2.x(), match.x2.y(), 1.0);
    }

    // Normalized coordinates
    Eigen::Vector3d x1_norm = T1 * x1_orig;
    Eigen::Vector3d x2_norm = T2 * x2_orig;

    // Normalized x' = [x', y'] for building matrix A
    double xp = x2_norm.x();
    double yp = x2_norm.y();
    double x = x1_norm.x();
    double y = x1_norm.y();

    // Fill matrix A: each row corresponds to [x' y' x y 1]
    A(i, 0) = xp;
    A(i, 1) = yp;
    A(i, 2) = x;
    A(i, 3) = y;
    A(i, 4) = 1.0;
  }

  // Solve the null space via SVD decomposition
  Eigen::JacobiSVD<Eigen::Matrix<double, Eigen::Dynamic, 5>> svd(
      A, Eigen::ComputeFullV);
  const Eigen::VectorXd null_vec = svd.matrixV().col(4);

  // Construct the normalized affine fundamental matrix F_norm
  Eigen::Matrix3d F_norm = Eigen::Matrix3d::Zero();
  F_norm(0, 2) = null_vec(0);
  F_norm(1, 2) = null_vec(1);
  F_norm(2, 0) = null_vec(2);
  F_norm(2, 1) = null_vec(3);
  F_norm(2, 2) = null_vec(4);

  // Denormalize back to original coordinates: F = T2^T * F_norm * T1
  Eigen::Matrix3d F = T2.transpose() * F_norm * T1;

  // Enforce affine form for the result: top-left 2x2 should be zero, but may
  // have tiny numerical values We can zero them out if needed, but usually the
  // values are already close enough, no need to process.

  models->push_back(F);
}

void AffineFundamentalMatrixEstimator::Residuals(
    const std::vector<X_t>& matches,
    const std::vector<Y_t>& view_pair,
    const M_t& F,
    std::vector<double>* residuals) const {
  residuals->resize(matches.size());

  bool use_view13 = (!view_pair.empty() && view_pair[0] == 1);

  for (size_t i = 0; i < matches.size(); ++i) {
    const auto& match = matches[i];
    Eigen::Vector3d x1(match.x1.x(), match.x1.y(), 1.0);
    Eigen::Vector3d x2;
    if (use_view13) {
      x2 = Eigen::Vector3d(match.x3.x(), match.x3.y(), 1.0);
    } else {
      x2 = Eigen::Vector3d(match.x2.x(), match.x2.y(), 1.0);
    }
    double residual = x2.transpose() * F * x1;
    (*residuals)[i] = fabs(residual);
  }
}

bool EstimateAffineFundamentalMatrixRANSAC(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F_A,
    std::vector<char>* inlier_mask) {
  RANSAC<AffineFundamentalMatrixEstimator> ransac(options);
  std::vector<AffineFundamentalMatrixEstimator::Y_t> dummy_y(matches.size(), 0);
  const auto report = ransac.Estimate(matches, dummy_y);
  if (!report.success) {
    return false;
  }
  *F_A = report.model;
  *inlier_mask = report.inlier_mask;
  return true;
}

bool EstimateAffineFundamentalMatrixRANSAC13(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F_A,
    std::vector<char>* inlier_mask) {
  RANSAC<AffineFundamentalMatrixEstimator> ransac(options);
  std::vector<AffineFundamentalMatrixEstimator::Y_t> dummy_y(matches.size(), 1);
  const auto report = ransac.Estimate(matches, dummy_y);
  if (!report.success) {
    return false;
  }
  *F_A = report.model;
  *inlier_mask = report.inlier_mask;
  return true;
}

bool EstimateAffineFundamentalMatrixRANSACBoth(
    const RANSACOptions& options,
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F12,
    Eigen::Matrix<double, 3, 3>* F13,
    std::vector<char>* inlier_mask12,
    std::vector<char>* inlier_mask13) {
  if (!EstimateAffineFundamentalMatrixRANSAC(
          options, matches, F12, inlier_mask12)) {
    return false;
  }
  if (!EstimateAffineFundamentalMatrixRANSAC13(
          options, matches, F13, inlier_mask13)) {
    return false;
  }
  return true;
}

}  // namespace colmap