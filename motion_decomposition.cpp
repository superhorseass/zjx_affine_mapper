#include "motion_decomposition.h"

#include "colmap/math/math.h"
#include "colmap/util/logging.h"

#include <cmath>
#include <vector>

namespace colmap {

Eigen::Matrix2d RotationMatrix2D(double theta) {
  const double c = cos(theta);
  const double s = sin(theta);
  Eigen::Matrix2d R;
  R << c, -s, s, c;
  return R;
}

bool DecomposeAffineMotion(const Eigen::Matrix<double, 3, 3>& F_A,
                           double* theta,
                           double* delta,
                           double* s) {
  const double a = F_A(0, 2);
  const double b = F_A(1, 2);
  const double c = F_A(2, 0);
  const double d = F_A(2, 1);
  const double ab_sq = a * a + b * b;
  const double cd_sq = c * c + d * d;
  if (ab_sq < 1e-9 || cd_sq < 1e-9) {
    LOG(WARNING) << "Invalid affine fundamental matrix elements";
    return false;
  }
  *delta = atan2(b, a);
  const double delta_theta = atan2(d, c);
  *theta = *delta - delta_theta;
  *s = sqrt(cd_sq / ab_sq);
  *theta = NormalizeAngle(*theta);
  return true;
}

double NormalizeAngle(double angle) {
  angle = fmod(angle, 2 * M_PI);
  if (angle > M_PI)
    angle -= 2 * M_PI;
  else if (angle < -M_PI)
    angle += 2 * M_PI;
  return angle;
}

// MODIFIED: 直接使用传入的相机矩阵 mat，不再手动构建
double ComputeReprojectionError(const std::vector<AffineMatch>& matches,
                                const AffineCameraMatrix& cam1,
                                const AffineCameraMatrix& cam2,
                                const AffineCameraMatrix& cam3) {
  // 计算平移向量（所有内点的平均坐标）
  Eigen::Vector2d t(0, 0), t2(0, 0), t3(0, 0);
  int n = 0;
  for (const auto& match : matches) {
    if (match.is_inlier) {
      t += match.x1;
      t2 += match.x2;
      t3 += match.x3;
      n++;
    }
  }
  if (n == 0) return 1e9;
  t /= n;
  t2 /= n;
  t3 /= n;

  // 提取每个相机的 2x3 矩阵部分（即 M 矩阵）
  Eigen::Matrix<double, 2, 3> M1 = cam1.mat.block<2, 3>(0, 0);
  Eigen::Matrix<double, 2, 3> M2 = cam2.mat.block<2, 3>(0, 0);
  Eigen::Matrix<double, 2, 3> M3 = cam3.mat.block<2, 3>(0, 0);

  // 构建 L 矩阵 (6x3)
  Eigen::Matrix<double, 6, 3> L;
  L.block<2, 3>(0, 0) = M1;
  L.block<2, 3>(2, 0) = M2;
  L.block<2, 3>(4, 0) = M3;

  // 计算伪逆
  const Eigen::Matrix<double, 3, 6> L_plus =
      L.completeOrthogonalDecomposition().pseudoInverse();

  double total_error = 0.0;
  for (const auto& match : matches) {
    if (!match.is_inlier) continue;

    // 去中心化坐标
    const Eigen::Vector2d delta_x1 = match.x1 - t;
    const Eigen::Vector2d delta_x2 = match.x2 - t2;
    const Eigen::Vector2d delta_x3 = match.x3 - t3;

    Eigen::Vector6d v_i;
    v_i << delta_x1, delta_x2, delta_x3;

    const Eigen::Vector3d delta_X_i = L_plus * v_i;

    // 重投影
    const Eigen::Vector2d proj1 = M1 * delta_X_i;
    const Eigen::Vector2d proj2 = M2 * delta_X_i;
    const Eigen::Vector2d proj3 = M3 * delta_X_i;

    total_error += (proj1 - delta_x1).squaredNorm() +
                   (proj2 - delta_x2).squaredNorm() +
                   (proj3 - delta_x3).squaredNorm();
  }
  return total_error;
}

double ComputeTwoViewMeanReprojectionError(
    const std::vector<AffineMatch>& matches,
    const AffineCameraMatrix& cam1,
    const AffineCameraMatrix& cam2) {
  Eigen::Vector2d t(0, 0), t2(0, 0);
  int n = 0;
  for (const auto& match : matches) {
    if (match.is_inlier) {
      t += match.x1;
      t2 += match.x2;
      n++;
    }
  }
  if (n == 0) return 1e9;
  t /= n;
  t2 /= n;

  Eigen::Matrix<double, 2, 3> M1 = cam1.mat.block<2, 3>(0, 0);
  Eigen::Matrix<double, 2, 3> M2 = cam2.mat.block<2, 3>(0, 0);

  Eigen::Matrix<double, 4, 3> L;
  L.block<2, 3>(0, 0) = M1;
  L.block<2, 3>(2, 0) = M2;

  const Eigen::Matrix<double, 3, 4> L_plus =
      L.completeOrthogonalDecomposition().pseudoInverse();

  double total_error = 0.0;
  for (const auto& match : matches) {
    if (!match.is_inlier) continue;

    const Eigen::Vector2d delta_x1 = match.x1 - t;
    const Eigen::Vector2d delta_x2 = match.x2 - t2;
    Eigen::Vector4d v_i;
    v_i << delta_x1, delta_x2;

    const Eigen::Vector3d delta_X_i = L_plus * v_i;

    const Eigen::Vector2d proj1 = M1 * delta_X_i;
    const Eigen::Vector2d proj2 = M2 * delta_X_i;

    total_error +=
        (proj1 - delta_x1).squaredNorm() + (proj2 - delta_x2).squaredNorm();
  }
  return total_error / n;
}

bool DecomposeAffineMotionWithOptimalParams(
    const Eigen::Matrix3d& F_A,
    const std::vector<AffineMatch>& matches,
    const AffineCameraMatrix& cam_in,
    double* theta,
    double* delta,
    double* s) {
  if (!DecomposeAffineMotion(F_A, theta, delta, s)) return false;

  const double cos_neg_theta = std::cos(-(*theta));
  const double sin_neg_theta = std::sin(-(*theta));
  Eigen::Matrix2d R_neg_theta;
  R_neg_theta << cos_neg_theta, -sin_neg_theta, sin_neg_theta, cos_neg_theta;

  double r_minus = 0.0;
  double r_plus = 0.0;
  const double the_delta = *delta;
  const double s_val = *s;

  for (const auto& match : matches) {
    const Eigen::Vector2d& x_i_prime = match.x2;
    const Eigen::Vector2d& x_i = match.x1;
    Eigen::RowVector2d term1 = (x_i_prime.transpose() * the_delta);
    Eigen::RowVector2d term2 = (x_i.transpose() * R_neg_theta * the_delta);
    r_minus += (term1 - s_val * term2).squaredNorm();
    r_plus += (term1 + s_val * term2).squaredNorm();
  }

  if (r_plus < r_minus) {
    *theta = NormalizeAngle(*theta + M_PI);
    LOG(INFO) << "Theta corrected by +180 degrees: " << RadToDeg(*theta)
              << " degree";
  } else {
    LOG(INFO) << "Theta remains unchanged: " << RadToDeg(*theta) << " degree";
  }
  return true;
}

}  // namespace colmap