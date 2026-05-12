#pragma once
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sfm/incremental_mapper.h"
#include "colmap/util/logging.h"

// Forward declaration of AffineCameraMatrix to avoid including affine_mapper.h
namespace colmap {
struct AffineCameraMatrix;
}

namespace colmap {
// Affine reprojection error (2D residual, 8 camera parameters, 3 point
// parameters)
struct AffineReprojectionError {
  AffineReprojectionError(double u_obs, double v_obs)
      : u_obs_(u_obs), v_obs_(v_obs) {}

  template <typename T>
  bool operator()(const T* const camera,
                  const T* const point,
                  T* residuals) const {
    // camera: [m11, m12, m13, t1, m21, m22, m23, t2]
    const T u_proj = camera[0] * point[0] + camera[1] * point[1] +
                     camera[2] * point[2] + camera[3];
    const T v_proj = camera[4] * point[0] + camera[5] * point[1] +
                     camera[6] * point[2] + camera[7];
    residuals[0] = u_proj - T(u_obs_);
    residuals[1] = v_proj - T(v_obs_);
    return true;
  }

  static ceres::CostFunction* Create(double u_obs, double v_obs) {
    return new ceres::AutoDiffCostFunction<AffineReprojectionError, 2, 8, 3>(
        new AffineReprojectionError(u_obs, v_obs));
  }

 private:
  double u_obs_;
  double v_obs_;
};
struct SparsePointCloudBuilderOptions {
  BundleAdjustmentOptions ba_options;  // For compatibility
  bool run_global_ba = true;  // Whether to run global bundle adjustment
  bool filter_points = true;  // Whether to filter low quality points
  int min_num_observations =
      2;  // Minimum number of observations for a point to be kept
  double max_reproj_error =
      2.0;  // Maximum allowed reprojection error for a point to be kept

  // Affine bundle adjustment parameters
  int ba_max_num_iterations = 500;        // Maximum number of iterations
  double ba_function_tolerance = 1e-8;    // Minimum function change tolerance
  double ba_gradient_tolerance = 1e-10;   // Minimum gradient tolerance
  double ba_parameter_tolerance = 1e-10;  // Minimum parameter change tolerance
  double ba_loss_function_scale =
      1.0;  // Loss function scale, <=0 means no loss function

  void Check() const {
    ba_options.Check();
    THROW_CHECK_GE(min_num_observations, 1);
    THROW_CHECK_GT(max_reproj_error, 0.0);
  }
};

class SparsePointCloudBuilder {
 public:
  // image_cameras is a non-const reference to allow BA updates
  
  SparsePointCloudBuilder(
      const SparsePointCloudBuilderOptions* options,
      std::shared_ptr<Reconstruction> reconstruction,
      std::unordered_map<image_t, AffineCameraMatrix>& image_cameras);

  bool Build();
  bool RunGlobalBundleAdjustment();
  bool FilterLowQualityPoints();
  bool ExportPLY(const std::string& output_path);

 private:
  const SparsePointCloudBuilderOptions* options_;
  std::shared_ptr<Reconstruction> reconstruction_;
  std::unordered_map<image_t, AffineCameraMatrix>& image_cameras_;
};

}  // namespace colmap