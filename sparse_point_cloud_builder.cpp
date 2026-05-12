#include "sparse_point_cloud_builder.h"

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/image.h"
#include "colmap/scene/point3d.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/ply.h"

#include "affine_mapper.h"  // For complete definition of AffineCameraMatrix
#include <ceres/ceres.h>

namespace colmap {


SparsePointCloudBuilder::SparsePointCloudBuilder(
    const SparsePointCloudBuilderOptions* options,
    std::shared_ptr<Reconstruction> reconstruction,
    std::unordered_map<image_t, AffineCameraMatrix>& image_cameras)
    : options_(options),
      reconstruction_(reconstruction),
      image_cameras_(image_cameras) {
  CHECK_NOTNULL(options_);
  CHECK_NOTNULL(reconstruction_.get());
  options_->Check();
}

bool SparsePointCloudBuilder::Build() {
  LOG(INFO) << "Starting sparse point cloud building";

  // First BA (with all points)
  if (options_->run_global_ba) {
    if (!RunGlobalBundleAdjustment()) {
      LOG(ERROR) << "Failed to run first global bundle adjustment";
      return false;
    }
  }

  // Filter low quality points
  if (options_->filter_points) {
    if (!FilterLowQualityPoints()) {
      LOG(ERROR) << "Failed to filter low quality points";
      return false;
    }
  }

  // Second BA (with filtered points only)
  if (options_->run_global_ba) {
    LOG(INFO)
        << "Running second global bundle adjustment on filtered points...";
    // We can optionally reduce iterations for the second run
    SparsePointCloudBuilderOptions temp_options = *options_;
    temp_options.ba_max_num_iterations =
        std::min(200, temp_options.ba_max_num_iterations);
    bool success = RunGlobalBundleAdjustment();
    if (!success) {
      LOG(ERROR) << "Failed to run second global bundle adjustment";
      return false;
    }
  }

  LOG(INFO) << "Sparse point cloud building finished successfully";
  return true;
}

bool SparsePointCloudBuilder::RunGlobalBundleAdjustment() {
  LOG(INFO) << "Running global bundle adjustment for affine camera model";

  // Collect all observations, no pre-filtering anymore
  std::vector<std::tuple<image_t, point2D_t, point3D_t>> all_observations;
  for (const auto point3D_id : reconstruction_->Point3DIds()) {
    const Point3D& point3D = reconstruction_->Point3D(point3D_id);
    for (const auto& elem : point3D.track.Elements()) {
      const image_t image_id = elem.image_id;
      const point2D_t point2D_idx = elem.point2D_idx;

      // Check if the camera exists
      if (image_cameras_.find(image_id) == image_cameras_.end()) continue;
      const Image& image = reconstruction_->Image(image_id);
      if (point2D_idx >= image.NumPoints2D()) continue;

      all_observations.emplace_back(image_id, point2D_idx, point3D_id);
    }
  }

  //LOG(INFO) << "Total observations: " << all_observations.size();

  if (all_observations.empty()) {
    LOG(ERROR) << "No observations, cannot run BA";
    return false;
  }

  ceres::Problem problem;

  std::unordered_map<image_t, std::vector<double>> camera_params;
  std::unordered_map<image_t, double*> camera_parameter_blocks;

  std::unordered_map<point3D_t, std::vector<double>> point_params;
  std::unordered_map<point3D_t, double*> point_parameter_blocks;

  // Prepare camera parameter blocks
  for (const auto& [image_id, cam] : image_cameras_) {
    std::vector<double> params(8);
    params[0] = cam.mat(0, 0);
    params[1] = cam.mat(0, 1);
    params[2] = cam.mat(0, 2);
    params[3] = cam.mat(0, 3);
    params[4] = cam.mat(1, 0);
    params[5] = cam.mat(1, 1);
    params[6] = cam.mat(1, 2);
    params[7] = cam.mat(1, 3);
    camera_params[image_id] = params;
    camera_parameter_blocks[image_id] = camera_params[image_id].data();
    problem.AddParameterBlock(camera_parameter_blocks[image_id], 8);
  }

  // Prepare point parameter blocks (only for points that appear in
  // observations)
  std::set<point3D_t> point_ids_in_observations;
  for (const auto& obs : all_observations) {
    point_ids_in_observations.insert(std::get<2>(obs));
  }
  for (const auto point3D_id : point_ids_in_observations) {
    const Point3D& point3D = reconstruction_->Point3D(point3D_id);
    std::vector<double> params(3);
    params[0] = point3D.xyz.x();
    params[1] = point3D.xyz.y();
    params[2] = point3D.xyz.z();
    point_params[point3D_id] = params;
    point_parameter_blocks[point3D_id] = point_params[point3D_id].data();
    problem.AddParameterBlock(point_parameter_blocks[point3D_id], 3);
  }
  if (!point_parameter_blocks.empty()) {
    auto it = point_parameter_blocks.begin();
    point3D_t first_point_id = it->first;
    problem.SetParameterBlockConstant(point_parameter_blocks[first_point_id]);
    //LOG(INFO) << "Fixed first 3D point " << first_point_id
    //          << " to eliminate scale gauge freedom.";
  }
  // Create loss function
  ceres::LossFunction* loss_function = nullptr;
  if (options_->ba_loss_function_scale > 0) {
    loss_function = new ceres::HuberLoss(options_->ba_loss_function_scale);
  }

  // Add residual blocks from all observations
  int num_residuals = 0;
  for (const auto& obs : all_observations) {
    const image_t image_id = std::get<0>(obs);
    const point2D_t point2D_idx = std::get<1>(obs);
    const point3D_t point3D_id = std::get<2>(obs);

    if (camera_parameter_blocks.find(image_id) ==
        camera_parameter_blocks.end()) {
      LOG(WARNING) << "Skipping residual for point " << point3D_id
                   << " because image " << image_id
                   << " has no camera parameters.";
      continue;
    }
    if (point_parameter_blocks.find(point3D_id) ==
        point_parameter_blocks.end()) {
      continue;  // Should not happen
    }

    const Image& image = reconstruction_->Image(image_id);
    if (point2D_idx >= image.NumPoints2D()) continue;
    const Eigen::Vector2d& xy_raw = image.Point2D(point2D_idx).xy;

    // 获取相机高度
    const double height = reconstruction_->Camera(image.CameraId()).height;
    Eigen::Vector2d xy(xy_raw.x(), height - xy_raw.y());

    ceres::CostFunction* cost_function =
        AffineReprojectionError::Create(xy.x(), xy.y());
    problem.AddResidualBlock(cost_function,
                             loss_function,
                             camera_parameter_blocks[image_id],
                             point_parameter_blocks[point3D_id]);
    num_residuals++;
  }

  if (num_residuals == 0) {
    LOG(ERROR) << "No residuals added, cannot run BA";
    return false;
  }

  // Fix the first camera to eliminate gauge freedom
  if (!image_cameras_.empty()) {
    image_t first_camera_id = image_cameras_.begin()->first;
    problem.SetParameterBlockConstant(camera_parameter_blocks[first_camera_id]);
    //LOG(INFO) << "Fixed camera " << first_camera_id
    //          << " to eliminate gauge freedom.";
  }

  ceres::Solver::Options solver_options;
  solver_options.max_num_iterations = 500;
  solver_options.function_tolerance = 1e-8;
  solver_options.gradient_tolerance = 1e-10;
  solver_options.parameter_tolerance = 1e-10;
  solver_options.linear_solver_type = ceres::ITERATIVE_SCHUR;
  solver_options.minimizer_progress_to_stdout = false;
  solver_options.num_threads = 4;
  solver_options.use_nonmonotonic_steps = true;     
  solver_options.initial_trust_region_radius = 1e4; 
  solver_options.max_trust_region_radius = 1e16;
  loss_function = new ceres::HuberLoss(0.5);

  // 可选：对第一个相机添加边界约束
  if (!image_cameras_.empty()) {
    image_t first_camera_id = image_cameras_.begin()->first;
    problem.SetParameterLowerBound(
        camera_parameter_blocks[first_camera_id], 0, 0.9);
    problem.SetParameterUpperBound(
        camera_parameter_blocks[first_camera_id], 0, 1.1);
  }

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);

  //LOG(INFO) << "Bundle adjustment finished:\n" << summary.FullReport();

  // Update optimized camera parameters to image_cameras_
  for (auto& [image_id, cam] : image_cameras_) {
    auto it = camera_params.find(image_id);
    if (it != camera_params.end()) {
      const auto& params = it->second;
      cam.mat(0, 0) = params[0];
      cam.mat(0, 1) = params[1];
      cam.mat(0, 2) = params[2];
      cam.mat(0, 3) = params[3];
      cam.mat(1, 0) = params[4];
      cam.mat(1, 1) = params[5];
      cam.mat(1, 2) = params[6];
      cam.mat(1, 3) = params[7];
    }
  }

  // Update optimized point parameters to reconstruction_
  for (const auto point3D_id : point_ids_in_observations) {
    auto it = point_params.find(point3D_id);
    if (it != point_params.end()) {
      const auto& params = it->second;
      reconstruction_->Point3D(point3D_id).xyz =
          Eigen::Vector3d(params[0], params[1], params[2]);
    }
  }
  double mean_reproj_error =
      ComputeMeanReprojectionError(reconstruction_, image_cameras_);
  if (mean_reproj_error >= 0) {
    LOG(INFO) << "Mean reprojection error after BA: " << mean_reproj_error
              << " pixels";
  }
  LOG(INFO) << "Affine bundle adjustment completed successfully.";
  return true;
}

bool SparsePointCloudBuilder::FilterLowQualityPoints() {
  LOG(INFO) << "Filtering low quality points using robust RANSAC cameras";

  const size_t num_before = reconstruction_->Point3DIds().size();

  // Build per-image 2D-3D lists
  std::unordered_map<image_t, std::vector<Eigen::Vector2d>> img_pts2D;
  std::unordered_map<image_t, std::vector<Eigen::Vector3d>> img_pts3D;
  for (point3D_t pid : reconstruction_->Point3DIds()) {
    const Point3D& p3d = reconstruction_->Point3D(pid);
    for (const auto& obs : p3d.track.Elements()) {
      image_t img_id = obs.image_id;
      point2D_t pt_idx = obs.point2D_idx;
      if (!reconstruction_->ExistsImage(img_id)) continue;
      const Image& img = reconstruction_->Image(img_id);
      if (pt_idx >= img.NumPoints2D()) continue;
      Eigen::Vector2d xy_raw = img.Point2D(pt_idx).xy;
      double height = reconstruction_->Camera(img.CameraId()).height;
      img_pts2D[img_id].push_back(
          Eigen::Vector2d(xy_raw.x(), height - xy_raw.y()));
      img_pts3D[img_id].push_back(p3d.xyz);
    }
  }

  // For each image, estimate a robust RANSAC camera
  std::unordered_map<image_t, Eigen::Matrix<double, 3, 4>> robust_cams;
  for (const auto& kv : img_pts2D) {
    image_t img_id = kv.first;
    const auto& pts2D = kv.second;
    const auto& pts3D = img_pts3D[img_id];
    if (pts2D.size() < 12) continue;

    // 多次 RANSAC 取最优
    double thresh = options_->max_reproj_error * 1.5;
    Eigen::Matrix<double, 3, 4> best_cam;
    std::vector<char> best_inliers;
    int best_cnt = 0;
    double best_ratio = 0.0;

    std::mt19937 rng(
        std::chrono::steady_clock::now().time_since_epoch().count());
    for (int attempt = 0; attempt < 3; ++attempt) {
      Eigen::Matrix<double, 3, 4> cam_mat;
      std::vector<char> inliers;
      if (!SolveAffineCameraMatrixRANSAC(
              pts2D, pts3D, &cam_mat, &inliers, thresh, 1000))
        continue;
      int cnt = std::count(inliers.begin(), inliers.end(), 1);
      double ratio = static_cast<double>(cnt) / pts2D.size();
      if (cnt > best_cnt && ratio > 0.4) {
        best_cnt = cnt;
        best_ratio = ratio;
        best_cam = cam_mat;
        best_inliers = inliers;
      }
    }

    if (best_cnt >= 15 && best_ratio >= 0.4) {
      robust_cams[img_id] = best_cam;
    }
  }

  // Evaluate each point
  std::vector<point3D_t> to_remove;
  for (point3D_t pid : reconstruction_->Point3DIds()) {
    const Point3D& p3d = reconstruction_->Point3D(pid);
    if (p3d.track.Length() < options_->min_num_observations) {
      to_remove.push_back(pid);
      continue;
    }

    int inlier_obs = 0;
    bool has_bad = false;
    for (const auto& obs : p3d.track.Elements()) {
      image_t img_id = obs.image_id;
      point2D_t pt_idx = obs.point2D_idx;
      if (!reconstruction_->ExistsImage(img_id)) {
        has_bad = true;
        break;
      }
      const Image& img = reconstruction_->Image(img_id);
      if (pt_idx >= img.NumPoints2D()) {
        has_bad = true;
        break;
      }

      Eigen::Vector2d xy_raw = img.Point2D(pt_idx).xy;
      double height = reconstruction_->Camera(img.CameraId()).height;
      Eigen::Vector2d obs_pt(xy_raw.x(), height - xy_raw.y());

      bool is_inlier = false;
      // Check against original camera
      if (image_cameras_.find(img_id) != image_cameras_.end()) {
        const auto& cam = image_cameras_[img_id];
        Eigen::Matrix<double, 2, 3> M = cam.mat.block<2, 3>(0, 0);
        Eigen::Vector2d t = cam.mat.block<2, 1>(0, 3);
        Eigen::Vector2d proj = M * p3d.xyz + t;
        if ((proj - obs_pt).norm() <= options_->max_reproj_error)
          is_inlier = true;
      }
      // Check against robust RANSAC camera
      if (robust_cams.find(img_id) != robust_cams.end()) {
        const auto& P = robust_cams[img_id];
        Eigen::Matrix<double, 2, 3> M = P.block<2, 3>(0, 0);
        Eigen::Vector2d t = P.block<2, 1>(0, 3);
        Eigen::Vector2d proj = M * p3d.xyz + t;
        if ((proj - obs_pt).norm() <= options_->max_reproj_error)
          is_inlier = true;
      }

      if (is_inlier) inlier_obs++;
    }
    if (has_bad ||
        inlier_obs < static_cast<int>(options_->min_num_observations)) {
      to_remove.push_back(pid);
    }
  }

  for (point3D_t pid : to_remove) reconstruction_->DeletePoint3D(pid);

  LOG(INFO) << "Filtered "
            << (num_before - reconstruction_->Point3DIds().size())
            << " low quality points, remaining "
            << reconstruction_->Point3DIds().size();
  return true;
}

bool SparsePointCloudBuilder::ExportPLY(const std::string& output_path) {
  LOG(INFO) << "Exporting PLY point cloud to: " << output_path;

  std::vector<PlyPoint> ply_points = reconstruction_->ConvertToPLY();
  if (ply_points.empty()) {
    LOG(ERROR) << "No points to export";
    return false;
  }

  WriteBinaryPlyPoints(output_path, ply_points);

  if (!ExistsFile(output_path)) {
    LOG(ERROR) << "Failed to write PLY file";
    return false;
  }

  LOG(INFO) << "Successfully exported " << ply_points.size()
            << " points to PLY file";
  return true;
}

}  // namespace colmap