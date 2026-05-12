#pragma once
#include <functional>
#include <iostream>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
namespace colmap {
struct AffineMatch;
struct AffineCameraMatrix;
std::ostream& operator<<(std::ostream& os, const AffineMatch& match);
std::ostream& operator<<(std::ostream& os, const AffineCameraMatrix& cam);
}  // namespace colmap

#include "colmap/controllers/option_manager.h"
#include "colmap/exe/database.h"
#include "colmap/math/math.h"
#include "colmap/optim/ransac.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/image.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/scene/reconstruction_manager.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/sfm/incremental_mapper.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"
#include <fstream>
#include "colmap/util/file.h"

#include <ctime>
#include <random>

#include "mvs_cuda_kernels.cuh"
#include "sparse_point_cloud_builder.h"

namespace colmap {

// Forward declaration of RotationMatrix2D, implemented in
// motion_decomposition.h
Eigen::Matrix2d RotationMatrix2D(double theta);

// Mapper configuration parameters: ref_image_ids must contain exactly 3
// reference image IDs
struct AffineMapperOptions {
  RANSACOptions ransac_options;
  double min_tri_angle = 1.0;
  double grad_step = 1e-3;
  double grad_eps = 1e-6;
  int grad_max_iter = 20000;
  bool ignore_two_view_tracks = true;
  std::vector<image_t> ref_image_ids;
  SparsePointCloudBuilderOptions sparse_point_cloud_options;

  struct MVSOptions {
    bool run_mvs = false;
    int num_depth_samples = 10000;
    double depth_min_ratio = 0.2;
    double depth_max_ratio = 10.0;
    double cost_threshold = 0.2;
    bool use_stat_filter = false;        // Disabled by default
    double stat_filter_radius = 20;      // Filter radius, default 0.5
    int stat_filter_min_neighbors = 20;  // Minimum neighbor count, default 50
    int num_depth_planes = 256;          // 平面扫描深度采样数
    std::string output_ply_path = "mvs.ply";
    double geo_consistency_max_depth_diff = 0.02;
    int geo_consistency_min_views = 0;
    void Check() const {
      THROW_CHECK_GT(num_depth_samples, 0);
      THROW_CHECK_GE(depth_min_ratio, 0.0);
      THROW_CHECK_GT(depth_max_ratio, depth_min_ratio);
      THROW_CHECK_GE(cost_threshold, 0.0);
      THROW_CHECK(!output_ply_path.empty());
      THROW_CHECK_GT(geo_consistency_max_depth_diff, 0.0);
      THROW_CHECK_GE(geo_consistency_min_views, 0);
    }
  };
  MVSOptions mvs_options;

  void Check() const {
    THROW_CHECK_GE(min_tri_angle, 0.0);
    THROW_CHECK_GT(grad_step, 0.0);
    THROW_CHECK_GT(grad_eps, 0.0);
    THROW_CHECK_GT(grad_max_iter, 0);
    THROW_CHECK_EQ(ref_image_ids.size(), 3)
        << "Must specify exactly 3 reference images";
    ransac_options.Check();
    sparse_point_cloud_options.Check();
    mvs_options.Check();
  }
};

struct AffineMatch {
  Eigen::Vector2d x1;
  Eigen::Vector2d x2;
  Eigen::Vector2d x3;
  point2D_t p1_id = kInvalidPoint2DIdx;
  point2D_t p2_id = kInvalidPoint2DIdx;
  point2D_t p3_id = kInvalidPoint2DIdx;
  bool is_inlier = true;
};

struct AffineCameraMatrix {
  Eigen::Matrix<double, 3, 4> mat;
  double theta = 0.0;
  double rho = 0.0;
  double delta = 0.0;
  double s = 0.0;
  void InitIdentity();

  // Update projection matrix 'mat' based on current theta, delta, s, rho
  void UpdateMatrix() {
    const double phi = delta;
    const double cos_phi = cos(phi);
    const double sin_phi = sin(phi);
    const double cos_phi_minus_theta = cos(phi - theta);
    const double sin_phi_minus_theta = sin(phi - theta);

    Eigen::Matrix2d D;
    D(0, 0) = cos_phi * cos_phi_minus_theta;
    D(0, 1) = cos_phi * sin_phi_minus_theta;
    D(1, 0) = sin_phi * cos_phi_minus_theta;
    D(1, 1) = sin_phi * sin_phi_minus_theta;

    const Eigen::Matrix2d R_theta = RotationMatrix2D(theta);
    Eigen::Matrix2d E = R_theta - D;

    // Update the top-left 2x2 block
    mat.block<2, 2>(0, 0) = s * (D + cos(rho) * E);
    // Update the third column (rotation component)
    mat(0, 2) = s * sin(rho) * sin_phi;
    mat(1, 2) = s * sin(rho) * (-cos_phi);
    // Note: Translation part (4th column) is set externally, we don't overwrite
    // it here
  }
};

class AffineIncrementalPipeline {
 public:
  using Callback = std::function<void()>;
  AffineIncrementalPipeline(
      const AffineMapperOptions* options,
      const std::string& image_path,
      const std::string& database_path,
      std::shared_ptr<ReconstructionManager> reconstruction_manager,
      const std::string& output_path = "");
  void AddCallback(const std::string& name, const Callback& callback);
  void Run();
  void RunMVS();
  void RunFullMVS();

 private:
  void LocalBundleAdjustment(AffineCameraMatrix& cam,
                             const std::vector<Eigen::Vector2d>& points2D,
                             const std::vector<Eigen::Vector3d>& points3D,
                             const std::vector<point3D_t>& point3D_ids,
                             bool optimize_points = true);
  bool LoadThreeViewMatches(std::vector<AffineMatch>* matches);
  bool EstimateAffineFundamentalMatrix(const std::vector<AffineMatch>& matches,
                                       Eigen::Matrix<double, 3, 3>* F_A,
                                       std::vector<char>* inlier_mask,
                                       bool is_13 = false);
  bool DecomposeMotion(const Eigen::Matrix<double, 3, 3>& F_A,
                       AffineCameraMatrix* cam_out,
                       const AffineCameraMatrix& cam_in,
                       const std::vector<AffineMatch>& matches);
  bool OptimizeRho(const std::vector<AffineMatch>& matches,
                   AffineCameraMatrix* cam2,
                   AffineCameraMatrix* cam3,
                   AffineCameraMatrix& cam1,
                   const std::vector<char>& inlier_mask);
  bool TriangulatePoints(const std::vector<AffineMatch>& matches,
                         const std::vector<AffineCameraMatrix>& cam_mats,
                         const std::vector<char>& inlier_mask,
                         std::vector<Eigen::Vector3d>* points3D,
                         std::vector<double>* tri_errors);

  void FastStatisticalOutlierRemoval(std::vector<Eigen::Vector3d>& points,
                                     std::vector<Eigen::Vector3ub>& colors,
                                     double radius,
                                     int min_neighbors);
  void RefineCameraLocally(AffineCameraMatrix& cam,
                           const std::vector<Eigen::Vector2d>& points2D,
                           const std::vector<Eigen::Vector3d>& points3D);
  void ExportReprojectionErrorVectors(const std::string& output_dir) const;

  const AffineMapperOptions* options_;
  std::string image_path_;
  std::string database_path_;
  std::shared_ptr<ReconstructionManager> reconstruction_manager_;
  Database database_;
  std::unordered_map<camera_t, Camera> cameras_;
  std::unordered_map<image_t, Image> images_;
  std::unordered_map<std::string, Callback> callbacks_;
  std::unordered_map<image_t, Bitmap> image_bitmaps_;
  std::string output_path_;

  int patchmatch_iterations_ = 15;
  int patchmatch_samples_ = 20;
  float patchmatch_perturb_depth_ = 0.1f;
  float patchmatch_perturb_angle_ = 0.1f;

  void* d_rand_states_ = nullptr;
  PixelState* d_pixel_states_ = nullptr;
  std::vector<PixelState> h_pixel_states_;

  bool InitRandomStates(int width, int height);
  void FreeGPUMemory();
  bool GetImageColor(image_t image_id,
                     const Eigen::Vector2d& point,
                     Eigen::Vector3ub* color);
  std::shared_ptr<Reconstruction> reconstruction_;
  std::unordered_map<image_t, AffineCameraMatrix> image_cameras_;

  bool ProcessReferenceImage(image_t ref_id,
                             const std::vector<image_t>& src_ids,
                             std::vector<Eigen::Vector3d>& out_points,
                             std::vector<Eigen::Vector3ub>& out_colors,
                             std::vector<float>& out_depth_map);

  void FilterPointsByGeometricConsistency(
      std::vector<Eigen::Vector3d>& points,
      std::vector<Eigen::Vector3ub>& colors,
      const std::unordered_map<image_t, AffineCameraMatrix>& cameras,
      const std::unordered_map<image_t, std::vector<float>>& depth_maps,
      const std::unordered_map<image_t, std::pair<int, int>>& image_sizes,
      float max_depth_diff_ratio,
      int min_consistent_views);
  bool GrowSemiDensePoints(image_t ref_id,
                           const std::vector<image_t>& src_ids,
                           std::vector<Eigen::Vector3d>& out_points,
                           std::vector<Eigen::Vector3ub>& out_colors);
};

int RunAffineMapper(int argc, char** argv);

inline std::ostream& operator<<(std::ostream& os, const AffineMatch& match) {
  os << "AffineMatch(x1=(" << match.x1.x() << "," << match.x1.y() << "), "
     << "x2=(" << match.x2.x() << "," << match.x2.y() << "), "
     << "x3=(" << match.x3.x() << "," << match.x3.y() << "))";
  return os;
}
inline std::ostream& operator<<(std::ostream& os,
                                const AffineCameraMatrix& cam) {
  os << "AffineCameraMatrix(theta=" << cam.theta << ", "
     << "rho=" << cam.rho << ", delta=" << cam.delta << ", s=" << cam.s << ")";
  return os;
}
bool SolveAffineCameraMatrixRANSAC(const std::vector<Eigen::Vector2d>& points2D,
                                   const std::vector<Eigen::Vector3d>& points3D,
                                   Eigen::Matrix<double, 3, 4>* camera_matrix,
                                   std::vector<char>* inlier_mask,
                                   double max_error = 3.0,
                                   int max_iterations = 1000);
inline bool SolveAffineCameraMatrix(
    const std::vector<Eigen::Vector2d>& points2D,
    const std::vector<Eigen::Vector3d>& points3D,
    Eigen::Matrix<double, 3, 4>* camera_matrix) {
  const int N = points2D.size();
  if (N < 4) return false;

  // Normalize 2D points
  Eigen::Vector2d mean2D(0, 0);
  double scale2D = 0;
  for (const auto& p : points2D) {
    mean2D += p;
  }
  mean2D /= N;
  for (const auto& p : points2D) {
    scale2D += (p - mean2D).norm();
  }
  scale2D = sqrt(2.0) * N /
            (scale2D + 1e-9);  // Make average distance equal to sqrt(2)
  Eigen::Matrix3d T2 = Eigen::Matrix3d::Identity();
  T2(0, 0) = scale2D;
  T2(1, 1) = scale2D;
  T2(0, 2) = -scale2D * mean2D.x();
  T2(1, 2) = -scale2D * mean2D.y();

  // Normalize 3D points (optional, helps with numerical stability)
  Eigen::Vector3d mean3D(0, 0, 0);
  double scale3D = 0;
  for (const auto& p : points3D) {
    mean3D += p;
  }
  mean3D /= N;
  for (const auto& p : points3D) {
    scale3D += (p - mean3D).norm();
  }
  scale3D = sqrt(3.0) * N /
            (scale3D + 1e-9);  // Make average distance equal to sqrt(3)
  Eigen::Matrix4d T3 = Eigen::Matrix4d::Identity();
  T3(0, 0) = scale3D;
  T3(1, 1) = scale3D;
  T3(2, 2) = scale3D;
  T3(0, 3) = -scale3D * mean3D.x();
  T3(1, 3) = -scale3D * mean3D.y();
  T3(2, 3) = -scale3D * mean3D.z();

  // Build the linear system A * x = b
  Eigen::MatrixXd A(2 * N, 8);
  Eigen::VectorXd b(2 * N);
  for (int i = 0; i < N; ++i) {
    Eigen::Vector4d Xh = T3 * points3D[i].homogeneous();
    Eigen::Vector3d uh = T2 * points2D[i].homogeneous();
    double u = uh.x(), v = uh.y();
    A.row(2 * i) << Xh[0], Xh[1], Xh[2], Xh[3], 0, 0, 0, 0;
    A.row(2 * i + 1) << 0, 0, 0, 0, Xh[0], Xh[1], Xh[2], Xh[3];
    b(2 * i) = u;
    b(2 * i + 1) = v;
  }

  Eigen::VectorXd x =
      A.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);

  // Construct the normalized camera matrix
  Eigen::Matrix<double, 3, 4> C_norm = Eigen::Matrix<double, 3, 4>::Zero();
  C_norm(0, 0) = x(0);
  C_norm(0, 1) = x(1);
  C_norm(0, 2) = x(2);
  C_norm(0, 3) = x(3);
  C_norm(1, 0) = x(4);
  C_norm(1, 1) = x(5);
  C_norm(1, 2) = x(6);
  C_norm(1, 3) = x(7);
  C_norm(2, 3) = 1.0;

  // Denormalize back to original coordinates: C = T2^{-1} * C_norm * T3
  Eigen::Matrix<double, 3, 4> C = T2.inverse() * C_norm * T3;
  *camera_matrix = C;
  return true;
}
inline bool SolveAffineCameraMatrixRANSAC(
    const std::vector<Eigen::Vector2d>& points2D,
    const std::vector<Eigen::Vector3d>& points3D,
    Eigen::Matrix<double, 3, 4>* camera_matrix,
    std::vector<char>* inlier_mask,
    double max_error,
    int max_iterations) {
  const int N = points2D.size();
  if (N < 4) return false;

  // Prepare storage for the best model
  int best_num_inliers = 0;
  std::vector<char> best_inlier_mask(N, 0);
  Eigen::Matrix<double, 3, 4> best_camera;

  // RANSAC main loop
  for (int iter = 0; iter < max_iterations; ++iter) {
    // Randomly select 4 distinct indices
    std::vector<int> indices(4);
    for (int i = 0; i < 4; ++i) {
      indices[i] = rand() % N;
      // Ensure uniqueness (simple but may be inefficient for large N, but okay)
      for (int j = 0; j < i; ++j) {
        if (indices[i] == indices[j]) {
          indices[i] = rand() % N;
          j = -1;  // restart check
        }
      }
    }

    // Extract the sample
    std::vector<Eigen::Vector2d> sample2D(4);
    std::vector<Eigen::Vector3d> sample3D(4);
    for (int i = 0; i < 4; ++i) {
      sample2D[i] = points2D[indices[i]];
      sample3D[i] = points3D[indices[i]];
    }

    // Solve for camera matrix using the sample
    Eigen::Matrix<double, 3, 4> candidate;
    if (!SolveAffineCameraMatrix(sample2D, sample3D, &candidate)) {
      continue;  // invalid sample
    }

    // Evaluate inliers for this candidate
    std::vector<char> inlier(N, 0);
    int inlier_count = 0;
    for (int i = 0; i < N; ++i) {
      Eigen::Vector4d Xh(
          points3D[i].x(), points3D[i].y(), points3D[i].z(), 1.0);
      Eigen::Vector3d proj_h = candidate * Xh;
      if (proj_h.z() == 0) continue;
      Eigen::Vector2d proj = proj_h.hnormalized();
      double error = (proj - points2D[i]).norm();
      if (error < max_error) {
        inlier[i] = 1;
        ++inlier_count;
      }
    }

    // Update best model if this one has more inliers
    if (inlier_count > best_num_inliers) {
      best_num_inliers = inlier_count;
      best_camera = candidate;
      best_inlier_mask.swap(inlier);
    }
  }

  // Check if we found a valid model
  if (best_num_inliers < 4) {
    return false;
  }

  // Refine the model using all inliers
  std::vector<Eigen::Vector2d> inlier2D;
  std::vector<Eigen::Vector3d> inlier3D;
  for (int i = 0; i < N; ++i) {
    if (best_inlier_mask[i]) {
      inlier2D.push_back(points2D[i]);
      inlier3D.push_back(points3D[i]);
    }
  }
  if (!SolveAffineCameraMatrix(inlier2D, inlier3D, &best_camera)) {
    return false;
  }

  *camera_matrix = best_camera;
  *inlier_mask = best_inlier_mask;
  return true;
}
inline void VoxelFilter_(std::vector<Eigen::Vector3d>& points,
                         std::vector<Eigen::Vector3ub>& colors,
                         double voxel_size,
                         size_t min_points_per_voxel = 3) {
  if (points.empty()) return;
  const size_t N = points.size();
  std::vector<std::pair<uint64_t, size_t>> voxel_keys(N);

#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
    int64_t ix = static_cast<int64_t>(std::floor(points[i].x() / voxel_size));
    int64_t iy = static_cast<int64_t>(std::floor(points[i].y() / voxel_size));
    int64_t iz = static_cast<int64_t>(std::floor(points[i].z() / voxel_size));
    uint64_t key = (static_cast<uint64_t>(ix) & 0x1FFFFF) << 42 |
                   (static_cast<uint64_t>(iy) & 0x1FFFFF) << 21 |
                   (static_cast<uint64_t>(iz) & 0x1FFFFF);
    voxel_keys[i] = {key, static_cast<size_t>(i)};
  }

  std::sort(voxel_keys.begin(),
            voxel_keys.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::vector<Eigen::Vector3d> new_points;
  std::vector<Eigen::Vector3ub> new_colors;
  new_points.reserve(N / 2);

  size_t start = 0;
  while (start < N) {
    size_t end = start + 1;
    while (end < N && voxel_keys[end].first == voxel_keys[start].first) ++end;
    size_t count = end - start;
    if (count < min_points_per_voxel) {
      start = end;
      continue;
    }

    Eigen::Vector3d pos_sum(0, 0, 0);
    Eigen::Vector3d col_sum(0, 0, 0);
    for (size_t j = start; j < end; ++j) {
      size_t idx = voxel_keys[j].second;
      pos_sum += points[idx];
      col_sum +=
          Eigen::Vector3d(colors[idx][0], colors[idx][1], colors[idx][2]);
    }
    double inv_count = 1.0 / count;
    Eigen::Vector3d avg_pos = pos_sum * inv_count;
    Eigen::Vector3d avg_col = col_sum * inv_count;

    new_points.push_back(avg_pos);
    new_colors.push_back(
        Eigen::Vector3ub(static_cast<uint8_t>(std::round(avg_col.x())),
                         static_cast<uint8_t>(std::round(avg_col.y())),
                         static_cast<uint8_t>(std::round(avg_col.z()))));
    start = end;
  }

  points.swap(new_points);
  colors.swap(new_colors);
}
inline double ComputeMeanReprojectionError(
    const std::shared_ptr<Reconstruction>& reconstruction,
    const std::unordered_map<image_t, AffineCameraMatrix>& image_cameras) {
  double total_error = 0.0;
  int valid_observations = 0;

  for (const auto point3D_id : reconstruction->Point3DIds()) {
    const Point3D& point3D = reconstruction->Point3D(point3D_id);
    for (const auto& elem : point3D.track.Elements()) {
      const image_t image_id = elem.image_id;
      const point2D_t point2D_idx = elem.point2D_idx;

      auto it_cam = image_cameras.find(image_id);
      if (it_cam == image_cameras.end()) continue;

      const AffineCameraMatrix& cam = it_cam->second;
      const Image& image = reconstruction->Image(image_id);
      if (point2D_idx >= image.NumPoints2D()) continue;

      const Eigen::Vector2d& obs_raw = image.Point2D(point2D_idx).xy;
      const double height = reconstruction->Camera(image.CameraId()).height;
      const Eigen::Vector2d obs(obs_raw.x(), height - obs_raw.y());
      const Eigen::Vector3d X = point3D.xyz;

      // Project 3D point using affine camera model
      Eigen::Vector3d proj_h = cam.mat * X.homogeneous();
      if (proj_h.z() == 0) continue;
      Eigen::Vector2d proj = proj_h.hnormalized();

      double error = (proj - obs).norm();
      total_error += error;
      ++valid_observations;
    }
  }

  if (valid_observations == 0) return -1.0;
  return total_error / valid_observations;
}
inline void ExportAffineCameras(
    const std::string& output_dir,
    const std::unordered_map<image_t, AffineCameraMatrix>& cameras) {
  colmap::CreateDirIfNotExists(output_dir);
  std::string path = colmap::JoinPaths(output_dir, "affine_cameras.txt");
  std::ofstream file(path);
  if (!file.is_open()) {
    LOG(ERROR) << "Cannot write camera file: " << path;
    return;
  }
  // 每行：image_id m00 m01 m02 t0 m10 m11 m12 t1
  for (const auto& [img_id, cam] : cameras) {
    const auto& m = cam.mat;
    file << img_id << " " << m(0, 0) << " " << m(0, 1) << " " << m(0, 2) << " "
         << m(0, 3) << " " << m(1, 0) << " " << m(1, 1) << " " << m(1, 2) << " "
         << m(1, 3) << "\n";
  }
  LOG(INFO) << "Exported " << cameras.size() << " affine cameras to " << path;
}

// 导出每张影像的重投影误差图（灰度 PNG）
inline void ExportReprojectionErrorMaps(
    const std::string& output_dir,
    const std::unordered_map<image_t, AffineCameraMatrix>& cameras,
    const Reconstruction& reconstruction,  // 注意：直接使用 Reconstruction 引用
    const std::unordered_map<image_t, Image>& images,
    const std::unordered_map<camera_t, Camera>& cameras_info) {
  colmap::CreateDirIfNotExists(output_dir);

  for (const auto& [img_id, cam] : cameras) {
    if (!images.count(img_id)) continue;
    const Image& image = images.at(img_id);
    if (!reconstruction.ExistsImage(img_id)) continue;

    const Image& rec_image =
        reconstruction.Image(img_id);  // 正确用法，返回 colmap::Image&
    const Camera& cam_info = cameras_info.at(image.CameraId());
    const int width = static_cast<int>(cam_info.width);
    const int height = static_cast<int>(cam_info.height);
    const double img_height = cam_info.height;

    // 存储每个像素的误差（-1 表示无观测）
    std::vector<float> pixel_error(width * height, -1.0f);
    double max_error = 0.0;

    // 遍历所有 3D 点，找出在当前影像上的观测并计算误差
    for (const auto point3D_id : reconstruction.Point3DIds()) {
      const Point3D& p3d = reconstruction.Point3D(point3D_id);
      for (const auto& elem : p3d.track.Elements()) {
        if (elem.image_id != img_id) continue;
        const point2D_t pt_idx = elem.point2D_idx;
        if (pt_idx >= rec_image.NumPoints2D()) continue;

        const Eigen::Vector2d& xy_raw = rec_image.Point2D(pt_idx).xy;
        // 转换为以左下角为原点的坐标系（与投影矩阵坐标轴一致）
        Eigen::Vector2d obs(xy_raw.x(), img_height - xy_raw.y());

        // 投影 3D 点
        Eigen::Vector3d X = p3d.xyz;
        Eigen::Vector3d proj_h = cam.mat * X.homogeneous();
        if (proj_h.z() == 0) continue;
        Eigen::Vector2d proj = proj_h.hnormalized();

        double err = (proj - obs).norm();

        // 转换回左上角像素坐标
        int col = static_cast<int>(std::round(obs.x()));
        int row = static_cast<int>(std::round(img_height - obs.y()));
        if (col < 0 || col >= width || row < 0 || row >= height) continue;

        pixel_error[row * width + col] = static_cast<float>(err);
        if (err > max_error) max_error = err;
      }
    }

    if (max_error == 0.0) continue;

    // 生成灰度误差图（黑色 = 无观测 / 误差 0，白色 = max_error）
    Bitmap error_map;
    error_map.Allocate(width, height, false);  // 灰度图
    for (int r = 0; r < height; ++r) {
      for (int c = 0; c < width; ++c) {
        float err = pixel_error[r * width + c];
        uint8_t val = 0;
        if (err >= 0) {
          val = static_cast<uint8_t>(std::min(255.0, err / max_error * 255.0));
        }
        error_map.SetPixel(c, r, BitmapColor<uint8_t>(val, val, val));
      }
    }

    std::string filename =
        colmap::JoinPaths(output_dir, std::to_string(img_id) + "_error.png");
    error_map.Write(filename);
    LOG(INFO) << "Saved error map for image " << img_id;
  }
}
// Bresenham 直线绘制算法
inline void DrawLine(Bitmap* bitmap,
              int x0,
              int y0,
              int x1,
              int y1,
              const BitmapColor<uint8_t>& color) {
  int dx = std::abs(x1 - x0);
  int dy = std::abs(y1 - y0);
  int sx = (x0 < x1) ? 1 : -1;
  int sy = (y0 < y1) ? 1 : -1;
  int err = dx - dy;

  while (true) {
    if (x0 >= 0 && x0 < bitmap->Width() && y0 >= 0 && y0 < bitmap->Height())
      bitmap->SetPixel(x0, y0, color);
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x0 += sx;
    }
    if (e2 < dx) {
      err += dx;
      y0 += sy;
    }
  }
}

// 在图像上绘制一个十字标记（用于标示观测点）
inline void DrawCross(Bitmap* bitmap,
               int x,
               int y,
               const BitmapColor<uint8_t>& color,
               int size = 3) {
  for (int i = -size; i <= size; ++i) {
    if (x + i >= 0 && x + i < bitmap->Width() && y >= 0 && y < bitmap->Height())
      bitmap->SetPixel(x + i, y, color);
    if (x >= 0 && x < bitmap->Width() && y + i >= 0 && y + i < bitmap->Height())
      bitmap->SetPixel(x, y + i, color);
  }
}
}  // namespace colmap