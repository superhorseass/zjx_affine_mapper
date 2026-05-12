#include "affine_mapper.h"

#include "colmap/controllers/option_manager.h"
#include "colmap/estimators/triangulation.h"
#include "colmap/exe/feature.h"
#include "colmap/feature/matcher.h"
#include "colmap/feature/types.h"
#include "colmap/geometry/pose.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/geometry/triangulation.h"
#include "colmap/optim/ransac.h"
#include "colmap/scene/point3d.h"
#include "colmap/scene/track.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"
#include "colmap/util/ply.h"
#include "colmap/util/types.h"

#include <set>

#include "affine_fundamental.h"
#include "motion_decomposition.h"
#include "mvs_cuda_kernels.cuh"
#include "sparse_point_cloud_builder.h"
#define CUDA_CHECK(call, desc)                                             \
  do {                                                                     \
    cudaError_t err = call;                                                \
    if (err != cudaSuccess) {                                              \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" \
                << desc << ") - " << cudaGetErrorString(err)               \
                << " (code=" << err << ")" << std::endl;                   \
      return;                                                              \
    }                                                                      \
  } while (0)
#define CUDA_CHECK_BOOL(call, desc)                                        \
  do {                                                                     \
    cudaError_t err = call;                                                \
    if (err != cudaSuccess) {                                              \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" \
                << desc << ") - " << cudaGetErrorString(err)               \
                << " (code=" << err << ")" << std::endl;                   \
      return false;                                                        \
    }                                                                      \
  } while (0)
namespace colmap {
// Implement AffineCameraMatrix::InitIdentity
void AffineCameraMatrix::InitIdentity() {
  mat.setZero();
  // Identity projection matrix: [I | 0]
  mat(0, 0) = 1.0;
  mat(1, 1) = 1.0;
  mat(2, 3) = 1.0;
  theta = 0.0;
  rho = 0.0;
  delta = 0.0;
  s = 1.0;
}
bool AffineIncrementalPipeline::GetImageColor(const image_t image_id,
                                              const Eigen::Vector2d& point,
                                              Eigen::Vector3ub* color) {
  // Find or load the bitmap
  auto it = image_bitmaps_.find(image_id);
  if (it == image_bitmaps_.end()) {
    const auto& img = images_.at(image_id);
    std::string path = JoinPaths(image_path_, img.Name());
    Bitmap bitmap;
    if (!bitmap.Read(path)) {
      LOG(ERROR) << "Failed to read image: " << path;
      return false;
    }
    it = image_bitmaps_.emplace(image_id, std::move(bitmap)).first;
  }
  const Bitmap& bitmap = it->second;

  // Get pixel coordinates using nearest neighbor (origin at top-left corner)
  int col = static_cast<int>(std::round(point.x()));
  int row = static_cast<int>(std::round(point.y()));
  if (col < 0 || col >= bitmap.Width() || row < 0 || row >= bitmap.Height()) {
    return false;
  }

  // COLMAP's GetPixel uses BitmapColor structure
  BitmapColor<uint8_t> bitmap_color;
  if (!bitmap.GetPixel(col, row, &bitmap_color)) {
    return false;
  }

  *color = Eigen::Vector3ub(bitmap_color.r, bitmap_color.g, bitmap_color.b);
  return true;
}
// DLT triangulation
void TriangulateDLT(const std::vector<Eigen::Matrix3x4d>& proj_mats,
                    const std::vector<Eigen::Vector2d>& points2D,
                    Eigen::Vector4d* point3D_h) {
  CHECK_EQ(proj_mats.size(), points2D.size());
  Eigen::MatrixXd A(2 * proj_mats.size(), 4);
  for (size_t i = 0; i < proj_mats.size(); ++i) {
    const double u = points2D[i].x();
    const double v = points2D[i].y();
    const Eigen::Matrix3x4d& P = proj_mats[i];
    // u corresponds to P.row(0), v corresponds to P.row(1)
    A.row(2 * i) = P.row(0) - u * P.row(2);
    A.row(2 * i + 1) = P.row(1) - v * P.row(2);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
  *point3D_h = svd.matrixV().col(3);
}
// For affine camera, triangulation angle is not meaningful, so we skip this
// check or return a dummy value
double CalculateTriangulationAngle(const Eigen::Matrix3x4d& proj_mat1,
                                   const Eigen::Matrix3x4d& proj_mat2,
                                   const Eigen::Vector3d& point3D) {
  // Affine camera has no camera center, so return a large value to pass the
  // check
  return 90.0;  // Return 90 degrees (in radians it's M_PI/2)
}
// Constructor for AffineIncrementalPipeline
AffineIncrementalPipeline::AffineIncrementalPipeline(
    const AffineMapperOptions* options,
    const std::string& image_path,
    const std::string& database_path,
    std::shared_ptr<ReconstructionManager> reconstruction_manager,
    const std::string& output_path)  // 新增
    : options_(options),
      image_path_(image_path),
      database_path_(database_path),
      reconstruction_manager_(reconstruction_manager),
      database_(database_path),
      output_path_(output_path) {
  CHECK_NOTNULL(options_);
  CHECK_NOTNULL(reconstruction_manager_.get());
  CHECK(ExistsDir(image_path));
  CHECK(ExistsFile(database_path));
  LOG(INFO) << "Successfully opened database: " << database_path_;
  // Load all cameras from database
  const std::vector<Camera> all_cameras = database_.ReadAllCameras();
  for (const auto& camera : all_cameras) {
    cameras_[camera.camera_id] = camera;
  }
  // Load all images from database
  const std::vector<Image> all_images = database_.ReadAllImages();
  for (const auto& image : all_images) {
    images_[image.ImageId()] = image;
  }
  options_->Check();
}
void AffineIncrementalPipeline::AddCallback(const std::string& name,
                                            const Callback& callback) {
  callbacks_[name] = callback;
}
// Load three-view matches from database
bool AffineIncrementalPipeline::LoadThreeViewMatches(
    std::vector<AffineMatch>* matches) {
  matches->clear();
  // Check reference image count
  if (options_->ref_image_ids.size() != 3) {
    LOG(ERROR) << "Reference image IDs must contain exactly 3 images";
    return false;
  }
  const image_t img1_id = options_->ref_image_ids[0];
  const image_t img2_id = options_->ref_image_ids[1];
  const image_t img3_id = options_->ref_image_ids[2];
  // Check if reference images exist
  if (!images_.count(img1_id) || !images_.count(img2_id) ||
      !images_.count(img3_id)) {
    LOG(ERROR) << "Reference images not found in database";
    return false;
  }
  // Read matches between reference images
  FeatureMatches matches_12, matches_13, matches_23;
  matches_12 = database_.ReadMatches(img1_id, img2_id);
  matches_13 = database_.ReadMatches(img1_id, img3_id);
  matches_23 = database_.ReadMatches(img2_id, img3_id);
  //LOG(INFO) << "Loaded matches: 1-2=" << matches_12.size()
  //          << ", 1-3=" << matches_13.size() << ", 2-3=" << matches_23.size();
  // Build match maps
  std::unordered_map<point2D_t, point2D_t> match_map_12;
  for (const auto& match : matches_12) {
    match_map_12[match.point2D_idx1] = match.point2D_idx2;
  }
  std::unordered_map<point2D_t, point2D_t> match_map_13;
  for (const auto& match : matches_13) {
    match_map_13[match.point2D_idx1] = match.point2D_idx2;
  }
  std::unordered_map<point2D_t, point2D_t> match_map_23;
  for (const auto& match : matches_23) {
    match_map_23[match.point2D_idx1] = match.point2D_idx2;
  }
  // Get camera information for reference images to get image size and convert
  // y-axis
  const Image& img1 = images_.at(img1_id);
  const Camera& cam1 = cameras_.at(img1.CameraId());
  const double height1 = cam1.height;
  const double width1 = cam1.width;

  const Image& img2 = images_.at(img2_id);
  const Camera& cam2 = cameras_.at(img2.CameraId());
  const double height2 = cam2.height;
  const double width2 = cam2.width;

  const Image& img3 = images_.at(img3_id);
  const Camera& cam3 = cameras_.at(img3.CameraId());
  const double height3 = cam3.height;
  const double width3 = cam3.width;

  //LOG(INFO) << "Image 1 size: width=" << width1 << ", height=" << height1;
  //LOG(INFO) << "Image 2 size: width=" << width2 << ", height=" << height2;
  //LOG(INFO) << "Image 3 size: width=" << width3 << ", height=" << height3;

  // Read keypoints for reference images
  FeatureKeypoints keypoints1, keypoints2, keypoints3;
  keypoints1 = database_.ReadKeypoints(img1_id);
  keypoints2 = database_.ReadKeypoints(img2_id);
  keypoints3 = database_.ReadKeypoints(img3_id);
  //LOG(INFO) << "Loaded keypoints: 1=" << keypoints1.size()
  //          << ", 2=" << keypoints2.size() << ", 3=" << keypoints3.size();
  // Filter three-view consistent matches
  for (const auto& [p1_id, p2_id] : match_map_12) {
    // Check if img1->img3 match exists
    if (!match_map_13.count(p1_id)) continue;
    const point2D_t p3_id_from_13 = match_map_13.at(p1_id);
    // Check if img2->img3 match exists
    if (!match_map_23.count(p2_id)) continue;
    const point2D_t p3_id_from_23 = match_map_23.at(p2_id);
    // Ensure 3D consistency
    if (p3_id_from_13 != p3_id_from_23) continue;
    // Validate keypoint indices
    if (p1_id >= static_cast<point2D_t>(keypoints1.size()) ||
        p2_id >= static_cast<point2D_t>(keypoints2.size()) ||
        p3_id_from_13 >= static_cast<point2D_t>(keypoints3.size())) {
      continue;
    }
    // Create three-view match
    AffineMatch tri_match;
    tri_match.x1 =
        Eigen::Vector2d(keypoints1[p1_id].x, height1 - keypoints1[p1_id].y);
    tri_match.x2 =
        Eigen::Vector2d(keypoints2[p2_id].x, height2 - keypoints2[p2_id].y);
    tri_match.x3 = Eigen::Vector2d(keypoints3[p3_id_from_13].x,
                                   height3 - keypoints3[p3_id_from_13].y);
    tri_match.p1_id = p1_id;
    tri_match.p2_id = p2_id;
    tri_match.p3_id = p3_id_from_13;
    tri_match.is_inlier = true;
    matches->push_back(tri_match);
  }
  if (matches->empty()) {
    LOG(ERROR) << "No three-view matches found";
    return false;
  }
  LOG(INFO) << "Loaded " << matches->size() << " three-view matches";
  return true;
}
// Estimate affine fundamental matrix (RANSAC implementation)
bool AffineIncrementalPipeline::EstimateAffineFundamentalMatrix(
    const std::vector<AffineMatch>& matches,
    Eigen::Matrix<double, 3, 3>* F_A,
    std::vector<char>* inlier_mask,
    bool is_13) {
  //LOG(INFO) << "Estimating affine fundamental matrix with " << matches.size()
  //          << " matches" << (is_13 ? " (1-3 view)" : " (1-2 view)");
  bool success;
  if (is_13) {
    success = EstimateAffineFundamentalMatrixRANSAC13(
        options_->ransac_options, matches, F_A, inlier_mask);
  } else {
    success = EstimateAffineFundamentalMatrixRANSAC(
        options_->ransac_options, matches, F_A, inlier_mask);
  }
  if (success) {
    LOG(INFO) << "Estimated F_A matrix:\n" << *F_A;
    LOG(INFO) << "Inlier count: "
              << std::count(inlier_mask->begin(), inlier_mask->end(), 1) << "/"
              << matches.size();
  } else {
    LOG(ERROR) << "Failed to estimate affine fundamental matrix"
               << (is_13 ? " (1-3 view)" : " (1-2 view)");
  }
  return success;
}
// Decompose motion: extract motion parameters from affine fundamental matrix
bool AffineIncrementalPipeline::DecomposeMotion(
    const Eigen::Matrix<double, 3, 3>& F_A,
    AffineCameraMatrix* cam_out,
    const AffineCameraMatrix& cam_in,
    const std::vector<AffineMatch>& matches) {
  double theta, delta, s;
  if (!DecomposeAffineMotionWithOptimalParams(
          F_A, matches, cam_in, &theta, &delta, &s)) {
    LOG(WARNING) << "Failed to decompose affine motion";
    return false;
  }
  // Initialize camera matrix to identity
  cam_out->InitIdentity();
  // Set motion parameters
  cam_out->theta = theta;
  cam_out->delta = delta;
  cam_out->s = s;
  LOG(INFO) << "Decomposed motion parameters: theta=" << theta
            << " rad, delta=" << delta << " rad, s=" << s;
  // Build projection matrix according to document's formula
  const double phi =
      delta;  // phi is the angle of the rotation axis with X-axis
  const double cos_phi = cos(phi);
  const double sin_phi = sin(phi);
  const double cos_phi_minus_theta = cos(phi - theta);
  const double sin_phi_minus_theta = sin(phi - theta);
  // Compute D matrix: D = [cos(phi); sin(phi)] * [cos(phi-theta)
  // sin(phi-theta)]
  Eigen::Matrix2d D;
  D(0, 0) = cos_phi * cos_phi_minus_theta;
  D(0, 1) = cos_phi * sin_phi_minus_theta;
  D(1, 0) = sin_phi * cos_phi_minus_theta;
  D(1, 1) = sin_phi * sin_phi_minus_theta;
  LOG(INFO) << "D matrix:\n" << D;
  // Compute R(theta) matrix (clockwise rotation theta)
  const Eigen::Matrix2d R_theta = RotationMatrix2D(theta);
  LOG(INFO) << "R_theta matrix:\n" << R_theta;
  // Compute E matrix: E = R(theta) - D
  Eigen::Matrix2d E = R_theta - D;
  LOG(INFO) << "E matrix:\n" << E;
  // Initial rho is 0, so M' = s*(D + cos(0)*E) = s*(D + E) = s*R_theta
  cam_out->mat.block<2, 2>(0, 0) = s * (D + E);
  LOG(INFO) << "M' first two columns:\n" << cam_out->mat.block<2, 2>(0, 0);
  // Third column is s*sin(0)*Phi = 0, already zero-initialized
  LOG(INFO) << "M' third column: "
            << cam_out->mat.block<2, 1>(0, 2).transpose();
  // Set translation vector to 0 initially, will be updated later with average
  // match coordinates
  cam_out->mat(0, 3) = 0.0;
  cam_out->mat(1, 3) = 0.0;
  cam_out->mat(2, 3) = 1.0;
  LOG(INFO) << "Initial camera matrix:\n" << cam_out->mat;
  return true;
}
// Optimize rho parameter using gradient descent
bool AffineIncrementalPipeline::OptimizeRho(
    const std::vector<AffineMatch>& matches,
    AffineCameraMatrix* cam2,
    AffineCameraMatrix* cam3,
    AffineCameraMatrix& cam1,
    const std::vector<char>& inlier_mask) {  // 新增参数：内点掩码

  // ----- 计算固定的平移向量（仅使用内点） -----
  Eigen::Vector2d t(0, 0), t2(0, 0), t3(0, 0);
  int n = 0;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (!inlier_mask[i]) continue;
    const auto& match = matches[i];
    t += match.x1;
    t2 += match.x2;
    t3 += match.x3;
    ++n;
  }
  if (n == 0) {
    LOG(ERROR) << "No inliers for rho optimization";
    return false;
  }
  t /= n;
  t2 /= n;
  t3 /= n;

  // 固定平移部分到相机矩阵（优化过程中保持不变）
  cam1.mat(0, 3) = t.x();
  cam1.mat(1, 3) = t.y();
  cam2->mat(0, 3) = t2.x();
  cam2->mat(1, 3) = t2.y();
  cam3->mat(0, 3) = t3.x();
  cam3->mat(1, 3) = t3.y();

  // ----- 定义局部误差计算函数，使用固定的平移向量 -----
  auto ComputeError = [&](const AffineCameraMatrix& c1,
                          const AffineCameraMatrix& c2,
                          const AffineCameraMatrix& c3) -> double {
    // 提取 2x3 矩阵部分（去中心化后的投影矩阵）
    Eigen::Matrix<double, 2, 3> M1 = c1.mat.block<2, 3>(0, 0);
    Eigen::Matrix<double, 2, 3> M2 = c2.mat.block<2, 3>(0, 0);
    Eigen::Matrix<double, 2, 3> M3 = c3.mat.block<2, 3>(0, 0);

    // 构建 L 矩阵 (6x3) 及其伪逆（不依赖于匹配点，只需计算一次）
    Eigen::Matrix<double, 6, 3> L;
    L.block<2, 3>(0, 0) = M1;
    L.block<2, 3>(2, 0) = M2;
    L.block<2, 3>(4, 0) = M3;
    const Eigen::Matrix<double, 3, 6> L_plus =
        L.completeOrthogonalDecomposition().pseudoInverse();

    double total_error = 0.0;
    for (size_t i = 0; i < matches.size(); ++i) {
      if (!inlier_mask[i]) continue;
      const auto& match = matches[i];
      // 去中心化坐标（使用固定的平移）
      const Eigen::Vector2d delta_x1 = match.x1 - t;
      const Eigen::Vector2d delta_x2 = match.x2 - t2;
      const Eigen::Vector2d delta_x3 = match.x3 - t3;

      Eigen::Vector6d v_i;
      v_i << delta_x1, delta_x2, delta_x3;
      const Eigen::Vector3d delta_X_i = L_plus * v_i;

      const Eigen::Vector2d proj1 = M1 * delta_X_i;
      const Eigen::Vector2d proj2 = M2 * delta_X_i;
      const Eigen::Vector2d proj3 = M3 * delta_X_i;

      total_error += (proj1 - delta_x1).squaredNorm() +
                     (proj2 - delta_x2).squaredNorm() +
                     (proj3 - delta_x3).squaredNorm();
    }
    return total_error;
  };

  // ----- Grid search for initial rho12, rho13 -----
  double best_init_rho12 = 0.0;
  double best_init_rho13 = 0.0;
  double best_init_error = 1e9;
  for (double rho12_candidate = -M_PI / 2; rho12_candidate <= M_PI / 2;
       rho12_candidate += M_PI / 180) {
    for (double rho13_candidate = -M_PI / 2; rho13_candidate <= M_PI / 2;
         rho13_candidate += M_PI / 180) {
      cam2->rho = rho12_candidate;
      cam3->rho = rho13_candidate;
      cam2->UpdateMatrix();
      cam3->UpdateMatrix();
      double error = ComputeError(cam1, *cam2, *cam3);
      if (error < best_init_error) {
        best_init_error = error;
        best_init_rho12 = rho12_candidate;
        best_init_rho13 = rho13_candidate;
      }
    }
  }

  double rho12 = best_init_rho12;
  double rho13 = best_init_rho13;
  double best_error = best_init_error;
  double best_rho12 = best_init_rho12;
  double best_rho13 = best_init_rho13;
  LOG(INFO) << "Initial rho12: " << rho12 << ", initial rho13: " << rho13
            << ", initial error: " << best_error;

  // ----- Gradient descent optimization -----
  int converged_count = 0;
  double prev_best_error = best_error;
  for (int iter = 0; iter < options_->grad_max_iter; ++iter) {
    // 梯度计算
    const double rho12_plus = NormalizeAngle(rho12 + options_->grad_step);
    cam2->rho = rho12_plus;
    cam2->UpdateMatrix();
    const double error_rho12_plus = ComputeError(cam1, *cam2, *cam3);

    const double rho12_minus = NormalizeAngle(rho12 - options_->grad_step);
    cam2->rho = rho12_minus;
    cam2->UpdateMatrix();
    const double error_rho12_minus = ComputeError(cam1, *cam2, *cam3);

    // 计算 rho13 梯度时，cam2 恢复原值
    cam2->rho = rho12;
    cam2->UpdateMatrix();
    const double rho13_plus = NormalizeAngle(rho13 + options_->grad_step);
    cam3->rho = rho13_plus;
    cam3->UpdateMatrix();
    const double error_rho13_plus = ComputeError(cam1, *cam2, *cam3);

    const double rho13_minus = NormalizeAngle(rho13 - options_->grad_step);
    cam3->rho = rho13_minus;
    cam3->UpdateMatrix();
    const double error_rho13_minus = ComputeError(cam1, *cam2, *cam3);

    const double grad_rho12 =
        (error_rho12_plus - error_rho12_minus) / (2 * options_->grad_step);
    const double grad_rho13 =
        (error_rho13_plus - error_rho13_minus) / (2 * options_->grad_step);

    // 尝试直接采样更新
    bool updated = false;
    double new_rho12 = rho12;
    double new_rho13 = rho13;
    if (error_rho12_plus < best_error) {
      new_rho12 = rho12_plus;
      best_error = error_rho12_plus;
      best_rho12 = new_rho12;
      best_rho13 = rho13;
      updated = true;
    } else if (error_rho12_minus < best_error) {
      new_rho12 = rho12_minus;
      best_error = error_rho12_minus;
      best_rho12 = new_rho12;
      best_rho13 = rho13;
      updated = true;
    }
    if (error_rho13_plus < best_error) {
      new_rho13 = rho13_plus;
      best_error = error_rho13_plus;
      best_rho12 = rho12;
      best_rho13 = new_rho13;
      updated = true;
    } else if (error_rho13_minus < best_error) {
      new_rho13 = rho13_minus;
      best_error = error_rho13_minus;
      best_rho12 = rho12;
      best_rho13 = new_rho13;
      updated = true;
    }

    // 若采样无改进，则使用梯度下降
    if (!updated) {
      const double decay = 1.0 / (1.0 + iter * 0.001);
      new_rho12 -= options_->grad_step * grad_rho12 * decay;
      new_rho13 -= options_->grad_step * grad_rho13 * decay;
    }

    rho12 = NormalizeAngle(new_rho12);
    rho13 = NormalizeAngle(new_rho13);
    cam2->rho = rho12;
    cam3->rho = rho13;
    cam2->UpdateMatrix();
    cam3->UpdateMatrix();
    const double new_error = ComputeError(cam1, *cam2, *cam3);
    if (new_error < best_error) {
      best_error = new_error;
      best_rho12 = rho12;
      best_rho13 = rho13;
    }

    // 收敛判断
    if (fabs(best_error - prev_best_error) < options_->grad_eps) {
      converged_count++;
      if (converged_count >= 3) {
        LOG(INFO) << "Rho optimization converged at iter " << iter
                  << ", best error: " << best_error
                  << ", best rho12: " << best_rho12
                  << ", best rho13: " << best_rho13;
        break;
      }
    } else {
      converged_count = 0;
    }
    prev_best_error = best_error;

    if (iter == options_->grad_max_iter - 1) {
      LOG(WARNING) << "Rho optimization reached max iterations. Best error: "
                   << best_error;
    }
  }

  // ----- 应用最优 rho -----
  cam2->rho = best_rho12;
  cam3->rho = best_rho13;
  cam2->UpdateMatrix();
  cam3->UpdateMatrix();
  LOG(INFO) << "Optimized rho12: " << best_rho12 << ", rho13: " << best_rho13;

  return true;
}
// Triangulate 3D points (enforce validity checks with release-mode logs)
bool AffineIncrementalPipeline::TriangulatePoints(
    const std::vector<AffineMatch>& matches,
    const std::vector<AffineCameraMatrix>& cam_mats,
    const std::vector<char>& inlier_mask,
    std::vector<Eigen::Vector3d>* points3D,
    std::vector<double>* tri_errors) {
  CHECK_EQ(cam_mats.size(), 3);
  points3D->resize(matches.size());
  tri_errors->resize(matches.size(), 1e9);
  int valid_tri_count = 0;
  const double min_tri_angle_rad = DegToRad(options_->min_tri_angle);
  const double max_reproj_error = options_->sparse_point_cloud_options.max_reproj_error;  // Increased threshold for affine camera
  LOG(INFO) << "Triangulation parameters: min angle=" << options_->min_tri_angle
            << " degrees, max reproj error=" << max_reproj_error;
  LOG(INFO) << "Camera matrices for triangulation:";
  LOG(INFO) << "Cam1 matrix:\n" << cam_mats[0].mat;
  LOG(INFO) << "Cam2 matrix:\n" << cam_mats[1].mat;
  LOG(INFO) << "Cam3 matrix:\n" << cam_mats[2].mat;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (!inlier_mask[i]) {
      LOG(INFO) << "Point " << i << ": skipped (not inlier)";
      continue;
    }
    const auto& match = matches[i];
    //LOG(INFO) << "Processing point " << i << ": x1=" << match.x1.transpose()
    //          << ", x2=" << match.x2.transpose()
    //          << ", x3=" << match.x3.transpose();
    // Build projection matrices and 2D points list
    std::vector<Eigen::Matrix3x4d> proj_mats;
    proj_mats.push_back(cam_mats[0].mat);
    proj_mats.push_back(cam_mats[1].mat);
    proj_mats.push_back(cam_mats[2].mat);
    std::vector<Eigen::Vector2d> points2D;
    points2D.push_back(match.x1);
    points2D.push_back(match.x2);
    points2D.push_back(match.x3);
    // Triangulate 3D point
    Eigen::Vector4d point3D_h;
    TriangulateDLT(proj_mats, points2D, &point3D_h);
    //LOG(INFO) << "Point " << i
    //          << ": triangulated homogeneous point=" << point3D_h.transpose();
    const Eigen::Vector3d point3D = point3D_h.hnormalized();
    //LOG(INFO) << "Point " << i
    //          << ": triangulated 3D point=" << point3D.transpose();
    // Validity checks
    if (!std::isfinite(point3D.norm())) {
      LOG(INFO) << "Point " << i << ": skipped (infinite norm)";
      continue;
    }
    // For affine camera, z can be any value, so skip z<0 check
    // if (point3D.z() < 0) {  // Behind camera
    //     LOG(INFO) << "Point " << i << ": skipped (z < 0: " << point3D.z() <<
    //     ")"; continue;
    // }
    // Check triangulation angle (for affine camera, this is dummy value)
    const double tri_angle =
        CalculateTriangulationAngle(proj_mats[0], proj_mats[1], point3D);
    LOG(INFO) << "Point " << i
              << ": triangulation angle=" << RadToDeg(tri_angle)
              << " degrees (min required: " << options_->min_tri_angle << ")";
    // if (tri_angle < min_tri_angle_rad) {
    //     LOG(INFO) << "Point " << i << ": skipped (triangulation angle too
    //     small)"; continue;
    // }
    // Check reprojection error
    double reproj_error = 0.0;
    bool valid_reproj = true;
    for (int j = 0; j < 3; ++j) {
      const Eigen::Vector3d proj = proj_mats[j] * point3D_h;
      //LOG(INFO) << "Point " << i << " view " << j
      //          << ": projected homogeneous point=" << proj.transpose();
      if (proj.z() == 0) {
        valid_reproj = false;
        LOG(INFO) << "Point " << i << ": skipped (proj.z() == 0 for view " << j
                  << ")";
        break;
      }
      const Eigen::Vector2d proj_2d(proj.x() / proj.z(), proj.y() / proj.z());
      //LOG(INFO) << "Point " << i << " view " << j
      //          << ": projected 2D point=" << proj_2d.transpose()
      //          << ", actual=" << points2D[j].transpose();
      const double err = (proj_2d - points2D[j]).squaredNorm();
      reproj_error += err;
      //LOG(INFO) << "Point " << i << " view " << j << ": reproj error=" << err;
    }
    reproj_error /= 3.0;
    //LOG(INFO) << "Point " << i << ": average reproj error=" << reproj_error
    //          << " (max allowed: " << max_reproj_error << ")";
    if (!valid_reproj) {
      LOG(INFO) << "Point " << i << ": skipped (invalid reprojection)";
      continue;
    }
    if (reproj_error > max_reproj_error) {
      LOG(INFO) << "Point " << i << ": skipped (reprojection error too large)";
      continue;
    }
    // Store valid point
    (*points3D)[i] = point3D;
    (*tri_errors)[i] = reproj_error;
    valid_tri_count++;
    LOG(INFO) << "Point " << i << ": valid (added to result)";
  }
  LOG(INFO) << "Valid triangulated points: " << valid_tri_count << "/"
            << matches.size();
  return valid_tri_count > 0;
}
// Main pipeline execution
void AffineIncrementalPipeline::Run() {
  // -----------------------------------------------------------------------
  // 初始化 reconstruction manager
  // -----------------------------------------------------------------------
  if (reconstruction_manager_->Size() == 0) {
    reconstruction_manager_->Add();
    LOG(INFO) << "Created new reconstruction";
  }
  auto reconstruction = reconstruction_manager_->Get(0);
  reconstruction_ = reconstruction;

  // -----------------------------------------------------------------------
  // 添加相机到 reconstruction
  // -----------------------------------------------------------------------
  if (!cameras_.empty()) {
    for (const auto& cam_pair : cameras_) {
      if (!reconstruction->ExistsCamera(cam_pair.first)) {
        reconstruction->AddCamera(cam_pair.second);
        LOG(INFO) << "Added camera " << cam_pair.first << " to reconstruction";
      }
    }
  }

  // -----------------------------------------------------------------------
  // 添加图像到 reconstruction (包含 Rig 和 Frame 创建)
  // -----------------------------------------------------------------------
  if (!images_.empty()) {
    camera_t valid_cam_id = -1;
    if (!cameras_.empty()) {
      valid_cam_id = cameras_.begin()->first;
      LOG(INFO) << "Using valid camera ID " << valid_cam_id
                << " for images with invalid CameraId";
    }
    for (const auto& img_pair : images_) {
      Image img = img_pair.second;
      LOG(INFO) << "Processing image " << img.ImageId()
                << ", CameraId: " << img.CameraId();

      if (!reconstruction->ExistsCamera(img.CameraId())) {
        if (valid_cam_id != -1) {
          LOG(ERROR) << "Image " << img.ImageId() << " has invalid CameraId "
                     << img.CameraId() << ", using camera " << valid_cam_id
                     << " instead";
          img.SetCameraId(valid_cam_id);
        } else {
          LOG(ERROR) << "Image " << img.ImageId() << " has invalid CameraId "
                     << img.CameraId() << ", no valid cameras available";
          continue;
        }
      }

      if (!reconstruction->ExistsImage(img.ImageId())) {
        const image_t img_id = img.ImageId();
        const camera_t cam_id = img.CameraId();

        // 确保 Rig 存在
        if (!reconstruction->ExistsRig(cam_id)) {
          Rig rig;
          rig.SetRigId(cam_id);
          sensor_t sensor(SensorType::CAMERA, cam_id);
          rig.AddRefSensor(sensor);
          reconstruction->AddRig(rig);
          LOG(INFO) << "Created missing rig " << cam_id << " for camera "
                    << cam_id;
        }

        // 确保 Frame 存在
        if (!reconstruction->ExistsFrame(img_id)) {
          Frame frame;
          frame.SetFrameId(img_id);
          frame.SetRigId(cam_id);
          frame.SetRigFromWorld(
              Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()));
          sensor_t sensor(SensorType::CAMERA, cam_id);
          data_t data_id(sensor, img_id);
          frame.AddDataId(data_id);
          reconstruction->AddFrame(frame);
          LOG(INFO) << "Created frame " << img_id << " for image " << img_id
                    << ", rig " << cam_id;
        }

        // 加载关键点并设置 points2D
        FeatureKeypoints keypoints = database_.ReadKeypoints(img_id);
        if (!keypoints.empty()) {
          std::vector<Point2D> point2Ds;
          for (const auto& kp : keypoints) {
            Point2D point2D;
            point2D.xy = Eigen::Vector2d(kp.x, kp.y);
            point2D.point3D_id = kInvalidPoint3DId;
            point2Ds.push_back(point2D);
          }
          img.SetPoints2D(point2Ds);
          LOG(INFO) << "Loaded " << point2Ds.size() << " keypoints for image "
                    << img_id;
        } else {
          LOG(WARNING) << "No keypoints found for image " << img_id;
        }

        img.SetFrameId(img_id);
        LOG(INFO) << "Setting frame ID " << img.FrameId() << " for image "
                  << img_id;

        try {
          reconstruction->AddImage(img);
          LOG(INFO) << "Successfully added image " << img_id
                    << " to reconstruction";
        } catch (const std::exception& e) {
          LOG(ERROR) << "Exception when adding image " << img_id << ": "
                     << e.what();
        }
      } else {
        LOG(INFO) << "Image " << img.ImageId()
                  << " already exists in reconstruction";
      }
    }
  } else {
    LOG(ERROR) << "images_ is empty, no images to add";
  }

  // -----------------------------------------------------------------------
  // 1. 加载三视图匹配
  // -----------------------------------------------------------------------
  std::vector<AffineMatch> matches;
  if (!LoadThreeViewMatches(&matches)) {
    LOG(ERROR) << "Failed to load three-view matches";
    return;
  }

  // -----------------------------------------------------------------------
  // 2. 初始估计：使用分解获得参考相机的初值（作为后备）
  // -----------------------------------------------------------------------
  Eigen::Matrix<double, 3, 3> F_A_12, F_A_13;
  std::vector<char> inlier_mask_12, inlier_mask_13;
  AffineCameraMatrix cam1, cam2, cam3;
  cam1.InitIdentity();

  bool decompose_ok = EstimateAffineFundamentalMatrix(
                          matches, &F_A_12, &inlier_mask_12, false) &&
                      EstimateAffineFundamentalMatrix(
                          matches, &F_A_13, &inlier_mask_13, true) &&
                      DecomposeMotion(F_A_12, &cam2, cam1, matches) &&
                      DecomposeMotion(F_A_13, &cam3, cam1, matches);

  std::vector<char> combined_inlier_mask(matches.size(), 0);
  for (size_t i = 0; i < matches.size(); ++i) {
    combined_inlier_mask[i] = (inlier_mask_12[i] && inlier_mask_13[i]);
  }

  if (decompose_ok) {
    OptimizeRho(matches, &cam2, &cam3, cam1, combined_inlier_mask);
  } else {
    cam2.InitIdentity();
    cam3.InitIdentity();
  }

  // -----------------------------------------------------------------------
  // 3. 用分解相机三角化得到初始3D点
  // -----------------------------------------------------------------------
  std::vector<Eigen::Vector3d> points3D_init;
  std::vector<double> tri_errors_init;
  TriangulatePoints(matches,
                    {cam1, cam2, cam3},
                    combined_inlier_mask,
                    &points3D_init,
                    &tri_errors_init);

  // 收集用于RANSAC的2D-3D对应
  std::vector<Eigen::Vector2d> pts1_2d, pts2_2d, pts3_2d;
  std::vector<Eigen::Vector3d> pts1_3d, pts2_3d, pts3_3d;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (combined_inlier_mask[i] && tri_errors_init[i] < 1e8) {
      pts1_2d.push_back(matches[i].x1);
      pts1_3d.push_back(points3D_init[i]);
      pts2_2d.push_back(matches[i].x2);
      pts2_3d.push_back(points3D_init[i]);
      pts3_2d.push_back(matches[i].x3);
      pts3_3d.push_back(points3D_init[i]);
    }
  }

  // -----------------------------------------------------------------------
  // 4. 使用 RANSAC + 局部BA 精化参考相机（多次采样，严格内点）
  // -----------------------------------------------------------------------
  LOG(INFO) << "Refining reference cameras with multi-RANSAC + Local BA";

  // 定义精化函数
  auto RobustRefineCamera = [&](const std::vector<Eigen::Vector2d>& pts2D,
                                const std::vector<Eigen::Vector3d>& pts3D,
                                AffineCameraMatrix* cam_out,
                                image_t img_id) -> bool {
    if (pts2D.size() < 10) return false;

    const double ransac_thresh =
        options_->sparse_point_cloud_options.max_reproj_error * 1.5;
    const int max_trials = 2000;

    Eigen::Matrix<double, 3, 4> best_cam_mat;
    std::vector<char> best_inliers;
    int best_inlier_cnt = 0;
    double best_inlier_ratio = 0.0;

    // 多次 RANSAC 取最优
    std::mt19937 rng(
        std::chrono::steady_clock::now().time_since_epoch().count());
    for (int attempt = 0; attempt < 5; ++attempt) {
      Eigen::Matrix<double, 3, 4> cam_mat;
      std::vector<char> inliers;
      if (!SolveAffineCameraMatrixRANSAC(
              pts2D, pts3D, &cam_mat, &inliers, ransac_thresh, max_trials))
        continue;
      int cnt = std::count(inliers.begin(), inliers.end(), 1);
      double ratio = static_cast<double>(cnt) / pts2D.size();
      if (cnt > best_inlier_cnt && ratio > 0.3) {
        best_inlier_cnt = cnt;
        best_inlier_ratio = ratio;
        best_cam_mat = cam_mat;
        best_inliers = inliers;
      }
    }

    if (best_inlier_cnt < 12 || best_inlier_ratio < 0.3) {
      LOG(WARNING) << "RANSAC failed for camera " << img_id
                   << " (inliers=" << best_inlier_cnt
                   << ", ratio=" << best_inlier_ratio << ")";
      return false;
    }

    cam_out->mat = best_cam_mat;

    // 收集内点用于局部BA
    std::vector<Eigen::Vector2d> inlier2D;
    std::vector<Eigen::Vector3d> inlier3D;
    for (size_t i = 0; i < pts2D.size(); ++i) {
      if (best_inliers[i]) {
        inlier2D.push_back(pts2D[i]);
        inlier3D.push_back(pts3D[i]);
      }
    }

    // 局部BA优化相机（固定点）
    if (inlier2D.size() >= 10) {
      RefineCameraLocally(*cam_out, inlier2D, inlier3D);
    }

    LOG(INFO) << "Camera " << img_id << " refined with " << inlier2D.size()
              << " inliers (from " << pts2D.size() << ")";
    return true;
  };

  // 精化每张参考相机（cam1保持单位阵，不优化）
  bool cam2_refined =
      RobustRefineCamera(pts2_2d, pts2_3d, &cam2, options_->ref_image_ids[1]);
  bool cam3_refined =
      RobustRefineCamera(pts3_2d, pts3_3d, &cam3, options_->ref_image_ids[2]);

  if (!cam2_refined || !cam3_refined) {
    LOG(WARNING) << "Some reference cameras could not be refined, using "
                    "decomposed versions";
  }

  // 保存参考相机
  image_cameras_[options_->ref_image_ids[0]] = cam1;
  image_cameras_[options_->ref_image_ids[1]] = cam2;
  image_cameras_[options_->ref_image_ids[2]] = cam3;

  // -----------------------------------------------------------------------
  // 5. 用精化后的相机重新三角化并添加到reconstruction
  // -----------------------------------------------------------------------
  std::vector<Eigen::Vector3d> points3D_ref;
  std::vector<double> tri_errors_ref;
  TriangulatePoints(matches,
                    {cam1, cam2, cam3},
                    combined_inlier_mask,
                    &points3D_ref,
                    &tri_errors_ref);

  FeatureKeypoints keypoints1 =
      database_.ReadKeypoints(options_->ref_image_ids[0]);
  FeatureKeypoints keypoints2 =
      database_.ReadKeypoints(options_->ref_image_ids[1]);
  FeatureKeypoints keypoints3 =
      database_.ReadKeypoints(options_->ref_image_ids[2]);
  const Image& img1 = images_.at(options_->ref_image_ids[0]);
  const Camera& cam1_ref = cameras_.at(img1.CameraId());
  const double height1 = cam1_ref.height;
  const Image& img2 = images_.at(options_->ref_image_ids[1]);
  const Camera& cam2_ref = cameras_.at(img2.CameraId());
  const double height2 = cam2_ref.height;
  const Image& img3 = images_.at(options_->ref_image_ids[2]);
  const Camera& cam3_ref = cameras_.at(img3.CameraId());
  const double height3 = cam3_ref.height;

  const Eigen::Vector3ub default_color(255, 255, 255);
  for (size_t i = 0; i < points3D_ref.size(); ++i) {
    if (tri_errors_ref[i] >= 1e9 || !combined_inlier_mask[i]) continue;
    const auto& m = matches[i];
    Track track;
    track.AddElement(TrackElement(options_->ref_image_ids[0], m.p1_id));
    track.AddElement(TrackElement(options_->ref_image_ids[1], m.p2_id));
    track.AddElement(TrackElement(options_->ref_image_ids[2], m.p3_id));
    point3D_t pid =
        reconstruction->AddPoint3D(points3D_ref[i], track, default_color);
    if (pid != kInvalidPoint3DId) {
      reconstruction->Point3D(pid).error =
          static_cast<float>(tri_errors_ref[i]);
    }
  }

  // -----------------------------------------------------------------------
  // 6. 迭代注册剩余图像
  // -----------------------------------------------------------------------
  std::vector<image_t> remaining_ids;
  for (const auto& p : images_) {
    image_t id = p.first;
    if (id != options_->ref_image_ids[0] && id != options_->ref_image_ids[1] &&
        id != options_->ref_image_ids[2]) {
      remaining_ids.push_back(id);
    }
  }

  // 建立 point3D_id 查找表
  std::map<std::pair<image_t, point2D_t>, point3D_t> point3d_for_obs;
  for (point3D_t pid : reconstruction->Point3DIds()) {
    for (const auto& elem : reconstruction->Point3D(pid).track.Elements()) {
      point3d_for_obs[{elem.image_id, elem.point2D_idx}] = pid;
    }
  }

  // 缓存已注册图像的关键点和高度
  std::unordered_map<image_t, std::pair<FeatureKeypoints, double>>
      reg_image_data;
  for (const auto& kv : image_cameras_) {
    image_t reg_id = kv.first;
    FeatureKeypoints kp = database_.ReadKeypoints(reg_id);
    const Image& reg_img = images_.at(reg_id);
    const Camera& reg_cam = cameras_.at(reg_img.CameraId());
    reg_image_data[reg_id] = {kp, reg_cam.height};
  }

  int global_ba_interval = 5;  // 每注册5张图像执行一次全局BA
  int image_count = 0;

  for (image_t new_id : remaining_ids) {
    LOG(INFO) << "Registering image " << new_id;

    // 收集2D-3D对应
    std::vector<Eigen::Vector2d> pts2D_pnp;
    std::vector<Eigen::Vector3d> pts3D_pnp;
    std::vector<point3D_t> pt_ids;
    std::vector<std::pair<image_t, point2D_t>> corr_sources;

    for (const auto& reg_kv : image_cameras_) {
      image_t reg_id = reg_kv.first;
      FeatureMatches matches_ij = database_.ReadMatches(reg_id, new_id);
      for (const auto& m : matches_ij) {
        auto it = point3d_for_obs.find({reg_id, m.point2D_idx1});
        if (it == point3d_for_obs.end()) continue;
        point3D_t pid = it->second;
        const Point3D& p3d = reconstruction->Point3D(pid);
        FeatureKeypoints kp_new = database_.ReadKeypoints(new_id);
        if (m.point2D_idx2 >= kp_new.size()) continue;
        const Image& img_new = images_.at(new_id);
        const Camera& cam_new = cameras_.at(img_new.CameraId());
        double height = cam_new.height;
        Eigen::Vector2d pt(kp_new[m.point2D_idx2].x,
                           height - kp_new[m.point2D_idx2].y);
        pts2D_pnp.push_back(pt);
        pts3D_pnp.push_back(p3d.xyz);
        pt_ids.push_back(pid);
        corr_sources.emplace_back(reg_id, m.point2D_idx1);
      }
    }

    if (pts2D_pnp.size() < 10) {
      LOG(WARNING) << "Too few correspondences for image " << new_id << " ("
                   << pts2D_pnp.size() << "), skipping";
      continue;
    }

    // 多次 RANSAC 求解新相机
    AffineCameraMatrix cam_new;
    Eigen::Matrix<double, 3, 4> best_cam_mat;
    std::vector<char> best_inliers;
    int best_inlier_cnt = 0;
    double ransac_thresh =
        options_->sparse_point_cloud_options.max_reproj_error * 1.5;

    std::mt19937 rng(
        std::chrono::steady_clock::now().time_since_epoch().count());
    for (int attempt = 0; attempt < 3; ++attempt) {
      Eigen::Matrix<double, 3, 4> cam_mat;
      std::vector<char> inliers;
      if (!SolveAffineCameraMatrixRANSAC(
              pts2D_pnp, pts3D_pnp, &cam_mat, &inliers, ransac_thresh, 1000))
        continue;
      int cnt = std::count(inliers.begin(), inliers.end(), 1);
      if (cnt > best_inlier_cnt) {
        best_inlier_cnt = cnt;
        best_cam_mat = cam_mat;
        best_inliers = inliers;
      }
    }

    if (best_inlier_cnt < 10) {
      LOG(WARNING) << "RANSAC failed for image " << new_id;
      continue;
    }

    cam_new.mat = best_cam_mat;

    // 局部BA优化相机 (仅相机)
    std::vector<Eigen::Vector2d> inlier2D;
    std::vector<Eigen::Vector3d> inlier3D;
    for (size_t i = 0; i < pts2D_pnp.size(); ++i) {
      if (best_inliers[i]) {
        inlier2D.push_back(pts2D_pnp[i]);
        inlier3D.push_back(pts3D_pnp[i]);
      }
    }
    if (inlier2D.size() >= 10) {
      RefineCameraLocally(cam_new, inlier2D, inlier3D);
    }

    image_cameras_[new_id] = cam_new;

    // 添加内点观测到已有点云
    for (size_t i = 0; i < pts2D_pnp.size(); ++i) {
      if (!best_inliers[i]) continue;
      point3D_t pid = pt_ids[i];
      image_t reg_id = corr_sources[i].first;
      point2D_t reg_pt_id = corr_sources[i].second;
      FeatureMatches matches_ij = database_.ReadMatches(reg_id, new_id);
      point2D_t new_pt_id = kInvalidPoint2DIdx;
      for (const auto& m : matches_ij) {
        if (m.point2D_idx1 == reg_pt_id) {
          new_pt_id = m.point2D_idx2;
          break;
        }
      }
      if (new_pt_id == kInvalidPoint2DIdx) continue;
      reconstruction->Point3D(pid).track.AddElement(
          TrackElement(new_id, new_pt_id));
      reconstruction->Image(new_id).Point2D(new_pt_id).point3D_id = pid;
      point3d_for_obs[{new_id, new_pt_id}] = pid;
    }

    // 三角化新点 (该图像与任意已注册图像之间的匹配)
    FeatureKeypoints kp_new = database_.ReadKeypoints(new_id);
    const Image& img_new = images_.at(new_id);
    const Camera& cam_new_info = cameras_.at(img_new.CameraId());
    double height_new = cam_new_info.height;

    std::unordered_map<image_t, std::unordered_map<point2D_t, point2D_t>>
        new_to_reg_matches;
    for (const auto& reg_kv : image_cameras_) {
      image_t reg_id = reg_kv.first;
      if (reg_id == new_id) continue;
      FeatureMatches matches_ij = database_.ReadMatches(new_id, reg_id);
      for (const auto& m : matches_ij) {
        new_to_reg_matches[reg_id][m.point2D_idx1] = m.point2D_idx2;
      }
    }

    for (point2D_t new_pt_id = 0; new_pt_id < kp_new.size(); ++new_pt_id) {
      if (point3d_for_obs.find({new_id, new_pt_id}) != point3d_for_obs.end())
        continue;

      std::vector<std::tuple<image_t, point2D_t, Eigen::Vector2d>> observations;
      observations.emplace_back(
          new_id,
          new_pt_id,
          Eigen::Vector2d(kp_new[new_pt_id].x,
                          height_new - kp_new[new_pt_id].y));

      for (const auto& reg_kv : image_cameras_) {
        image_t reg_id = reg_kv.first;
        if (reg_id == new_id) continue;
        auto it_map = new_to_reg_matches.find(reg_id);
        if (it_map == new_to_reg_matches.end()) continue;
        auto it_pt = it_map->second.find(new_pt_id);
        if (it_pt == it_map->second.end()) continue;
        point2D_t reg_pt_id = it_pt->second;
        if (point3d_for_obs.find({reg_id, reg_pt_id}) != point3d_for_obs.end())
          continue;
        const auto& reg_data = reg_image_data[reg_id];
        const FeatureKeypoints& reg_kp = reg_data.first;
        double reg_height = reg_data.second;
        if (reg_pt_id >= reg_kp.size()) continue;
        observations.emplace_back(
            reg_id,
            reg_pt_id,
            Eigen::Vector2d(reg_kp[reg_pt_id].x,
                            reg_height - reg_kp[reg_pt_id].y));
      }

      if (observations.size() < 2) continue;

      std::vector<Eigen::Matrix3x4d> proj_mats;
      std::vector<Eigen::Vector2d> points2D;
      for (const auto& obs : observations) {
        image_t obs_img_id = std::get<0>(obs);
        proj_mats.push_back(image_cameras_[obs_img_id].mat);
        points2D.push_back(std::get<2>(obs));
      }

      Eigen::Vector4d point3D_h;
      TriangulateDLT(proj_mats, points2D, &point3D_h);
      Eigen::Vector3d point3D = point3D_h.hnormalized();
      if (!std::isfinite(point3D.norm())) continue;

      double reproj_error = 0.0;
      bool valid = true;
      for (size_t j = 0; j < proj_mats.size(); ++j) {
        Eigen::Vector3d proj_h = proj_mats[j] * point3D_h;
        if (proj_h.z() == 0) {
          valid = false;
          break;
        }
        Eigen::Vector2d proj = proj_h.hnormalized();
        reproj_error += (proj - points2D[j]).squaredNorm();
      }
      if (!valid) continue;
      reproj_error = std::sqrt(reproj_error / proj_mats.size());
      if (reproj_error > options_->sparse_point_cloud_options.max_reproj_error)
        continue;

      Eigen::Vector3ub point_color = default_color;
      Track track;
      for (const auto& obs : observations) {
        track.AddElement(TrackElement(std::get<0>(obs), std::get<1>(obs)));
      }
      point3D_t pid = reconstruction->AddPoint3D(point3D, track, point_color);
      if (pid != kInvalidPoint3DId) {
        reconstruction->Point3D(pid).error = static_cast<float>(reproj_error);
        for (const auto& obs : observations) {
          point3d_for_obs[{std::get<0>(obs), std::get<1>(obs)}] = pid;
        }
      }
    }

    // 对新注册图像执行局部BA (优化相机+点)
    {
      std::vector<Eigen::Vector2d> local_pts2D;
      std::vector<Eigen::Vector3d> local_pts3D;
      std::vector<point3D_t> local_point_ids;
      for (const auto& kv : point3d_for_obs) {
        if (kv.first.first == new_id) {
          point3D_t pid = kv.second;
          const Point3D& p3d = reconstruction->Point3D(pid);
          point2D_t pt2D_idx = kv.first.second;
          const Image& img = reconstruction->Image(new_id);
          if (pt2D_idx >= img.NumPoints2D()) continue;
          Eigen::Vector2d xy_raw = img.Point2D(pt2D_idx).xy;
          double height = reconstruction_->Camera(img.CameraId()).height;
          Eigen::Vector2d xy(xy_raw.x(), height - xy_raw.y());
          local_pts2D.push_back(xy);
          local_pts3D.push_back(p3d.xyz);
          local_point_ids.push_back(pid);
        }
      }
      if (local_pts2D.size() >= 10) {
        AffineCameraMatrix& cam_new_ref = image_cameras_[new_id];
        LocalBundleAdjustment(
            cam_new_ref, local_pts2D, local_pts3D, local_point_ids, true);
        // 更新 point3d_for_obs (因为可能有删除)
        point3d_for_obs.clear();
        for (point3D_t pid : reconstruction->Point3DIds()) {
          for (const auto& elem :
               reconstruction->Point3D(pid).track.Elements()) {
            point3d_for_obs[{elem.image_id, elem.point2D_idx}] = pid;
          }
        }
        LOG(INFO) << "Local BA for image " << new_id << " with "
                  << local_pts2D.size() << " points";
      }
    }

    // 更新缓存
    reg_image_data[new_id] = {kp_new, height_new};
    image_count++;

    // 定期全局BA
    if (image_count % global_ba_interval == 0) {
      LOG(INFO) << "Running intermediate global BA after registering "
                << image_count << " images";
      SparsePointCloudBuilderOptions temp_opts =
          options_->sparse_point_cloud_options;
      temp_opts.run_global_ba = true;
      temp_opts.filter_points = true;
      temp_opts.ba_max_num_iterations = 200;
      SparsePointCloudBuilder temp_builder(
          &temp_opts, reconstruction, image_cameras_);
      temp_builder.RunGlobalBundleAdjustment();
      temp_builder.FilterLowQualityPoints();
      // 重建 point3d_for_obs
      point3d_for_obs.clear();
      for (point3D_t pid : reconstruction->Point3DIds()) {
        for (const auto& elem : reconstruction->Point3D(pid).track.Elements()) {
          point3d_for_obs[{elem.image_id, elem.point2D_idx}] = pid;
        }
      }
    }

    LOG(INFO) << "Image " << new_id << " registered with " << pts2D_pnp.size()
              << " correspondences";
  }

  // -----------------------------------------------------------------------
  // 7. 最终稀疏重建 (包含全局BA和过滤)
  // -----------------------------------------------------------------------
  LOG(INFO) << "Final sparse point cloud building...";
  SparsePointCloudBuilder builder(
      &options_->sparse_point_cloud_options, reconstruction, image_cameras_);
  builder.Build();
  if (!output_path_.empty()) {
    ExportAffineCameras(colmap::JoinPaths(output_path_, "cameras"),
                        image_cameras_);

    ExportReprojectionErrorMaps(
        colmap::JoinPaths(output_path_, "error_maps"),
        image_cameras_,
        *reconstruction_,  // 传递 Reconstruction 对象本身
        images_,
        cameras_);
    ExportReprojectionErrorVectors(
        colmap::JoinPaths(output_path_, "error_vectors"));
  }

  // -----------------------------------------------------------------------
  // 8. 运行 MVS (如果启用)
  // -----------------------------------------------------------------------
  if (options_->mvs_options.run_mvs) {
    RunFullMVS();
  }
  LOG(INFO) << "Affine mapping pipeline finished successfully";
}  // Create directory (wrap COLMAP API)
inline void CreateDir(const std::string& path) {
  colmap::CreateDirIfNotExists(path);
}
// Main entry point for affine mapper
int RunAffineMapper(int argc, char** argv) {
  // Initialize options
  std::string input_path;
  std::string output_path;
  std::string image_list_path;
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddDefaultOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption("image_list_path", &image_list_path);
  // Add affine mapper options
  AffineMapperOptions affine_mapper_options;
  options.AddDefaultOption("affine_mapper.min_tri_angle",
                           &affine_mapper_options.min_tri_angle);
  options.AddDefaultOption("affine_mapper.grad_step",
                           &affine_mapper_options.grad_step);
  options.AddDefaultOption("affine_mapper.grad_eps",
                           &affine_mapper_options.grad_eps);
  options.AddDefaultOption("affine_mapper.grad_max_iter",
                           &affine_mapper_options.grad_max_iter);
  options.AddDefaultOption("affine_mapper.ignore_two_view_tracks",
                           &affine_mapper_options.ignore_two_view_tracks);
  // Handle ref_image_ids manually to avoid boost::lexical_cast issues with
  // vector
  std::string ref_image_ids_str;
  options.AddDefaultOption("affine_mapper.ref_image_ids", &ref_image_ids_str);
  // Add RANSAC options
  options.AddDefaultOption("affine_mapper.ransac.max_error",
                           &affine_mapper_options.ransac_options.max_error);
  options.AddDefaultOption("affine_mapper.ransac.confidence",
                           &affine_mapper_options.ransac_options.confidence);
  options.AddDefaultOption(
      "affine_mapper.ransac.min_inlier_ratio",
      &affine_mapper_options.ransac_options.min_inlier_ratio);
  options.AddDefaultOption(
      "affine_mapper.ransac.max_num_trials",
      &affine_mapper_options.ransac_options.max_num_trials);

  // Add sparse point cloud builder options
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.run_global_ba",
      &affine_mapper_options.sparse_point_cloud_options.run_global_ba);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.filter_points",
      &affine_mapper_options.sparse_point_cloud_options.filter_points);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.min_num_observations",
      &affine_mapper_options.sparse_point_cloud_options.min_num_observations);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.max_reproj_error",
      &affine_mapper_options.sparse_point_cloud_options.max_reproj_error);
  // Add bundle adjustment options
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.max_num_iterations",
      &affine_mapper_options.sparse_point_cloud_options.ba_options
           .solver_options.max_num_iterations);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.loss_function_scale",
      &affine_mapper_options.sparse_point_cloud_options.ba_loss_function_scale);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.max_num_iterations",
      &affine_mapper_options.sparse_point_cloud_options.ba_max_num_iterations);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.function_tolerance",
      &affine_mapper_options.sparse_point_cloud_options.ba_function_tolerance);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.gradient_tolerance",
      &affine_mapper_options.sparse_point_cloud_options.ba_gradient_tolerance);
  options.AddDefaultOption(
      "affine_mapper.sparse_point_cloud.ba.parameter_tolerance",
      &affine_mapper_options.sparse_point_cloud_options.ba_parameter_tolerance);

  // Parse command line arguments
  try {
    options.Parse(argc, argv);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to parse options: " << e.what();
    return EXIT_FAILURE;
  }
  // Parse ref_image_ids from string
  if (!ref_image_ids_str.empty()) {
    std::vector<std::string> id_strs;
    std::stringstream ss(ref_image_ids_str);
    std::string id_str;
    while (std::getline(ss, id_str, ',')) {
      id_strs.push_back(id_str);
    }
    for (const auto& id_str : id_strs) {
      try {
        const image_t img_id = static_cast<image_t>(std::stoi(id_str));
        affine_mapper_options.ref_image_ids.push_back(img_id);
      } catch (const std::invalid_argument& e) {
        LOG(ERROR) << "Invalid reference image ID string: " << id_str << " - "
                   << e.what();
        return EXIT_FAILURE;
      } catch (const std::out_of_range& e) {
        LOG(ERROR) << "Reference image ID out of range: " << id_str << " - "
                   << e.what();
        return EXIT_FAILURE;
      }
    }
  }
  // Validate options
  try {
    affine_mapper_options.Check();
  } catch (const std::exception& e) {
    LOG(ERROR) << "Invalid affine mapper options: " << e.what();
    return EXIT_FAILURE;
  }
  // Create output directory
  if (!ExistsDir(output_path)) {
    CreateDir(output_path);
    LOG(INFO) << "Created output directory: " << output_path;
  }
  // Initialize reconstruction manager
  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  if (!input_path.empty()) {
    if (!ExistsDir(input_path)) {
      LOG(ERROR) << "Input path does not exist: " << input_path;
      return EXIT_FAILURE;
    }
    reconstruction_manager->Read(input_path);
    LOG(INFO) << "Loaded existing reconstruction with "
              << reconstruction_manager->Size() << " reconstructions";
  }
  // Initialize mapper
  AffineIncrementalPipeline mapper(&affine_mapper_options,
                                   *options.image_path,
                                   *options.database_path,
                                   reconstruction_manager,
                                   output_path);
  // Register reconstruction save callback
  size_t prev_num_reconstructions = reconstruction_manager->Size();
  if (input_path.empty()) {
    mapper.AddCallback("LAST_IMAGE_REG_CALLBACK", [&]() {
      if (reconstruction_manager->Size() > prev_num_reconstructions) {
        const std::string recon_path =
            JoinPaths(output_path, std::to_string(prev_num_reconstructions));
        CreateDirIfNotExists(recon_path);
        reconstruction_manager->Get(prev_num_reconstructions)
            ->Write(recon_path);
        // options.Write(JoinPaths(recon_path, "project.ini"));
        std::ofstream ini_file(JoinPaths(recon_path, "project.ini"));
        if (ini_file.is_open()) {
          ini_file << "database_path = " << *options.database_path << std::endl;
          ini_file << "image_path = " << *options.image_path << std::endl;
          ini_file << "input_path = " << input_path << std::endl;
          ini_file << "output_path = " << output_path << std::endl;
          ini_file << "[affine_mapper]" << std::endl;
          ini_file << "min_tri_angle = " << affine_mapper_options.min_tri_angle
                   << std::endl;
          ini_file << "grad_step = " << affine_mapper_options.grad_step
                   << std::endl;
          ini_file << "grad_eps = " << affine_mapper_options.grad_eps
                   << std::endl;
          ini_file << "grad_max_iter = " << affine_mapper_options.grad_max_iter
                   << std::endl;
          ini_file << "ignore_two_view_tracks = " << std::boolalpha
                   << affine_mapper_options.ignore_two_view_tracks << std::endl;
          ini_file << "ref_image_ids = ";
          for (size_t i = 0; i < affine_mapper_options.ref_image_ids.size();
               ++i) {
            ini_file << affine_mapper_options.ref_image_ids[i];
            if (i != affine_mapper_options.ref_image_ids.size() - 1) {
              ini_file << ",";
            }
          }
          ini_file << std::endl;
          ini_file << "[affine_mapper.ransac]" << std::endl;
          ini_file << "max_error = "
                   << affine_mapper_options.ransac_options.max_error
                   << std::endl;
          ini_file << "confidence = "
                   << affine_mapper_options.ransac_options.confidence
                   << std::endl;
          ini_file << "min_inlier_ratio = "
                   << affine_mapper_options.ransac_options.min_inlier_ratio
                   << std::endl;
          ini_file << "max_num_trials = "
                   << affine_mapper_options.ransac_options.max_num_trials
                   << std::endl;

          ini_file << "[affine_mapper.sparse_point_cloud]" << std::endl;
          ini_file
              << "run_global_ba = " << std::boolalpha
              << affine_mapper_options.sparse_point_cloud_options.run_global_ba
              << std::endl;
          ini_file
              << "filter_points = " << std::boolalpha
              << affine_mapper_options.sparse_point_cloud_options.filter_points
              << std::endl;
          ini_file << "min_num_observations = "
                   << affine_mapper_options.sparse_point_cloud_options
                          .min_num_observations
                   << std::endl;
          ini_file << "max_reproj_error = "
                   << affine_mapper_options.sparse_point_cloud_options
                          .max_reproj_error
                   << std::endl;

          ini_file << "[affine_mapper.sparse_point_cloud.ba]" << std::endl;
          ini_file << "max_num_iterations = "
                   << affine_mapper_options.sparse_point_cloud_options
                          .ba_options.solver_options.max_num_iterations
                   << std::endl;
          ini_file << "loss_function_scale = "
                   << affine_mapper_options.sparse_point_cloud_options
                          .ba_options.loss_function_scale
                   << std::endl;

          ini_file.close();
          LOG(INFO) << "Saved reconstruction to " << recon_path;
        }
        prev_num_reconstructions = reconstruction_manager->Size();
      }
    });
  }
  affine_mapper_options.mvs_options.output_ply_path = output_path + "/mvs.ply";
  // Run mapper
  LOG(INFO) << "Starting affine mapper pipeline";
  mapper.Run();
  // Check reconstruction result
  if (reconstruction_manager->Size() == 0) {
    LOG(ERROR) << "Failed to create affine sparse model";
    return EXIT_FAILURE;
  }
  // Save PLY point cloud
  const auto& reconstruction = reconstruction_manager->Get(0);
  const std::string ply_path = output_path + "/points.ply";
  std::vector<colmap::PlyPoint> ply_points = reconstruction->ConvertToPLY();
  colmap::WriteBinaryPlyPoints(ply_path, ply_points);
  LOG(INFO) << "Saved PLY point cloud to: " << ply_path;
  LOG(INFO) << "Affine mapper finished successfully";
  return EXIT_SUCCESS;
}
// Add the following content to affine_mapper.cpp (before ProcessReferenceImage)

bool AffineIncrementalPipeline::InitRandomStates(int width, int height) {
  if (d_rand_states_) cudaFree(d_rand_states_);
  size_t num_pixels = width * height;
  curandState* dev_states = nullptr;
  cudaError_t err = cudaMalloc(&dev_states, num_pixels * sizeof(curandState));
  if (err != cudaSuccess) {
    LOG(ERROR) << "Failed to allocate random states: "
               << cudaGetErrorString(err);
    return false;
  }
  d_rand_states_ = dev_states;

  unsigned long seed = static_cast<unsigned long>(time(nullptr));
  runInitRandomStatesKernel(dev_states, width, height, seed);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    LOG(ERROR) << "Failed to init random states: " << cudaGetErrorString(err);
    return false;
  }
  return true;
}

void AffineIncrementalPipeline::FreeGPUMemory() {
  if (d_rand_states_) {
    cudaFree(d_rand_states_);
    d_rand_states_ = nullptr;
  }
  if (d_pixel_states_) {
    cudaFree(d_pixel_states_);
    d_pixel_states_ = nullptr;
  }
}


void AffineIncrementalPipeline::RunMVS() {
  if (!options_->mvs_options.run_mvs) {
    LOG(INFO) << "MVS disabled";
    return;
  }
  LOG(INFO) << "Starting MVS using affine homography (GPU accelerated)";

  int runtimeVersion, driverVersion;
  cudaRuntimeGetVersion(&runtimeVersion);
  cudaDriverGetVersion(&driverVersion);
  LOG(INFO) << "CUDA Runtime version: " << runtimeVersion / 1000 << "."
            << (runtimeVersion % 1000) / 10;
  LOG(INFO) << "CUDA Driver version: " << driverVersion / 1000 << "."
            << (driverVersion % 1000) / 10;

  // --- Check CUDA device ---
  int deviceCount = 0;
  cudaError_t err = cudaGetDeviceCount(&deviceCount);
  if (err != cudaSuccess) {
    LOG(ERROR) << "cudaGetDeviceCount failed with code: "
               << static_cast<int>(err);
    if (err == cudaErrorInsufficientDriver) {
      LOG(ERROR) << "  -> CUDA driver is too old or not installed.";
    } else if (err == cudaErrorNoDevice) {
      LOG(ERROR) << "  -> No CUDA-capable device detected.";
    } else if (err == cudaErrorNotSupported) {
      LOG(ERROR) << "  -> Operation not supported (possibly GPU too old or "
                    "driver issue).";
    }
    return;
  }
  if (deviceCount == 0) {
    LOG(ERROR) << "No CUDA-capable device found!";
    return;
  }

  cudaDeviceProp prop;
  err = cudaGetDeviceProperties(&prop, 0);
  if (err != cudaSuccess) {
    LOG(ERROR) << "cudaGetDeviceProperties failed with code: "
               << static_cast<int>(err);
    return;
  }
  LOG(INFO) << "Using GPU: " << prop.name << " (Compute Capability "
            << prop.major << "." << prop.minor << ")";

  // Select reference view (first reference image)
  const image_t ref_id = options_->ref_image_ids[0];
  if (image_cameras_.find(ref_id) == image_cameras_.end()) {
    LOG(ERROR) << "Reference image " << ref_id << " not found in camera list";
    return;
  }

  // Get reference view parameters
  const AffineCameraMatrix& ref_cam = image_cameras_[ref_id];
  const Image& ref_img = images_.at(ref_id);
  const Camera& ref_cam_info = cameras_.at(ref_img.CameraId());
  const int width = static_cast<int>(ref_cam_info.width);
  const int height = static_cast<int>(ref_cam_info.height);

  // Load reference image to bitmap if not cached yet
  auto it = image_bitmaps_.find(ref_id);
  if (it == image_bitmaps_.end()) {
    std::string path = JoinPaths(image_path_, ref_img.Name());
    Bitmap bitmap;
    if (!bitmap.Read(path)) {
      LOG(ERROR) << "Failed to read reference image: " << path;
      return;
    }
    it = image_bitmaps_.emplace(ref_id, std::move(bitmap)).first;
  }
  const Bitmap& ref_bitmap = it->second;

  // --- Compute depth range based on sparse point cloud ---
  Eigen::Matrix<double, 2, 3> A1 = ref_cam.mat.block<2, 3>(0, 0);
  Eigen::Vector2d b1 = ref_cam.mat.block<2, 1>(0, 3);
  Eigen::Matrix<double, 3, 2> A1_pinv =
      A1.completeOrthogonalDecomposition().pseudoInverse();
  Eigen::JacobiSVD<Eigen::Matrix<double, 2, 3>> svd_A1(A1, Eigen::ComputeFullV);
  Eigen::Vector3d r1 = svd_A1.matrixV().col(2);  // Ray direction

  std::vector<double> sparse_depths;
  for (const auto point3D_id : reconstruction_->Point3DIds()) {
    const Point3D& p3d = reconstruction_->Point3D(point3D_id);
    Eigen::Vector3d X = p3d.xyz;
    double d = X.dot(r1);  // Simplified depth
    sparse_depths.push_back(d);
  }

  double depth_min, depth_max;
  if (sparse_depths.empty()) {
    LOG(WARNING) << "No sparse points, using default depth range 1-100";
    depth_min = 1.0;
    depth_max = 100.0;
  } else {
    std::sort(sparse_depths.begin(), sparse_depths.end());
    double median = sparse_depths[sparse_depths.size() / 2];
    depth_min = median * options_->mvs_options.depth_min_ratio;
    depth_max = median * options_->mvs_options.depth_max_ratio;
    LOG(INFO) << "Depth range: [" << depth_min << ", " << depth_max << "]";
  }

  // --- Generate depth samples ---
  int num_depths = options_->mvs_options.num_depth_planes;
  std::vector<float> depths_f(num_depths);
  for (int i = 0; i < num_depths; ++i) {
    depths_f[i] = static_cast<float>(depth_min + (depth_max - depth_min) * i /
                                                     (num_depths - 1));
  }

  // --- Prepare source view list ---
  std::vector<image_t> src_ids;
  for (const auto& pair : image_cameras_) {
    if (pair.first != ref_id) src_ids.push_back(pair.first);
  }
  LOG(INFO) << "Using " << src_ids.size() << " source images";

  // Precompute homography parameters for each source view
  struct SrcDataHost {
    image_t id;
    Eigen::Matrix2d H_A;
    Eigen::Vector2d k;
    Eigen::Vector2d b;
    const Bitmap* bitmap;
    int width;
    int height;
  };
  std::vector<SrcDataHost> src_host_data;
  for (image_t src_id : src_ids) {
    const AffineCameraMatrix& src_cam = image_cameras_[src_id];
    Eigen::Matrix<double, 2, 3> Ai = src_cam.mat.block<2, 3>(0, 0);
    Eigen::Vector2d bi = src_cam.mat.block<2, 1>(0, 3);

    SrcDataHost data;
    data.id = src_id;
    data.H_A = Ai * A1_pinv;      // 2x2
    data.k = Ai * r1;             // 2x1
    data.b = bi - data.H_A * b1;  // 2x1

    const Image& src_img = images_.at(src_id);
    const Camera& src_cam_info = cameras_.at(src_img.CameraId());
    data.width = static_cast<int>(src_cam_info.width);
    data.height = static_cast<int>(src_cam_info.height);

    auto it_src = image_bitmaps_.find(src_id);
    if (it_src == image_bitmaps_.end()) {
      std::string path = JoinPaths(image_path_, src_img.Name());
      Bitmap bitmap;
      if (!bitmap.Read(path)) {
        LOG(ERROR) << "Failed to read source image: " << path;
        continue;
      }
      it_src = image_bitmaps_.emplace(src_id, std::move(bitmap)).first;
    }
    data.bitmap = &(it_src->second);
    src_host_data.push_back(data);
  }

  if (src_host_data.empty()) {
    LOG(ERROR) << "No valid source images";
    return;
  }

  // --- Upload data to GPU ---
  // Reference image
  std::vector<uchar3> ref_host(width * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      BitmapColor<uint8_t> col;
      ref_bitmap.GetPixel(x, y, &col);
      ref_host[y * width + x] = make_uchar3(col.r, col.g, col.b);
    }
  }
  uchar3* d_ref_img = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ref_img, ref_host.size() * sizeof(uchar3)),
             "cudaMalloc d_ref_img");
  CUDA_CHECK(cudaMemcpy(d_ref_img,
                        ref_host.data(),
                        ref_host.size() * sizeof(uchar3),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy d_ref_img");

  // Source images and parameters
  std::vector<SrcParams> src_params_host;
  std::vector<uchar3*> d_src_imgs;
  for (const auto& src : src_host_data) {
    SrcParams sp;
    sp.H_A[0][0] = static_cast<float>(src.H_A(0, 0));
    sp.H_A[0][1] = static_cast<float>(src.H_A(0, 1));
    sp.H_A[1][0] = static_cast<float>(src.H_A(1, 0));
    sp.H_A[1][1] = static_cast<float>(src.H_A(1, 1));
    sp.k[0] = static_cast<float>(src.k.x());
    sp.k[1] = static_cast<float>(src.k.y());
    sp.b[0] = static_cast<float>(src.b.x());
    sp.b[1] = static_cast<float>(src.b.y());
    sp.width = src.width;
    sp.height = src.height;

    // Upload source images
    std::vector<uchar3> src_host(sp.width * sp.height);
    for (int y = 0; y < sp.height; ++y) {
      for (int x = 0; x < sp.width; ++x) {
        BitmapColor<uint8_t> col;
        src.bitmap->GetPixel(x, y, &col);
        src_host[y * sp.width + x] = make_uchar3(col.r, col.g, col.b);
      }
    }
    uchar3* d_src_img = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src_img, src_host.size() * sizeof(uchar3)),
               "cudaMalloc d_src_img");
    CUDA_CHECK(cudaMemcpy(d_src_img,
                          src_host.data(),
                          src_host.size() * sizeof(uchar3),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy d_src_img");
    sp.img_data = d_src_img;
    d_src_imgs.push_back(d_src_img);
    src_params_host.push_back(sp);
  }

  SrcParams* d_src_params = nullptr;
  CUDA_CHECK(
      cudaMalloc(&d_src_params, src_params_host.size() * sizeof(SrcParams)),
      "cudaMalloc d_src_params");
  CUDA_CHECK(cudaMemcpy(d_src_params,
                        src_params_host.data(),
                        src_params_host.size() * sizeof(SrcParams),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy d_src_params");

  // Depth array
  float* d_depths = nullptr;
  CUDA_CHECK(cudaMalloc(&d_depths, depths_f.size() * sizeof(float)),
             "cudaMalloc d_depths");
  CUDA_CHECK(cudaMemcpy(d_depths,
                        depths_f.data(),
                        depths_f.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy d_depths");

  // Output buffer
  float* d_depth_map = nullptr;
  float* d_cost_map = nullptr;
  CUDA_CHECK(cudaMalloc(&d_depth_map, width * height * sizeof(float)),
             "cudaMalloc d_depth_map");
  CUDA_CHECK(cudaMalloc(&d_cost_map, width * height * sizeof(float)),
             "cudaMalloc d_cost_map");

  // --- Launch CUDA kernel ---
  runMVSCuda(d_ref_img,
             width,
             height,
             d_src_params,
             static_cast<int>(src_params_host.size()),
             d_depths,
             static_cast<int>(depths_f.size()),
             static_cast<float>(depth_min),
             static_cast<float>(depth_max),
             static_cast<float>(options_->mvs_options.cost_threshold),
             d_depth_map,
             d_cost_map);

  // Check if kernel launch succeeded
  CUDA_CHECK(cudaGetLastError(), "cudaGetLastError after kernel launch");
  // Wait for kernel to finish and check for errors
  CUDA_CHECK(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  // --- Download results ---
  std::vector<float> depth_map_host(width * height);
  std::vector<float> cost_map_host(width * height);
  CUDA_CHECK(cudaMemcpy(depth_map_host.data(),
                        d_depth_map,
                        width * height * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy depth_map_host");
  CUDA_CHECK(cudaMemcpy(cost_map_host.data(),
                        d_cost_map,
                        width * height * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy cost_map_host");

  // --- Count valid depth pixels ---
  int valid_count = 0;
  for (float d : depth_map_host)
    if (d > 0) valid_count++;
  LOG(INFO) << "Valid depth pixels: " << valid_count << "/" << width * height;

  float min_cost = 1e9f, max_cost = 0.0f, sum_cost = 0.0f;
  int num_cost = 0;
  for (float c : cost_map_host) {
    if (c < 1e8f) {
      if (c < min_cost) min_cost = c;
      if (c > max_cost) max_cost = c;
      sum_cost += c;
      num_cost++;
    }
  }
  if (num_cost > 0) {
    LOG(INFO) << "Cost: min=" << min_cost << ", max=" << max_cost
              << ", avg=" << (sum_cost / num_cost);
  } else {
    LOG(INFO) << "No valid cost entries";
  }

  // --- Clean up GPU memory ---
  CUDA_CHECK(cudaFree(d_ref_img), "cudaFree d_ref_img");
  for (auto ptr : d_src_imgs) CUDA_CHECK(cudaFree(ptr), "cudaFree d_src_img");
  CUDA_CHECK(cudaFree(d_src_params), "cudaFree d_src_params");
  CUDA_CHECK(cudaFree(d_depths), "cudaFree d_depths");
  CUDA_CHECK(cudaFree(d_depth_map), "cudaFree d_depth_map");
  CUDA_CHECK(cudaFree(d_cost_map), "cudaFree d_cost_map");

  // --- Convert depth map to point cloud ---
  std::vector<Eigen::Vector3d> points;
  std::vector<Eigen::Vector3ub> colors;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float d = depth_map_host[y * width + x];
      if (d <= 0.0f) continue;

      Eigen::Vector2d u1(x, height - y - 1);
      Eigen::Vector3d X = A1_pinv * (u1 - b1) + static_cast<double>(d) * r1;

      int ref_orig_x = x;
      int ref_orig_y = y;
      Eigen::Vector3ub color;
      if (!GetImageColor(
              ref_id, Eigen::Vector2d(ref_orig_x, ref_orig_y), &color)) {
        color = Eigen::Vector3ub(255, 255, 255);
      }

      points.push_back(X);
      colors.push_back(color);
    }
  }

  // Save to PLY file
  std::vector<PlyPoint> ply_points;
  for (size_t i = 0; i < points.size(); ++i) {
    PlyPoint ply;
    ply.x = points[i].x();
    ply.y = points[i].y();
    ply.z = points[i].z();
    ply.r = colors[i][0];
    ply.g = colors[i][1];
    ply.b = colors[i][2];
    ply_points.push_back(ply);
  }
  WriteBinaryPlyPoints(options_->mvs_options.output_ply_path, ply_points);
  LOG(INFO) << "MVS completed, saved " << points.size() << " points to "
            << options_->mvs_options.output_ply_path;
}

// ADDED: Geometric consistency filtering function
void AffineIncrementalPipeline::FilterPointsByGeometricConsistency(
    std::vector<Eigen::Vector3d>& points,
    std::vector<Eigen::Vector3ub>& colors,
    const std::unordered_map<image_t, AffineCameraMatrix>& cameras,
    const std::unordered_map<image_t, std::vector<float>>& depth_maps,
    const std::unordered_map<image_t, std::pair<int, int>>& image_sizes,
    float max_depth_diff_ratio,
    int min_consistent_views) {
  if (points.empty()) return;
  const size_t N = points.size();
  std::vector<bool> keep(N, false);

  // Precompute ray directions for each view (for depth calculation)
  std::unordered_map<image_t, Eigen::Vector3d> ray_dirs;
  for (const auto& kv : cameras) {
    image_t img_id = kv.first;
    const AffineCameraMatrix& cam = kv.second;
    Eigen::Matrix<double, 2, 3> A = cam.mat.block<2, 3>(0, 0);
    Eigen::JacobiSVD<Eigen::Matrix<double, 2, 3>> svd(A, Eigen::ComputeFullV);
    ray_dirs[img_id] = svd.matrixV().col(2);  // Ray direction
  }

#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
    const Eigen::Vector3d& X = points[i];
    int consistent = 0;
    for (const auto& kv : cameras) {
      image_t img_id = kv.first;
      const AffineCameraMatrix& cam = kv.second;
      // Project to this view
      Eigen::Vector3d proj_h = cam.mat * X.homogeneous();
      if (proj_h.z() == 0) continue;
      Eigen::Vector2d proj = proj_h.hnormalized();
      int u = static_cast<int>(std::round(proj.x()));
      int v = static_cast<int>(std::round(proj.y()));
      auto it_size = image_sizes.find(img_id);
      if (it_size == image_sizes.end()) continue;
      int w = it_size->second.first;
      int h = it_size->second.second;
      if (u < 0 || u >= w || v < 0 || v >= h) continue;

      auto it_depth = depth_maps.find(img_id);
      if (it_depth == depth_maps.end()) continue;
      const std::vector<float>& depth_map = it_depth->second;
      int idx = v * w + u;
      float d_img = depth_map[idx];
      // MODIFIED: Use special invalid value check, original was d_img <= 0.0f
      if (d_img < -1e8f)
        continue;  // Values less than -1e8 are considered invalid (since
                   // INVALID_DEPTH = -1e9)

      // Compute depth of X in this view
      auto it_ray = ray_dirs.find(img_id);
      if (it_ray == ray_dirs.end()) continue;
      double d_X = X.dot(it_ray->second);
      if (d_X <= 0.0) continue;

      float diff_ratio = std::abs(d_X - d_img) / static_cast<float>(d_X);
      if (diff_ratio <= max_depth_diff_ratio) {
        consistent++;
      }
    }
    if (consistent >= min_consistent_views) {
      keep[i] = true;
    }
  }

  // Compress results
  std::vector<Eigen::Vector3d> filtered_points;
  std::vector<Eigen::Vector3ub> filtered_colors;
  filtered_points.reserve(N);
  filtered_colors.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    if (keep[i]) {
      filtered_points.push_back(points[i]);
      filtered_colors.push_back(colors[i]);
    }
  }
  points.swap(filtered_points);
  colors.swap(filtered_colors);
  LOG(INFO) << "Geometric consistency filter: kept " << points.size() << " / "
            << N << " points";
}
bool AffineIncrementalPipeline::ProcessReferenceImage(
    image_t ref_id,
    const std::vector<image_t>& src_ids,
    std::vector<Eigen::Vector3d>& out_points,
    std::vector<Eigen::Vector3ub>& out_colors,
    std::vector<float>& out_depth_map) {
  // 1. 获取参考图像参数
  if (image_cameras_.find(ref_id) == image_cameras_.end()) {
    LOG(ERROR) << "Reference image " << ref_id << " has no camera matrix";
    return false;
  }
  const AffineCameraMatrix& ref_cam = image_cameras_[ref_id];
  const Image& ref_img = images_.at(ref_id);
  const Camera& ref_cam_info = cameras_.at(ref_img.CameraId());
  const int width = static_cast<int>(ref_cam_info.width);
  const int height = static_cast<int>(ref_cam_info.height);

  // 2. 加载参考图像
  auto it = image_bitmaps_.find(ref_id);
  if (it == image_bitmaps_.end()) {
    std::string path = JoinPaths(image_path_, ref_img.Name());
    Bitmap bitmap;
    if (!bitmap.Read(path)) {
      LOG(ERROR) << "Failed to read reference image: " << path;
      return false;
    }
    it = image_bitmaps_.emplace(ref_id, std::move(bitmap)).first;
  }
  const Bitmap& ref_bitmap = it->second;

  // 3. 计算投影几何参数
  Eigen::Matrix<double, 2, 3> A1 = ref_cam.mat.block<2, 3>(0, 0);
  Eigen::Vector2d b1 = ref_cam.mat.block<2, 1>(0, 3);
  Eigen::Matrix<double, 3, 2> A1_pinv =
      A1.completeOrthogonalDecomposition().pseudoInverse();
  Eigen::JacobiSVD<Eigen::Matrix<double, 2, 3>> svd_A1(A1, Eigen::ComputeFullV);
  Eigen::Vector3d r1 = svd_A1.matrixV().col(2);
  r1.normalize();

  // 4. 深度范围估计（基于稀疏点云，但不再生成掩码）
  double depth_min = -100.0, depth_max = 100.0;
  std::vector<double> sparse_depths;
  for (const auto point3D_id : reconstruction_->Point3DIds()) {
    const Point3D& p3d = reconstruction_->Point3D(point3D_id);
    double d = (p3d.xyz - A1_pinv * (Eigen::Vector2d(0, 0) - b1)).dot(r1);
    sparse_depths.push_back(d);
  }
  if (!sparse_depths.empty()) {
    std::sort(sparse_depths.begin(), sparse_depths.end());
    size_t n = sparse_depths.size();
    double d_min = sparse_depths[static_cast<size_t>(n * 0.05)];
    double d_max = sparse_depths[static_cast<size_t>(n * 0.95)];
    double margin = (d_max - d_min) * 0.5;
    depth_min = d_min - margin;
    depth_max = d_max + margin;
    LOG(INFO) << "Depth range for ref " << ref_id << ": [" << depth_min << ", "
              << depth_max << "]";
  } else {
    LOG(WARNING) << "No sparse points, using default depth range";
  }

  // 5. 准备源视图数据
  struct SrcDataHost {
    Eigen::Matrix2d H_A;
    Eigen::Vector2d k;
    Eigen::Vector2d b;
    const Bitmap* bitmap;
    int width, height;
    image_t id;
  };
  std::vector<SrcDataHost> src_host_data;
  for (image_t src_id : src_ids) {
    const AffineCameraMatrix& src_cam = image_cameras_[src_id];
    Eigen::Matrix<double, 2, 3> Ai = src_cam.mat.block<2, 3>(0, 0);
    Eigen::Vector2d bi = src_cam.mat.block<2, 1>(0, 3);

    SrcDataHost data;
    data.id = src_id;
    data.H_A = Ai * A1_pinv;
    data.k = Ai * r1;
    data.b = bi - data.H_A * b1;

    const Image& src_img = images_.at(src_id);
    const Camera& src_cam_info = cameras_.at(src_img.CameraId());
    data.width = static_cast<int>(src_cam_info.width);
    data.height = static_cast<int>(src_cam_info.height);

    auto it_src = image_bitmaps_.find(src_id);
    if (it_src == image_bitmaps_.end()) {
      std::string path = JoinPaths(image_path_, src_img.Name());
      Bitmap bitmap;
      if (!bitmap.Read(path)) {
        LOG(ERROR) << "Failed to read source image: " << path;
        continue;
      }
      it_src = image_bitmaps_.emplace(src_id, std::move(bitmap)).first;
    }
    data.bitmap = &(it_src->second);
    src_host_data.push_back(data);
  }

  if (src_host_data.empty()) {
    LOG(ERROR) << "No valid source images for ref " << ref_id;
    return false;
  }

  // 6. 上传数据到 GPU（与之前相同）
  std::vector<uchar3> ref_host(width * height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      BitmapColor<uint8_t> col;
      ref_bitmap.GetPixel(x, y, &col);
      ref_host[y * width + x] = make_uchar3(col.r, col.g, col.b);
    }
  uchar3* d_ref_img = nullptr;
  CUDA_CHECK_BOOL(cudaMalloc(&d_ref_img, ref_host.size() * sizeof(uchar3)),
                  "cudaMalloc d_ref_img");
  CUDA_CHECK_BOOL(cudaMemcpy(d_ref_img,
                             ref_host.data(),
                             ref_host.size() * sizeof(uchar3),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy d_ref_img");

  std::vector<SrcParams> src_params_host;
  std::vector<uchar3*> d_src_imgs;
  for (const auto& src : src_host_data) {
    SrcParams sp;
    sp.H_A[0][0] = static_cast<float>(src.H_A(0, 0));
    sp.H_A[0][1] = static_cast<float>(src.H_A(0, 1));
    sp.H_A[1][0] = static_cast<float>(src.H_A(1, 0));
    sp.H_A[1][1] = static_cast<float>(src.H_A(1, 1));
    sp.k[0] = static_cast<float>(src.k.x());
    sp.k[1] = static_cast<float>(src.k.y());
    sp.b[0] = static_cast<float>(src.b.x());
    sp.b[1] = static_cast<float>(src.b.y());
    sp.width = src.width;
    sp.height = src.height;

    std::vector<uchar3> src_host(sp.width * sp.height);
    for (int y = 0; y < sp.height; ++y)
      for (int x = 0; x < sp.width; ++x) {
        BitmapColor<uint8_t> col;
        src.bitmap->GetPixel(x, y, &col);
        src_host[y * sp.width + x] = make_uchar3(col.r, col.g, col.b);
      }
    uchar3* d_src_img = nullptr;
    CUDA_CHECK_BOOL(cudaMalloc(&d_src_img, src_host.size() * sizeof(uchar3)),
                    "cudaMalloc d_src_img");
    CUDA_CHECK_BOOL(cudaMemcpy(d_src_img,
                               src_host.data(),
                               src_host.size() * sizeof(uchar3),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy d_src_img");
    sp.img_data = d_src_img;
    d_src_imgs.push_back(d_src_img);
    src_params_host.push_back(sp);
  }

  int num_src = static_cast<int>(src_params_host.size());
  SrcParams* d_src_params = nullptr;
  CUDA_CHECK_BOOL(
      cudaMalloc(&d_src_params, src_params_host.size() * sizeof(SrcParams)),
      "cudaMalloc d_src_params");
  CUDA_CHECK_BOOL(cudaMemcpy(d_src_params,
                             src_params_host.data(),
                             src_params_host.size() * sizeof(SrcParams),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy d_src_params");

  int num_depths = options_->mvs_options.num_depth_planes;
  std::vector<float> depths_f(num_depths);
  for (int i = 0; i < num_depths; ++i)
    depths_f[i] = static_cast<float>(depth_min + (depth_max - depth_min) * i /
                                                     (num_depths - 1));
  float* d_depths = nullptr;
  CUDA_CHECK_BOOL(cudaMalloc(&d_depths, depths_f.size() * sizeof(float)),
                  "cudaMalloc d_depths");
  CUDA_CHECK_BOOL(cudaMemcpy(d_depths,
                             depths_f.data(),
                             depths_f.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy d_depths");

  float* d_depth_map = nullptr;
  float* d_cost_map = nullptr;
  CUDA_CHECK_BOOL(cudaMalloc(&d_depth_map, width * height * sizeof(float)),
                  "cudaMalloc d_depth_map");
  CUDA_CHECK_BOOL(cudaMalloc(&d_cost_map, width * height * sizeof(float)),
                  "cudaMalloc d_cost_map");

  // 7. 启动平面扫描内核
  runMVSCuda(d_ref_img,
             width,
             height,
             d_src_params,
             num_src,
             d_depths,
             num_depths,
             static_cast<float>(depth_min),
             static_cast<float>(depth_max),
             static_cast<float>(options_->mvs_options.cost_threshold),
             d_depth_map,
             d_cost_map);

  // 8. 下载结果
  std::vector<float> depth_map_host(width * height);
  std::vector<float> cost_map_host(width * height);
  CUDA_CHECK_BOOL(cudaMemcpy(depth_map_host.data(),
                             d_depth_map,
                             width * height * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy depth_map");
  CUDA_CHECK_BOOL(cudaMemcpy(cost_map_host.data(),
                             d_cost_map,
                             width * height * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy cost_map");

  // 9. 清理 GPU
  cudaFree(d_ref_img);
  for (auto ptr : d_src_imgs) cudaFree(ptr);
  cudaFree(d_src_params);
  cudaFree(d_depths);
  cudaFree(d_depth_map);
  cudaFree(d_cost_map);

  // 10. 后处理：代价过滤 + 左右一致性检查 + 小连通域去除
  const float INVALID_DEPTH = -1e9f;
  const float max_cost_threshold = 0.4f;
  const int min_component_size = 30;

  out_depth_map.resize(width * height);
  std::vector<bool> valid_pixel(width * height, false);

  // 代价过滤
  for (int i = 0; i < width * height; ++i) {
    float d = depth_map_host[i];
    float c = cost_map_host[i];
    if (d > -1e8f && c < max_cost_threshold) {
      valid_pixel[i] = true;
      out_depth_map[i] = d;
    } else {
      out_depth_map[i] = INVALID_DEPTH;
    }
  }

  // 左右一致性检查
  std::vector<bool> consistent_pixel(width * height, false);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int idx = y * width + x;
      if (!valid_pixel[idx]) continue;
      float d = out_depth_map[idx];
      Eigen::Vector2d u1(x, y);
      Eigen::Vector3d X = A1_pinv * (u1 - b1) + static_cast<double>(d) * r1;

      int support_views = 0;
      for (const auto& src : src_host_data) {
        const AffineCameraMatrix& src_cam = image_cameras_[src.id];
        Eigen::Vector3d proj_h = src_cam.mat * X.homogeneous();
        if (proj_h.z() == 0) continue;
        Eigen::Vector2d proj = proj_h.hnormalized();
        if (proj.x() >= 0 && proj.x() < src.width && proj.y() >= 0 &&
            proj.y() < src.height) {
          support_views++;
        }
      }
      if (support_views >= std::max(1, num_src / 2)) {
        consistent_pixel[idx] = true;
      }
    }
  }

  for (int i = 0; i < width * height; ++i) {
    valid_pixel[i] = valid_pixel[i] && consistent_pixel[i];
    if (!valid_pixel[i]) out_depth_map[i] = INVALID_DEPTH;
  }

  // 连通域滤波
  std::vector<bool> keep_pixel(width * height, false);
  {
    std::vector<bool> visited(width * height, false);
    const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        int idx = y * width + x;
        if (!valid_pixel[idx] || visited[idx]) continue;
        std::vector<int> comp;
        std::queue<std::pair<int, int>> q;
        q.push({x, y});
        visited[idx] = true;
        while (!q.empty()) {
          auto [cx, cy] = q.front();
          q.pop();
          comp.push_back(cy * width + cx);
          for (int k = 0; k < 8; ++k) {
            int nx = cx + dx8[k], ny = cy + dy8[k];
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            int nidx = ny * width + nx;
            if (valid_pixel[nidx] && !visited[nidx]) {
              visited[nidx] = true;
              q.push({nx, ny});
            }
          }
        }
        if (comp.size() >= min_component_size) {
          for (int idx : comp) keep_pixel[idx] = true;
        }
      }
    }
  }

  // 生成最终点云
  out_points.clear();
  out_colors.clear();
  std::vector<float> filtered_depth_map(width * height, INVALID_DEPTH);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int idx = y * width + x;
      if (keep_pixel[idx]) {
        float d = out_depth_map[idx];
        Eigen::Vector2d u1(x, y);
        Eigen::Vector3d X = A1_pinv * (u1 - b1) + static_cast<double>(d) * r1;
        Eigen::Vector3ub color;
        if (!GetImageColor(ref_id, Eigen::Vector2d(x, y), &color))
          color = Eigen::Vector3ub(255, 255, 255);
        out_points.push_back(X);
        out_colors.push_back(color);
        filtered_depth_map[idx] = d;
      }
    }
  }
  out_depth_map.swap(filtered_depth_map);

  LOG(INFO) << "Ref " << ref_id << " final points: " << out_points.size();
  return true;
}
void AffineIncrementalPipeline::RunFullMVS() {
  if (!options_->mvs_options.run_mvs) {
    LOG(INFO) << "MVS disabled";
    return;
  }
  LOG(INFO) << "Starting full MVS (plane sweep on each image)";

  std::vector<image_t> all_image_ids;
  for (const auto& pair : image_cameras_) {
    all_image_ids.push_back(pair.first);
  }
  LOG(INFO) << "Total images: " << all_image_ids.size();

  std::vector<Eigen::Vector3d> all_points;
  std::vector<Eigen::Vector3ub> all_colors;
  std::unordered_map<image_t, std::vector<float>> depth_maps;
  std::unordered_map<image_t, std::pair<int, int>> image_sizes;

  for (image_t ref_id : all_image_ids) {
    LOG(INFO) << "Processing reference image " << ref_id;

    std::vector<image_t> src_ids;
    for (image_t src_id : all_image_ids) {
      if (src_id != ref_id) src_ids.push_back(src_id);
    }

    std::vector<Eigen::Vector3d> ref_points;
    std::vector<Eigen::Vector3ub> ref_colors;
    std::vector<float> depth_map;

    if (!ProcessReferenceImage(
            ref_id, src_ids, ref_points, ref_colors, depth_map)) {
      LOG(WARNING) << "Failed to process ref image " << ref_id;
      continue;
    }

    const Image& img = images_.at(ref_id);
    const Camera& cam = cameras_.at(img.CameraId());
    image_sizes[ref_id] = {cam.width, cam.height};
    depth_maps[ref_id] = std::move(depth_map);

    LOG(INFO) << "Ref " << ref_id << " generated " << ref_points.size()
              << " points";
    all_points.insert(all_points.end(), ref_points.begin(), ref_points.end());
    all_colors.insert(all_colors.end(), ref_colors.begin(), ref_colors.end());
  }

  if (options_->mvs_options.geo_consistency_min_views > 0) {
    FilterPointsByGeometricConsistency(
        all_points,
        all_colors,
        image_cameras_,
        depth_maps,
        image_sizes,
        options_->mvs_options.geo_consistency_max_depth_diff,
        options_->mvs_options.geo_consistency_min_views);
  }
  if (options_->mvs_options.use_stat_filter) {
    FastStatisticalOutlierRemoval(
        all_points,
        all_colors,
        options_->mvs_options.stat_filter_radius,
        options_->mvs_options.stat_filter_min_neighbors);
  }
  if (!all_points.empty()) {
    VoxelFilter_(all_points, all_colors, 0.5, 2);
  }

  std::vector<PlyPoint> ply_points;
  ply_points.reserve(all_points.size());
  for (size_t i = 0; i < all_points.size(); ++i) {
    PlyPoint ply;
    ply.x = all_points[i].x();
    ply.y = all_points[i].y();
    ply.z = all_points[i].z();
    ply.r = all_colors[i][0];
    ply.g = all_colors[i][1];
    ply.b = all_colors[i][2];
    ply_points.push_back(ply);
  }

  std::string out_path = options_->mvs_options.output_ply_path;
  size_t dot = out_path.find_last_of('.');
  if (dot != std::string::npos) {
    out_path = out_path.substr(0, dot) + "_full" + out_path.substr(dot);
  } else {
    out_path += "_full.ply";
  }
  WriteBinaryPlyPoints(out_path, ply_points);
  LOG(INFO) << "Full MVS saved " << all_points.size() << " points to "
            << out_path;
}
bool AffineIncrementalPipeline::GrowSemiDensePoints(
    image_t ref_id,
    const std::vector<image_t>& src_ids,
    std::vector<Eigen::Vector3d>& out_points,
    std::vector<Eigen::Vector3ub>& out_colors) {
  // 1. 获取参考图像参数
  const AffineCameraMatrix& ref_cam = image_cameras_.at(ref_id);
  const Image& ref_img = images_.at(ref_id);
  const Camera& ref_cam_info = cameras_.at(ref_img.CameraId());
  const int width = ref_cam_info.width;
  const int height = ref_cam_info.height;

  // 加载参考图像位图
  auto it = image_bitmaps_.find(ref_id);
  if (it == image_bitmaps_.end()) {
    std::string path = JoinPaths(image_path_, ref_img.Name());
    Bitmap bitmap;
    if (!bitmap.Read(path)) {
      LOG(ERROR) << "Failed to read reference image: " << path;
      return false;
    }
    it = image_bitmaps_.emplace(ref_id, std::move(bitmap)).first;
  }
  const Bitmap& ref_bitmap = it->second;

  // 2. 计算参考视图的投影几何参数
  Eigen::Matrix<double, 2, 3> A1 = ref_cam.mat.block<2, 3>(0, 0);
  Eigen::Vector2d b1 = ref_cam.mat.block<2, 1>(0, 3);
  Eigen::Matrix<double, 3, 2> A1_pinv =
      A1.completeOrthogonalDecomposition().pseudoInverse();
  Eigen::JacobiSVD<Eigen::Matrix<double, 2, 3>> svd_A1(A1, Eigen::ComputeFullV);
  Eigen::Vector3d r1 = svd_A1.matrixV().col(2);  // 零空间方向（视线方向）

  // 3. 收集该参考图像中可见的稀疏3D点作为种子
  std::vector<point3D_t> visible_point_ids;
  for (const auto point3D_id : reconstruction_->Point3DIds()) {
    const Point3D& p3d = reconstruction_->Point3D(point3D_id);
    for (const auto& elem : p3d.track.Elements()) {
      if (elem.image_id == ref_id) {
        visible_point_ids.push_back(point3D_id);
        break;
      }
    }
  }
  LOG(INFO) << "Ref " << ref_id << " has " << visible_point_ids.size()
            << " seed points";

  // 4. 初始化种子结构，并计算每个种子在参考图像上的投影坐标和深度
  struct Seed {
    int x, y;
    float depth;
    Eigen::Vector3d X;
    Eigen::Vector3ub color;
  };
  std::vector<Seed> seeds;
  std::vector<bool> seed_mask(width * height, false);
  std::vector<float> depth_map(width * height, -1e9f);
  std::vector<Eigen::Vector3ub> color_map(width * height,
                                          Eigen::Vector3ub(0, 0, 0));

  for (point3D_t pid : visible_point_ids) {
    const Point3D& p3d = reconstruction_->Point3D(pid);
    Eigen::Vector3d X = p3d.xyz;
    Eigen::Vector3d proj_h = ref_cam.mat * X.homogeneous();
    if (proj_h.z() == 0) continue;
    Eigen::Vector2d proj = proj_h.hnormalized();
    int x = static_cast<int>(std::round(proj.x()));
    int y = static_cast<int>(std::round(proj.y()));
    if (x < 0 || x >= width || y < 0 || y >= height) continue;

    float d = static_cast<float>(X.dot(r1));
    int idx = y * width + x;
    if (seed_mask[idx]) continue;  // 多个点投影到同一像素，保留第一个
    seed_mask[idx] = true;
    depth_map[idx] = d;

    Eigen::Vector3ub color;
    if (!GetImageColor(ref_id, Eigen::Vector2d(x, y), &color)) {
      color = Eigen::Vector3ub(255, 255, 255);
    }
    color_map[idx] = color;
    seeds.push_back({x, y, d, X, color});
  }

  if (seeds.empty()) {
    LOG(WARNING) << "No valid seeds for image " << ref_id;
    return false;
  }

  // 5. 准备源视图数据（用于投影计算）
  struct SrcData {
    image_t id;
    Eigen::Matrix2d H_A;
    Eigen::Vector2d k;
    Eigen::Vector2d b;
    const Bitmap* bitmap;
    int width, height;
  };
  std::vector<SrcData> src_datas;
  for (image_t src_id : src_ids) {
    const AffineCameraMatrix& src_cam = image_cameras_.at(src_id);
    Eigen::Matrix<double, 2, 3> Ai = src_cam.mat.block<2, 3>(0, 0);
    Eigen::Vector2d bi = src_cam.mat.block<2, 1>(0, 3);

    SrcData data;
    data.id = src_id;
    data.H_A = Ai * A1_pinv;
    data.k = Ai * r1;
    data.b = bi - data.H_A * b1;

    const Image& src_img = images_.at(src_id);
    const Camera& src_cam_info = cameras_.at(src_img.CameraId());
    data.width = src_cam_info.width;
    data.height = src_cam_info.height;

    auto it_src = image_bitmaps_.find(src_id);
    if (it_src == image_bitmaps_.end()) {
      std::string path = JoinPaths(image_path_, src_img.Name());
      Bitmap bitmap;
      if (!bitmap.Read(path)) continue;
      it_src = image_bitmaps_.emplace(src_id, std::move(bitmap)).first;
    }
    data.bitmap = &(it_src->second);
    src_datas.push_back(data);
  }

  if (src_datas.empty()) {
    LOG(ERROR) << "No valid source images for ref " << ref_id;
    return false;
  }

  // 6. 扩散参数设置
  const int window_radius = 3;         // ZNCC 窗口半径
  const float zncc_threshold = 0.65f;  // 接受阈值
  const int max_iterations = 4;        // 最大迭代次数
  const int min_support_views = 2;     // 最少支持视图数
  const int neighbor_offsets[8][2] = {
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};

  // 初始化队列
  std::queue<std::pair<int, int>> pixel_queue;
  for (const auto& s : seeds) {
    pixel_queue.emplace(s.x, s.y);
  }

  // 7. 辅助函数：计算两个图像块的 ZNCC
  auto ComputeZNCC = [&](int x_ref,
                         int y_ref,
                         int x_src,
                         int y_src,
                         const Bitmap& src_bitmap) -> float {
    // 边界检查
    if (x_ref < window_radius || x_ref >= width - window_radius ||
        y_ref < window_radius || y_ref >= height - window_radius ||
        x_src < window_radius || x_src >= src_bitmap.Width() - window_radius ||
        y_src < window_radius || y_src >= src_bitmap.Height() - window_radius)
      return -1.0f;

    const int wnd = 2 * window_radius + 1;
    std::vector<float> ref_vals, src_vals;
    ref_vals.reserve(wnd * wnd);
    src_vals.reserve(wnd * wnd);

    for (int dy = -window_radius; dy <= window_radius; ++dy) {
      for (int dx = -window_radius; dx <= window_radius; ++dx) {
        int rx = x_ref + dx, ry = y_ref + dy;
        BitmapColor<uint8_t> col;
        ref_bitmap.GetPixel(rx, ry, &col);
        float gray = 0.299f * col.r + 0.587f * col.g + 0.114f * col.b;
        ref_vals.push_back(gray);

        int sx = x_src + dx, sy = y_src + dy;
        src_bitmap.GetPixel(sx, sy, &col);
        gray = 0.299f * col.r + 0.587f * col.g + 0.114f * col.b;
        src_vals.push_back(gray);
      }
    }

    // 计算均值
    float mean_ref = 0, mean_src = 0;
    for (size_t i = 0; i < ref_vals.size(); ++i) {
      mean_ref += ref_vals[i];
      mean_src += src_vals[i];
    }
    mean_ref /= ref_vals.size();
    mean_src /= src_vals.size();

    // 计算 ZNCC
    float num = 0, den_ref = 0, den_src = 0;
    for (size_t i = 0; i < ref_vals.size(); ++i) {
      float dr = ref_vals[i] - mean_ref;
      float ds = src_vals[i] - mean_src;
      num += dr * ds;
      den_ref += dr * dr;
      den_src += ds * ds;
    }
    float den = sqrt(den_ref * den_src);
    if (den < 1e-6f) return -1.0f;
    return num / den;
  };

  // 8. 迭代扩散
  for (int iter = 0; iter < max_iterations; ++iter) {
    size_t queue_size = pixel_queue.size();
    if (queue_size == 0) break;
    LOG(INFO) << "Ref " << ref_id << " iter " << iter
              << ", queue size: " << queue_size;

    std::vector<std::pair<int, int>> new_seeds;
    for (size_t n = 0; n < queue_size; ++n) {
      auto [x, y] = pixel_queue.front();
      pixel_queue.pop();
      int idx = y * width + x;
      float d_center = depth_map[idx];
      if (d_center <= -1e8f) continue;

      // 检查8邻域
      for (const auto& off : neighbor_offsets) {
        int nx = x + off[0], ny = y + off[1];
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        int nidx = ny * width + nx;
        if (seed_mask[nidx]) continue;

        float d_candidate = d_center;  // 假设深度与中心相同

        int good_views = 0;
        for (const auto& src : src_datas) {
          // 计算在源视图中的投影（使用翻转坐标）
          int x_flip = nx, y_flip = height - ny - 1;
          float ui_x = static_cast<float>(src.H_A(0, 0) * x_flip +
                                          src.H_A(0, 1) * y_flip + src.b.x() +
                                          d_candidate * src.k.x());
          float ui_y = static_cast<float>(src.H_A(1, 0) * x_flip +
                                          src.H_A(1, 1) * y_flip + src.b.y() +
                                          d_candidate * src.k.y());
          int src_x = static_cast<int>(std::round(ui_x));
          int src_y = static_cast<int>(std::round(ui_y));
          // 转换回原始图像坐标（左上角原点）
          int src_x_orig = src_x;
          int src_y_orig = src.height - src_y - 1;
          if (src_x_orig < 0 || src_x_orig >= src.width || src_y_orig < 0 ||
              src_y_orig >= src.height)
            continue;

          float zncc = ComputeZNCC(nx, ny, src_x_orig, src_y_orig, *src.bitmap);
          if (zncc >= zncc_threshold) {
            good_views++;
          }
        }

        if (good_views >= min_support_views) {
          seed_mask[nidx] = true;
          depth_map[nidx] = d_candidate;
          // 计算3D点
          Eigen::Vector2d u1(nx, height - ny - 1);
          Eigen::Vector3d X =
              A1_pinv * (u1 - b1) + static_cast<double>(d_candidate) * r1;
          Eigen::Vector3ub color;
          if (!GetImageColor(ref_id, Eigen::Vector2d(nx, ny), &color))
            color = Eigen::Vector3ub(255, 255, 255);
          color_map[nidx] = color;
          new_seeds.emplace_back(nx, ny);
        }
      }
    }
    for (const auto& p : new_seeds) pixel_queue.push(p);
  }

  // 9. 收集所有被标记的像素生成点云
  out_points.clear();
  out_colors.clear();
  out_points.reserve(width * height / 4);  // 预估容量
  out_colors.reserve(width * height / 4);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int idx = y * width + x;
      if (!seed_mask[idx]) continue;
      float d = depth_map[idx];
      if (d <= -1e8f) continue;
      Eigen::Vector2d u1(x, height - y - 1);
      Eigen::Vector3d X = A1_pinv * (u1 - b1) + static_cast<double>(d) * r1;
      out_points.push_back(X);
      out_colors.push_back(color_map[idx]);
    }
  }

  LOG(INFO) << "Semi-dense generated " << out_points.size()
            << " points for ref " << ref_id;
  return true;
}
// Fast statistical outlier removal: remove outliers based on global mean and
// std of neighbor distances
void AffineIncrementalPipeline::FastStatisticalOutlierRemoval(
    std::vector<Eigen::Vector3d>& points,
    std::vector<Eigen::Vector3ub>& colors,
    double radius,
    int min_neighbors) {
  if (points.empty() || radius <= 0.0) return;

  const size_t N = points.size();

  // 1. 计算包围盒，确定体素尺寸
  Eigen::Vector3d min_pt = points[0], max_pt = points[0];
  for (const auto& p : points) {
    min_pt = min_pt.cwiseMin(p);
    max_pt = max_pt.cwiseMax(p);
  }
  const double voxel_size =
      radius;  // 体素边长与搜索半径相同，确保邻居最多在 3x3x3 体素内
  const Eigen::Vector3d inv_voxel(
      1.0 / voxel_size, 1.0 / voxel_size, 1.0 / voxel_size);

  // 2. 将点分配到体素，记录每个体素内的点索引
  std::unordered_map<uint64_t, std::vector<size_t>> voxel_map;
  voxel_map.reserve(N / 10);  // 预估体素数

  for (size_t i = 0; i < N; ++i) {
    int ix = static_cast<int>(
        std::floor((points[i].x() - min_pt.x()) * inv_voxel.x()));
    int iy = static_cast<int>(
        std::floor((points[i].y() - min_pt.y()) * inv_voxel.y()));
    int iz = static_cast<int>(
        std::floor((points[i].z() - min_pt.z()) * inv_voxel.z()));
    // 编码为 64 位键值
    uint64_t key = (static_cast<uint64_t>(ix) & 0x1FFFFF) << 42 |
                   (static_cast<uint64_t>(iy) & 0x1FFFFF) << 21 |
                   (static_cast<uint64_t>(iz) & 0x1FFFFF);
    voxel_map[key].push_back(i);
  }

  // 3. 并行计算每个点的平均邻居距离及有效邻居数
  std::vector<double> avg_distances(N, -1.0);
  std::vector<int> neighbor_counts(N, 0);

#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
    const Eigen::Vector3d& pt = points[i];

    // 确定当前点所在体素及需查询的相邻体素范围（±1）
    int ix =
        static_cast<int>(std::floor((pt.x() - min_pt.x()) * inv_voxel.x()));
    int iy =
        static_cast<int>(std::floor((pt.y() - min_pt.y()) * inv_voxel.y()));
    int iz =
        static_cast<int>(std::floor((pt.z() - min_pt.z()) * inv_voxel.z()));

    double sum_dist = 0.0;
    int count = 0;

    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          uint64_t key = (static_cast<uint64_t>(ix + dx) & 0x1FFFFF) << 42 |
                         (static_cast<uint64_t>(iy + dy) & 0x1FFFFF) << 21 |
                         (static_cast<uint64_t>(iz + dz) & 0x1FFFFF);
          auto it = voxel_map.find(key);
          if (it == voxel_map.end()) continue;

          for (size_t j : it->second) {
            if (i == static_cast<int64_t>(j)) continue;  // 跳过自身
            double dist = (pt - points[j]).norm();
            if (dist <= radius) {  // 严格检查半径
              sum_dist += dist;
              ++count;
            }
          }
        }
      }
    }

    if (count >= min_neighbors) {
      avg_distances[i] = sum_dist / count;
      neighbor_counts[i] = count;
    } else {
      avg_distances[i] = -1.0;  // 标记为离群点候选
    }
  }

  // 4. 计算全局平均距离和标准差（仅使用有效点）
  double global_mean = 0.0;
  int valid_cnt = 0;
  for (size_t i = 0; i < N; ++i) {
    if (avg_distances[i] >= 0.0) {
      global_mean += avg_distances[i];
      ++valid_cnt;
    }
  }
  if (valid_cnt == 0) return;
  global_mean /= valid_cnt;

  double global_std = 0.0;
  for (size_t i = 0; i < N; ++i) {
    if (avg_distances[i] >= 0.0) {
      double diff = avg_distances[i] - global_mean;
      global_std += diff * diff;
    }
  }
  global_std = std::sqrt(global_std / valid_cnt);

  const double threshold = global_mean + 2.0 * global_std;  // 2-sigma 阈值

  // 5. 滤除离群点
  std::vector<Eigen::Vector3d> filtered_points;
  std::vector<Eigen::Vector3ub> filtered_colors;
  filtered_points.reserve(N);
  filtered_colors.reserve(N);

  for (size_t i = 0; i < N; ++i) {
    if (avg_distances[i] >= 0.0 && avg_distances[i] <= threshold) {
      filtered_points.push_back(points[i]);
      filtered_colors.push_back(colors[i]);
    }
  }

  LOG(INFO) << "Statistical outlier removal: kept " << filtered_points.size()
            << " / " << N << " points (mean_dist=" << global_mean
            << ", std=" << global_std << ", threshold=" << threshold << ")";

  // 替换原数据
  points.swap(filtered_points);
  colors.swap(filtered_colors);
}
void AffineIncrementalPipeline::RefineCameraLocally(
    AffineCameraMatrix& cam,
    const std::vector<Eigen::Vector2d>& points2D,
    const std::vector<Eigen::Vector3d>& points3D) {
  const size_t N = points2D.size();
  if (N < 4) {
    LOG(WARNING) << "Not enough points for local refinement";
    return;
  }

  double camera_params[8] = {cam.mat(0, 0),
                             cam.mat(0, 1),
                             cam.mat(0, 2),
                             cam.mat(0, 3),
                             cam.mat(1, 0),
                             cam.mat(1, 1),
                             cam.mat(1, 2),
                             cam.mat(1, 3)};

  ceres::Problem problem;
  problem.AddParameterBlock(camera_params, 8);

  std::vector<double*> point_blocks(N);
  for (size_t i = 0; i < N; ++i) {
    double* point_block =
        new double[3]{points3D[i].x(), points3D[i].y(), points3D[i].z()};
    point_blocks[i] = point_block;
    problem.AddParameterBlock(point_block, 3);
    problem.SetParameterBlockConstant(point_block);
    ceres::CostFunction* cost_function =
        AffineReprojectionError::Create(points2D[i].x(), points2D[i].y());
    problem.AddResidualBlock(
        cost_function, nullptr, camera_params, point_block);
  }

  ceres::Solver::Options options;
  options.max_num_iterations = 50;
  options.function_tolerance = 1e-6;
  options.gradient_tolerance = 1e-8;
  options.parameter_tolerance = 1e-8;
  options.minimizer_progress_to_stdout = false;
  options.num_threads = 1;

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  cam.mat(0, 0) = camera_params[0];
  cam.mat(0, 1) = camera_params[1];
  cam.mat(0, 2) = camera_params[2];
  cam.mat(0, 3) = camera_params[3];
  cam.mat(1, 0) = camera_params[4];
  cam.mat(1, 1) = camera_params[5];
  cam.mat(1, 2) = camera_params[6];
  cam.mat(1, 3) = camera_params[7];

  for (size_t i = 0; i < N; ++i) {
    delete[] point_blocks[i];
  }
}
void AffineIncrementalPipeline::LocalBundleAdjustment(
    AffineCameraMatrix& cam,
    const std::vector<Eigen::Vector2d>& points2D,
    const std::vector<Eigen::Vector3d>& points3D,
    const std::vector<point3D_t>& point3D_ids,
    bool optimize_points) {
  const size_t N = points2D.size();
  if (N < 4) return;

  double camera_params[8] = {cam.mat(0, 0),
                             cam.mat(0, 1),
                             cam.mat(0, 2),
                             cam.mat(0, 3),
                             cam.mat(1, 0),
                             cam.mat(1, 1),
                             cam.mat(1, 2),
                             cam.mat(1, 3)};

  ceres::Problem problem;
  problem.AddParameterBlock(camera_params, 8);

  std::vector<double*> point_blocks(N);
  std::vector<point3D_t> valid_point_ids;
  std::vector<size_t> valid_indices;

  for (size_t i = 0; i < N; ++i) {
    if (point3D_ids[i] == kInvalidPoint3DId ||
        !reconstruction_->ExistsPoint3D(point3D_ids[i]))
      continue;
    valid_point_ids.push_back(point3D_ids[i]);
    valid_indices.push_back(i);
  }

  if (valid_point_ids.size() < 4) return;

  const size_t M = valid_point_ids.size();
  std::vector<Eigen::Vector2d> valid_points2D(M);
  std::vector<Eigen::Vector3d> valid_points3D(M);
  for (size_t j = 0; j < M; ++j) {
    size_t idx = valid_indices[j];
    valid_points2D[j] = points2D[idx];
    valid_points3D[j] = points3D[idx];
  }

  point_blocks.resize(M);
  for (size_t i = 0; i < M; ++i) {
    double* point_block = new double[3]{
        valid_points3D[i].x(), valid_points3D[i].y(), valid_points3D[i].z()};
    point_blocks[i] = point_block;
    problem.AddParameterBlock(point_block, 3);
    if (!optimize_points) problem.SetParameterBlockConstant(point_block);
    ceres::CostFunction* cost = AffineReprojectionError::Create(
        valid_points2D[i].x(), valid_points2D[i].y());
    problem.AddResidualBlock(cost, nullptr, camera_params, point_block);
  }

  ceres::Solver::Options options;
  options.max_num_iterations = 100;
  options.function_tolerance = 1e-8;
  options.gradient_tolerance = 1e-10;
  options.parameter_tolerance = 1e-10;
  options.minimizer_progress_to_stdout = false;
  options.num_threads = 1;

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  cam.mat(0, 0) = camera_params[0];
  cam.mat(0, 1) = camera_params[1];
  cam.mat(0, 2) = camera_params[2];
  cam.mat(0, 3) = camera_params[3];
  cam.mat(1, 0) = camera_params[4];
  cam.mat(1, 1) = camera_params[5];
  cam.mat(1, 2) = camera_params[6];
  cam.mat(1, 3) = camera_params[7];

  if (optimize_points) {
    double max_allowed_error =
        options_->sparse_point_cloud_options.max_reproj_error;
    std::vector<point3D_t> points_to_delete;
    for (size_t i = 0; i < M; ++i) {
      point3D_t pid = valid_point_ids[i];
      reconstruction_->Point3D(pid).xyz = Eigen::Vector3d(
          point_blocks[i][0], point_blocks[i][1], point_blocks[i][2]);
      Eigen::Vector3d proj_h =
          cam.mat * reconstruction_->Point3D(pid).xyz.homogeneous();
      if (proj_h.z() != 0) {
        Eigen::Vector2d proj = proj_h.hnormalized();
        double error = (proj - valid_points2D[i]).norm();
        reconstruction_->Point3D(pid).error = static_cast<float>(error);
        if (error > max_allowed_error) points_to_delete.push_back(pid);
      } else {
        reconstruction_->Point3D(pid).error = max_allowed_error + 1.0f;
        points_to_delete.push_back(pid);
      }
    }
    for (point3D_t pid : points_to_delete) reconstruction_->DeletePoint3D(pid);
    LOG(INFO) << "Local BA filtered " << points_to_delete.size() << " of " << M
              << " points";
  }

  for (size_t i = 0; i < M; ++i) delete[] point_blocks[i];
}
void AffineIncrementalPipeline::ExportReprojectionErrorVectors(
    const std::string& output_dir) const {
  colmap::CreateDirIfNotExists(output_dir);

  // 颜色定义
  const BitmapColor<uint8_t> color_good(0, 255, 0);  // 内点：绿色
  const BitmapColor<uint8_t> color_bad(255, 0, 0);   // 外点：红色
  const BitmapColor<uint8_t> color_obs(0, 0, 255);   // 观测点：蓝色十字
  const double max_good_error =
      options_->sparse_point_cloud_options.max_reproj_error;

  // 遍历所有影像
  for (const auto& [img_id, cam] : image_cameras_) {
    if (!images_.count(img_id) || !reconstruction_->ExistsImage(img_id))
      continue;

    const Image& image = images_.at(img_id);
    const Camera& cam_info = cameras_.at(image.CameraId());
    const int width = static_cast<int>(cam_info.width);
    const int height = static_cast<int>(cam_info.height);
    const double img_h = cam_info.height;

    // 获取可绘制的位图拷贝（不修改缓存原图）
    Bitmap draw_bmp;
    auto it = image_bitmaps_.find(img_id);
    if (it != image_bitmaps_.end()) {
      draw_bmp = it->second;  // 拷贝
    } else {
      std::string path = JoinPaths(image_path_, image.Name());
      if (!draw_bmp.Read(path)) {
        LOG(ERROR) << "Cannot read image: " << path;
        continue;
      }
    }

    const Image& rec_image = reconstruction_->Image(img_id);

    // 遍历该影像上所有可见的 3D 点
    for (const auto point3D_id : reconstruction_->Point3DIds()) {
      const Point3D& p3d = reconstruction_->Point3D(point3D_id);
      for (const auto& elem : p3d.track.Elements()) {
        if (elem.image_id != img_id) continue;
        const point2D_t pt_idx = elem.point2D_idx;
        if (pt_idx >= rec_image.NumPoints2D()) continue;

        // 观测点坐标（原始左上角坐标）
        const Eigen::Vector2d& obs_raw = rec_image.Point2D(pt_idx).xy;
        // 转换为左下角坐标系（用于投影矩阵计算）
        Eigen::Vector2d obs_lb(obs_raw.x(), img_h - obs_raw.y());

        // 投影 3D 点
        Eigen::Vector3d X = p3d.xyz;
        Eigen::Vector3d proj_h = cam.mat * X.homogeneous();
        if (proj_h.z() == 0) continue;  // 退化的投影
        Eigen::Vector2d proj_lb = proj_h.hnormalized();

        // 转换为像素坐标（左上角原点）
        int obs_col = static_cast<int>(std::round(obs_lb.x()));
        int obs_row = static_cast<int>(std::round(img_h - obs_lb.y()));
        int proj_col = static_cast<int>(std::round(proj_lb.x()));
        int proj_row = static_cast<int>(std::round(img_h - proj_lb.y()));

        // 两端点任意一端越界则完全跳过该点（不画任何标记）
        if (obs_col < 0 || obs_col >= width || obs_row < 0 || obs_row >= height)
          continue;
        if (proj_col < 0 || proj_col >= width || proj_row < 0 ||
            proj_row >= height)
          continue;

        // 计算误差，决定线段颜色
        double error = (proj_lb - obs_lb).norm();
        const BitmapColor<uint8_t>& line_clr =
            (error <= max_good_error) ? color_good : color_bad;

        // 绘制连线
        DrawLine(&draw_bmp, obs_col, obs_row, proj_col, proj_row, line_clr);

        // 在观测点处绘制蓝色十字（标志观测位置）
        DrawCross(&draw_bmp, obs_col, obs_row, color_obs, 2);
      }
    }

    // 保存结果
    std::string out_path = colmap::JoinPaths(
        output_dir, std::to_string(img_id) + "_reproj_vector.png");
    draw_bmp.Write(out_path);
    LOG(INFO) << "Saved reprojection vector map for image " << img_id;
  }
}
}  // namespace colmap
