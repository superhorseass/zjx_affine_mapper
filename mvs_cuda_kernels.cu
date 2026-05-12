// mvs_cuda_kernels.cu
#include "mvs_cuda_kernels.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_functions.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <vector_functions.h>

// ---------- Helper Functions ----------
__device__ float colorDiff(uchar3 c1, uchar3 c2) {
  float3 f1 = make_float3(c1.x, c1.y, c1.z);
  float3 f2 = make_float3(c2.x, c2.y, c2.z);
  float dx = f1.x - f2.x, dy = f1.y - f2.y, dz = f1.z - f2.z;
  return sqrtf(dx * dx + dy * dy + dz * dz) / (255.0f * sqrtf(3.0f));
}

__device__ float rgb2gray(uchar3 c) {
  return 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
}

__device__ float computeGradientAt(
    int x, int y, const uchar3* img, int w, int h) {
  if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return 0.0f;
  float tl = rgb2gray(img[(y - 1) * w + (x - 1)]);
  float tc = rgb2gray(img[(y - 1) * w + x]);
  float tr = rgb2gray(img[(y - 1) * w + (x + 1)]);
  float ml = rgb2gray(img[y * w + (x - 1)]);
  float mc = rgb2gray(img[y * w + x]);
  float mr = rgb2gray(img[y * w + (x + 1)]);
  float bl = rgb2gray(img[(y + 1) * w + (x - 1)]);
  float bc = rgb2gray(img[(y + 1) * w + x]);
  float br = rgb2gray(img[(y + 1) * w + (x + 1)]);
  float gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
  float gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
  float mag = sqrtf(gx * gx + gy * gy);
  const float MAX_GRAD = 2000.0f;
  return fminf(mag / MAX_GRAD, 1.0f);
}

__device__ float2 project(int u1_x,
                          int u1_y,
                          float depth,
                          const SrcParams& src) {
  float2 ui;
  ui.x =
      src.H_A[0][0] * u1_x + src.H_A[0][1] * u1_y + src.b[0] + depth * src.k[0];
  ui.y =
      src.H_A[1][0] * u1_x + src.H_A[1][1] * u1_y + src.b[1] + depth * src.k[1];
  return ui;
}

// ---------- 5x5 NCC Computation ----------
__device__ float computeNCC5x5(int x,
                               int y,
                               float depth,
                               const float* normal,
                               const uchar3* ref_img,
                               int ref_w,
                               int ref_h,
                               const SrcParams& src) {
  float2 ui = project(x, y, depth, src);
  int ui_x = __float2int_rn(ui.x);
  int ui_y = __float2int_rn(ui.y);
  int src_x_orig = ui_x;
  int src_y_orig = src.height - ui_y - 1;

  if (src_x_orig < 2 || src_x_orig >= src.width - 2 || src_y_orig < 2 ||
      src_y_orig >= src.height - 2)
    return 1.0f;

  const int wnd = 5;
  const int half = wnd / 2;
  float mean_ref = 0.0f, mean_src = 0.0f;
  for (int dy = -half; dy <= half; ++dy) {
    for (int dx = -half; dx <= half; ++dx) {
      int ref_x = x + dx;
      int ref_y = y + dy;
      uchar3 ref_pixel = ref_img[ref_y * ref_w + ref_x];
      mean_ref += rgb2gray(ref_pixel);

      int src_x = src_x_orig + dx;
      int src_y = src_y_orig + dy;
      uchar3 src_pixel = src.img_data[src_y * src.width + src_x];
      mean_src += rgb2gray(src_pixel);
    }
  }
  float inv_count = 1.0f / (wnd * wnd);
  mean_ref *= inv_count;
  mean_src *= inv_count;

  float sum_xy = 0.0f, sum_x2 = 0.0f, sum_y2 = 0.0f;
  for (int dy = -half; dy <= half; ++dy) {
    for (int dx = -half; dx <= half; ++dx) {
      int ref_x = x + dx;
      int ref_y = y + dy;
      uchar3 ref_pixel = ref_img[ref_y * ref_w + ref_x];
      float gray_ref = rgb2gray(ref_pixel) - mean_ref;

      int src_x = src_x_orig + dx;
      int src_y = src_y_orig + dy;
      uchar3 src_pixel = src.img_data[src_y * src.width + src_x];
      float gray_src = rgb2gray(src_pixel) - mean_src;

      sum_xy += gray_ref * gray_src;
      sum_x2 += gray_ref * gray_ref;
      sum_y2 += gray_src * gray_src;
    }
  }
  float denom = sqrtf(fmaxf(sum_x2 * sum_y2, 1e-6f));
  float ncc = sum_xy / denom;
  return 1.0f - fmaxf(ncc, 0.0f);
}

// ---------- Hybrid Cost Function (ZNCC + Color + Gradient) ----------
__device__ float computeViewCost(int x,
                                 int y,
                                 float depth,
                                 const float* normal,
                                 const uchar3* ref_img,
                                 int ref_w,
                                 int ref_h,
                                 const SrcParams& src) {
  float2 ui = project(x, y, depth, src);
  int ui_x = __float2int_rn(ui.x);
  int ui_y = __float2int_rn(ui.y);

  int src_x_orig = ui_x;
  int src_y_orig = src.height - ui_y - 1;

  if (src_x_orig < 2 || src_x_orig >= src.width - 2 || src_y_orig < 2 ||
      src_y_orig >= src.height - 2) {
    return 1.0f;
  }

  // ZNCC cost
  float zncc_cost =
      computeNCC5x5(x, y, depth, normal, ref_img, ref_w, ref_h, src);

  // Color cost
  uchar3 ref_col = ref_img[y * ref_w + x];
  uchar3 src_col = src.img_data[src_y_orig * src.width + src_x_orig];
  float color_cost = colorDiff(ref_col, src_col);

  // Gradient cost
  float ref_grad = computeGradientAt(x, y, ref_img, ref_w, ref_h);
  float src_grad = computeGradientAt(
      src_x_orig, src_y_orig, src.img_data, src.width, src.height);
  float grad_cost = fabsf(ref_grad - src_grad);

  // Combined cost
  return 0.6f * zncc_cost + 0.2f * color_cost + 0.2f * grad_cost;
}

__device__ float ComputeTotalCost(int x,
                                  int y,
                                  float depth,
                                  const float* normal,
                                  const uchar3* ref_img,
                                  int ref_w,
                                  int ref_h,
                                  const SrcParams* src_params,
                                  int num_src,
                                  const float* view_weights) {
  float total = 0.0f, weight_sum = 0.0f;
  for (int s = 0; s < num_src; ++s) {
    float w = view_weights[s];
    if (w < 1e-6f) continue;
    float cost = computeViewCost(
        x, y, depth, normal, ref_img, ref_w, ref_h, src_params[s]);
    total += w * cost;
    weight_sum += w;
  }
  return (weight_sum > 0) ? (total / weight_sum) : 1e9f;
}

// ---------- Initialize Random Number Generator States ----------
__global__ void initRandomStatesKernel(curandState* states,
                                       int width,
                                       int height,
                                       unsigned long seed) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  curand_init(seed, y * width + x, 0, &states[y * width + x]);
}

// ---------- Spatial Propagation ----------
__global__ void spatialPropagationKernel(PixelState* states,
                                         const uchar3* ref_img,
                                         int ref_w,
                                         int ref_h,
                                         const SrcParams* src_params,
                                         int num_src,
                                         int width,
                                         int height,
                                         float depth_min,
                                         float depth_max) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  int idx = y * width + x;
  PixelState cur = states[idx];

  if (x > 0) {
    PixelState left = states[idx - 1];
    float cost_left = ComputeTotalCost(x,
                                       y,
                                       left.depth,
                                       left.normal,
                                       ref_img,
                                       ref_w,
                                       ref_h,
                                       src_params,
                                       num_src,
                                       cur.view_weights);
    if (cost_left < cur.best_cost) {
      cur.depth = left.depth;
      cur.normal[0] = left.normal[0];
      cur.normal[1] = left.normal[1];
      cur.normal[2] = left.normal[2];
      cur.best_cost = cost_left;
    }
  }
  if (y > 0) {
    PixelState up = states[idx - width];
    float cost_up = ComputeTotalCost(x,
                                     y,
                                     up.depth,
                                     up.normal,
                                     ref_img,
                                     ref_w,
                                     ref_h,
                                     src_params,
                                     num_src,
                                     cur.view_weights);
    if (cost_up < cur.best_cost) {
      cur.depth = up.depth;
      cur.normal[0] = up.normal[0];
      cur.normal[1] = up.normal[1];
      cur.normal[2] = up.normal[2];
      cur.best_cost = cost_up;
    }
  }
  states[idx] = cur;
}

// ---------- Random Refinement ----------
__global__ void randomRefinementKernel(PixelState* states,
                                       curandState* rand_states,
                                       const uchar3* ref_img,
                                       int ref_w,
                                       int ref_h,
                                       const SrcParams* src_params,
                                       int num_src,
                                       int width,
                                       int height,
                                       float depth_min,
                                       float depth_max,
                                       float perturb_depth,
                                       float perturb_angle) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  int idx = y * width + x;
  PixelState cur = states[idx];
  curandState local_state = rand_states[idx];

  // Random depth
  float depth_rand =
      depth_min + (depth_max - depth_min) * curand_uniform(&local_state);
  // Random normal
  float theta = acosf(2.0f * curand_uniform(&local_state) - 1.0f);
  float phi = 2.0f * 3.141592653589793f * curand_uniform(&local_state);
  float normal_rand[3] = {
      sinf(theta) * cosf(phi), sinf(theta) * sinf(phi), cosf(theta)};

  float cost_rand = ComputeTotalCost(x,
                                     y,
                                     depth_rand,
                                     normal_rand,
                                     ref_img,
                                     ref_w,
                                     ref_h,
                                     src_params,
                                     num_src,
                                     cur.view_weights);

  if (cost_rand < cur.best_cost) {
    cur.depth = depth_rand;
    cur.normal[0] = normal_rand[0];
    cur.normal[1] = normal_rand[1];
    cur.normal[2] = normal_rand[2];
    cur.best_cost = cost_rand;
  }

  rand_states[idx] = local_state;
  states[idx] = cur;
}

// ---------- View Weight Update ----------
__global__ void updateViewWeightsKernel(PixelState* states,
                                        const uchar3* ref_img,
                                        int ref_w,
                                        int ref_h,
                                        const SrcParams* src_params,
                                        int num_src,
                                        int width,
                                        int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  int idx = y * width + x;
  PixelState cur = states[idx];

  float normal[3] = {0.0f, 0.0f, 1.0f};
  float total_weight = 0.0f;
  const float beta = 2.0f;
  for (int s = 0; s < num_src; ++s) {
    float cost = computeViewCost(
        x, y, cur.depth, normal, ref_img, ref_w, ref_h, src_params[s]);
    cur.view_weights[s] = expf(-beta * cost);
    total_weight += cur.view_weights[s];
  }
  if (total_weight > 0) {
    for (int s = 0; s < num_src; ++s) cur.view_weights[s] /= total_weight;
  } else {
    for (int s = 0; s < num_src; ++s) cur.view_weights[s] = 1.0f / num_src;
  }
  states[idx] = cur;
}

// ---------- Plane Sweep Kernel ----------
__global__ void planeSweepKernel(const uchar3* ref_img,
                                 int ref_w,
                                 int ref_h,
                                 const SrcParams* src_params,
                                 int num_src,
                                 const float* depths,
                                 int num_depths,
                                 float depth_min,
                                 float depth_max,
                                 float cost_threshold,
                                 float* depth_map,
                                 float* cost_map) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= ref_w || y >= ref_h) return;

  if (x < 3 || x >= ref_w - 3 || y < 3 || y >= ref_h - 3) {
    int idx = y * ref_w + x;
    depth_map[idx] = -1e9f;
    cost_map[idx] = 1e9f;
    return;
  }

  float normal[3] = {0.0f, 0.0f, 1.0f};
  float view_weights[128];
  for (int s = 0; s < num_src; ++s) view_weights[s] = 1.0f / num_src;

  uchar3 center_col = ref_img[y * ref_w + x];
  float center_gray = rgb2gray(center_col);

  int best_idx = -1;
  float best_cost = 1e9f;

  for (int d_idx = 0; d_idx < num_depths; ++d_idx) {
    float d = depths[d_idx];
    float total_cost = 0.0f;
    int valid_views = 0;

    for (int s = 0; s < num_src; ++s) {
      float cost = computeViewCost(
          x, y, d, normal, ref_img, ref_w, ref_h, src_params[s]);
      if (cost < 0.999f) {
        total_cost += cost;
        valid_views++;
      }
    }
    if (valid_views < 2) continue;

    float avg_cost = total_cost / valid_views;

    // 边缘感知平滑项
    const float lambda_smooth = 0.02f;
    float smooth_term = 0.0f;
    int smooth_cnt = 0;
    if (x > 0) {
      float d_left = depth_map[y * ref_w + (x - 1)];
      if (d_left > -1e8f) {
        uchar3 left_col = ref_img[y * ref_w + (x - 1)];
        float color_diff = fabsf(rgb2gray(left_col) - center_gray) / 255.0f;
        float weight = expf(-color_diff * 8.0f);
        smooth_term +=
            weight * fabsf(d - d_left) / (depth_max - depth_min + 1e-6f);
        smooth_cnt++;
      }
    }
    if (y > 0) {
      float d_up = depth_map[(y - 1) * ref_w + x];
      if (d_up > -1e8f) {
        uchar3 up_col = ref_img[(y - 1) * ref_w + x];
        float color_diff = fabsf(rgb2gray(up_col) - center_gray) / 255.0f;
        float weight = expf(-color_diff * 8.0f);
        smooth_term +=
            weight * fabsf(d - d_up) / (depth_max - depth_min + 1e-6f);
        smooth_cnt++;
      }
    }
    if (smooth_cnt > 0) {
      avg_cost += lambda_smooth * smooth_term / smooth_cnt;
    }

    if (avg_cost < best_cost) {
      best_cost = avg_cost;
      best_idx = d_idx;
    }
  }

  int idx = y * ref_w + x;
  float adaptive_threshold = cost_threshold * (1.0f + 0.1f * (num_src - 2));
  if (best_idx >= 0 && best_cost < adaptive_threshold) {
    depth_map[idx] = depths[best_idx];
    cost_map[idx] = best_cost;
  } else {
    depth_map[idx] = -1e9f;
    cost_map[idx] = 1e9f;
  }
}

// ---------- Host-side Wrapper Functions ----------
extern "C" void runMVSCuda(const uchar3* d_ref_img,
                           int ref_w,
                           int ref_h,
                           const SrcParams* d_src_params,
                           int num_src,
                           const float* d_depths,
                           int num_depths,
                           float depth_min,
                           float depth_max,
                           float cost_threshold,
                           float* d_depth_map,
                           float* d_cost_map) {
  dim3 block(16, 16);
  dim3 grid((ref_w + block.x - 1) / block.x, (ref_h + block.y - 1) / block.y);
  planeSweepKernel<<<grid, block>>>(d_ref_img,
                                    ref_w,
                                    ref_h,
                                    d_src_params,
                                    num_src,
                                    d_depths,
                                    num_depths,
                                    depth_min,
                                    depth_max,
                                    cost_threshold,
                                    d_depth_map,
                                    d_cost_map);
  cudaDeviceSynchronize();
}

extern "C" void runSpatialPropagationKernel(PixelState* d_states,
                                            const uchar3* d_ref_img,
                                            int ref_w,
                                            int ref_h,
                                            const SrcParams* d_src_params,
                                            int num_src,
                                            int width,
                                            int height,
                                            float depth_min,
                                            float depth_max) {
  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  spatialPropagationKernel<<<grid, block>>>(d_states,
                                            d_ref_img,
                                            ref_w,
                                            ref_h,
                                            d_src_params,
                                            num_src,
                                            width,
                                            height,
                                            depth_min,
                                            depth_max);
  cudaDeviceSynchronize();
}

extern "C" void runRandomRefinementKernel(PixelState* d_states,
                                          curandState* d_rand_states,
                                          const uchar3* d_ref_img,
                                          int ref_w,
                                          int ref_h,
                                          const SrcParams* d_src_params,
                                          int num_src,
                                          int width,
                                          int height,
                                          float depth_min,
                                          float depth_max,
                                          float perturb_depth,
                                          float perturb_angle) {
  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  randomRefinementKernel<<<grid, block>>>(d_states,
                                          d_rand_states,
                                          d_ref_img,
                                          ref_w,
                                          ref_h,
                                          d_src_params,
                                          num_src,
                                          width,
                                          height,
                                          depth_min,
                                          depth_max,
                                          perturb_depth,
                                          perturb_angle);
  cudaDeviceSynchronize();
}

extern "C" void runUpdateViewWeightsKernel(PixelState* d_states,
                                           const uchar3* d_ref_img,
                                           int ref_w,
                                           int ref_h,
                                           const SrcParams* d_src_params,
                                           int num_src,
                                           int width,
                                           int height) {
  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  updateViewWeightsKernel<<<grid, block>>>(
      d_states, d_ref_img, ref_w, ref_h, d_src_params, num_src, width, height);
  cudaDeviceSynchronize();
}

extern "C" void runInitRandomStatesKernel(curandState* states,
                                          int width,
                                          int height,
                                          unsigned long seed) {
  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  initRandomStatesKernel<<<grid, block>>>(states, width, height, seed);
  cudaDeviceSynchronize();
}