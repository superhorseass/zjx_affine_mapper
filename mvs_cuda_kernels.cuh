// mvs_cuda_kernels.cuh
#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <vector_types.h>

// Source view parameter structure (consistent with host side)
struct SrcParams {
  float H_A[2][2];
  float k[2];
  float b[2];
  int width;
  int height;
  uchar3* img_data;
};

// Pixel state structure (consistent with host side)
struct PixelState {
  float depth;
  float normal[3];
  float view_weights[128];  // Supports up to 128 source images
  float best_cost;
};

// Kernel declarations
__global__ void initRandomStatesKernel(curandState* states,
                                       int width,
                                       int height,
                                       unsigned long seed);
__global__ void spatialPropagationKernel(PixelState* states,
                                         const uchar3* ref_img,
                                         int ref_w,
                                         int ref_h,
                                         const SrcParams* src_params,
                                         int num_src,
                                         int width,
                                         int height,
                                         float depth_min,
                                         float depth_max);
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
                                       float perturb_angle);
__global__ void updateViewWeightsKernel(PixelState* states,
                                        const uchar3* ref_img,
                                        int ref_w,
                                        int ref_h,
                                        const SrcParams* src_params,
                                        int num_src,
                                        int width,
                                        int height);

// Host-side wrapper functions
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
                           float* d_cost_map);
extern "C" void runSpatialPropagationKernel(PixelState* d_states,
                                            const uchar3* d_ref_img,
                                            int ref_w,
                                            int ref_h,
                                            const SrcParams* d_src_params,
                                            int num_src,
                                            int width,
                                            int height,
                                            float depth_min,
                                            float depth_max);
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
                                          float perturb_angle);
extern "C" void runUpdateViewWeightsKernel(PixelState* d_states,
                                           const uchar3* d_ref_img,
                                           int ref_w,
                                           int ref_h,
                                           const SrcParams* d_src_params,
                                           int num_src,
                                           int width,
                                           int height);
extern "C" void runInitRandomStatesKernel(curandState* states,
                                          int width,
                                          int height,
                                          unsigned long seed);