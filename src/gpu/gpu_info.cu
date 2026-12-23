#include <cstdio>

#include "gpu_common.cuh"

namespace f1 {
namespace {

__global__ void nothing() {}

// Is there a GPU, and one that the kernels of this build can run on?
bool find_gpu() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return false;
    }
    cudaFuncAttributes attributes;
    const cudaError_t error = cudaFuncGetAttributes(&attributes, nothing);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "The %s is not used: %s. For an older GPU, build with -CudaArch (see scripts/build.ps1).\n",
                     gpu_name().c_str(), cudaGetErrorString(error));
    }
    return error == cudaSuccess;
}

}  // namespace

bool gpu_available() {
    static const bool available = find_gpu();
    return available;
}

std::string gpu_name() {
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    return properties.name;
}

}  // namespace f1
