#pragma once

#include <cuda_runtime_api.h>

namespace cuml4r {
namespace stream_allocator {

// The allocator owns one non-default stream per CUDA device.
cudaStream_t getOrCreateStream();

}  // namespace stream_allocator
}  // namespace cuml4r
