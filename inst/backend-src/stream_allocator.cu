
#include "cuda_utils.h"
#include "stream_allocator.h"

#include <rmm/cuda_stream.hpp>

#include <cstdlib>
#include <memory>
#include <unordered_map>

namespace {

using CudaStreamsMap = std::unordered_map<int, rmm::cuda_stream>;

auto const gCudaStreamsMap = std::make_shared<CudaStreamsMap>();

__host__ void destroyCudaStreams() { gCudaStreamsMap->clear(); }

__host__ std::shared_ptr<CudaStreamsMap> registerCudaStreamsMap() {
  // destroy all CUDA streams created by `cuml4r` before CUDA driver shuts down
  std::atexit(destroyCudaStreams);
  return gCudaStreamsMap;
}

__host__ CudaStreamsMap& cudaStreamsMap() {
  static auto streams = registerCudaStreamsMap();
  return *streams;
}

}  // namespace

namespace cuml4r {
namespace stream_allocator {

__host__ cudaStream_t getOrCreateStream() {
  auto const it = cudaStreamsMap().try_emplace(currentDevice()).first;
  return it->second.value();
}

}  // namespace stream_allocator
}  // namespace cuml4r
