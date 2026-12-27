#include "handle_utils.h"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/cuda_stream_pool.hpp>

#include <memory>

namespace cuml4r {
namespace handle_utils {

__host__ void initializeHandle(raft::handle_t& handle, cuda::stream_ref stream,
                               std::size_t stream_pool_size) {
  raft::resource::set_cuda_stream(handle, stream);
  raft::resource::set_cuda_stream_pool(
    handle, std::make_shared<rmm::cuda_stream_pool>(stream_pool_size));
}

}  // namespace handle_utils
}  // namespace cuml4r
