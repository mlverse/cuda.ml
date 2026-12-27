#pragma once

#include <cstddef>
#include <cuda/stream>
#include <raft/core/handle.hpp>

namespace cuml4r {
namespace handle_utils {

void initializeHandle(raft::handle_t& handle, cuda::stream_ref stream,
                      std::size_t stream_pool_size = 8);

}  // namespace handle_utils
}  // namespace cuml4r
