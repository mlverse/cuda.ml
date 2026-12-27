check_functional_prefix <- function(path) {
  required <- file.path(
    path,
    c(
      "include/cuml/version_config.hpp",
      "include/nvforest/forest_model.hpp",
      "include/nvforest/treelite_importer.hpp",
      "include/nvforest/version_config.hpp",
      "include/raft/core/handle.hpp",
      "include/rmm/cuda_stream.hpp",
      "include/treelite/c_api.h",
      "include/treelite/tree.h",
      "include/treelite/version.h",
      "lib/libcuml.so",
      "lib/libcuvs.so",
      "lib/libkvikio.so",
      "lib/libnvforest.so",
      "lib/librapids_logger.so",
      "lib/librmm.so",
      "lib/libtreelite_static.a"
    )
  )
  all(file.exists(required)) &&
    identical(cuml_version_from_prefix(path), cuml_managed_rapids_version()) &&
    identical(
      nvforest_version_from_prefix(path),
      cuml_managed_nvforest_version()
    ) &&
    identical(
      treelite_version_from_prefix(path),
      cuml_managed_treelite_version()
    )
}

cuml_version_from_prefix <- function(path) {
  header <- file.path(path, "include", "cuml", "version_config.hpp")
  major <- header_define_integer(header, "CUML_VERSION_MAJOR")
  minor <- header_define_integer(header, "CUML_VERSION_MINOR")
  if (is.na(major) || is.na(minor)) {
    return(NA_character_)
  }

  sprintf("%d.%02d", major, minor)
}

validate_managed_build_versions <- function(nvcc, cuml_prefix) {
  stopifnot(
    is.list(nvcc),
    length(nvcc$version) == 1L,
    is.character(cuml_prefix)
  )

  cuda_version <- paste(nvcc$version$major, nvcc$version$minor, sep = ".")
  if (!identical(cuda_version, cuml_managed_cuda_version())) {
    stop2(
      paste0("CUDA ", cuda_version, " is not supported by this build."),
      paste0(
        "Use the pinned CUDA ",
        cuml_managed_cuda_version(),
        " toolchain."
      )
    )
  }

  component_version <- nvcc_component_version_from_path(nvcc$path)
  if (!identical(component_version, cuml_managed_cuda_component_version())) {
    stop2(
      paste0(
        "CUDA compiler component ",
        component_version,
        " is not supported."
      ),
      paste0("Use nvcc ", cuml_managed_cuda_component_version(), ".")
    )
  }

  rapids_version <- cuml_version_from_prefix(cuml_prefix)
  if (!identical(rapids_version, cuml_managed_rapids_version())) {
    stop2(
      paste0(
        "RAPIDS cuML ",
        rapids_version,
        " is not supported by this build."
      ),
      paste0(
        "Use the pinned RAPIDS cuML ",
        cuml_managed_rapids_version(),
        " headers and libraries."
      )
    )
  }

  invisible(TRUE)
}
