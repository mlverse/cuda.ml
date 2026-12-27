library(cuda.ml)

# A fresh deployment uses the published CPU release, even when the training
# session has selected the newer source build.
published <- callr::r(function() {
  Sys.setenv(CUDA_ML_CACHE_DIR = tempfile("cuda-ml-published-"))
  cuda.ml::cuda_ml_backend_info()
})
stopifnot(
  published$backend == "download",
  published$rapids_version == "26.06",
  published$treelite_version == "4.7.0"
)

cuda_ml_install(device = "cpu")
selected <- cuda_ml_backend_info()
stopifnot(
  selected$backend == "source",
  selected$runtime_installed,
  selected$nvforest_cpu_runtime_installed,
  selected$treelite_version != published$treelite_version
)
testthat::test_package(
  "cuda.ml",
  filter = "source-install|nvforest-state|agglomerative",
  reporter = "progress"
)
