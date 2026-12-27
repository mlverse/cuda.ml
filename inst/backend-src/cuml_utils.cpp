#include "preprocessor.h"

#include <cuda_runtime_api.h>
#include <treelite/version.h>
#include <cuml/version_config.hpp>
#include <nvforest/version_config.hpp>

static_assert(CUML_VERSION_EQ(26, 12, 0));
static_assert(NVForest_VERSION_EQ(26, 12, 0));
static_assert(TREELITE_VER_MAJOR == 4 && TREELITE_VER_MINOR == 8 &&
              TREELITE_VER_PATCH == 1);

#include <Rcpp.h>

// [[Rcpp::export(".backend_versions")]]
Rcpp::List backend_versions() {
  return Rcpp::List::create(Rcpp::Named("cuml") = "26.12",
                            Rcpp::Named("nvforest") = NVForest_VERSION,
                            Rcpp::Named("treelite") = TREELITE_VERSION_STR,
                            Rcpp::Named("cuda_runtime") = CUDART_VERSION);
}
