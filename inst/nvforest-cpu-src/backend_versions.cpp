#include <nvforest/version_config.hpp>
#include <treelite/version.h>

#include <Rcpp.h>

static_assert(NVForest_VERSION_EQ(26, 12, 0));
static_assert(TREELITE_VER_MAJOR == 4 && TREELITE_VER_MINOR == 8 &&
              TREELITE_VER_PATCH == 1);

Rcpp::List nvforest_backend_versions() {
  return Rcpp::List::create(Rcpp::Named("nvforest") = NVForest_VERSION,
                            Rcpp::Named("treelite") = TREELITE_VERSION_STR);
}
