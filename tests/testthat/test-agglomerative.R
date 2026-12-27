test_that("cosine linkage rejects zero vectors before native loading", {
  x <- rbind(c(0, 0), c(1, 0), c(0, 1), c(0, 1))
  expect_error(
    cuda_ml_agglomerative_clustering(x, n_clusters = 3L, metric = "cosine"),
    "Cosine distance is undefined for zero vectors",
    fixed = TRUE
  )
})

skip_if_not(run_gpu_tests, "requires the GPU test environment")

context("Agglomerative Clustering")

test_that("cuda_ml_agglomerative_clustering() works as expected", {
  set.seed(0)

  blob_sz <- 50
  blobs <- gen_blobs(blob_sz)
  clusters <- blobs |>
    cuda_ml_agglomerative_clustering(metric = "euclidean", n_clusters = 3L)

  expect_equal(
    clusters$labels,
    c(1L, 2L, 0L) |>
      purrr::map(\(x) rep(x, blob_sz)) |>
      unlist(use.names = FALSE)
  )
})

test_that("pairwise linkage uses the requested distance metric", {
  set.seed(45)
  x <- matrix(runif(320, -10, 10), ncol = 5L)
  unit <- x / sqrt(rowSums(x^2))
  distances <- list(
    manhattan = dist(x, method = "manhattan"),
    l1 = dist(x, method = "manhattan"),
    cosine = as.dist(1 - tcrossprod(unit))
  )
  for (metric in names(distances)) {
    fit <- cuda_ml_agglomerative_clustering(
      x,
      n_clusters = 3L,
      metric = metric,
      connectivity = "pairwise"
    )
    reference <- cutree(hclust(distances[[metric]], method = "single"), 3L)
    # The cluster numbering is arbitrary. Compare all pairs of assignments.
    expect_identical(
      outer(fit$labels, fit$labels, "=="),
      outer(reference, reference, "=="),
      info = metric
    )
  }
})

test_that("cosine linkage is invariant to positive row scales", {
  x <- rbind(c(1, 0), c(2, 0), c(0, 1), c(0, 2))
  reference <- c(1L, 1L, 2L, 2L)
  for (scales in list(1e20, 1e-25, c(1e20, 1e-25, 1e-25, 1e20))) {
    fit <- cuda_ml_agglomerative_clustering(
      x * scales,
      n_clusters = 2L,
      metric = "cosine"
    )
    expect_identical(
      outer(fit$labels, fit$labels, "=="),
      outer(reference, reference, "==")
    )
  }
})
