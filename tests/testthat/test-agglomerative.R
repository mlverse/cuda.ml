test_that("explicit knn connectivity requires Euclidean distance before loading", {
  x <- cbind(1, c(1:25, 101:125))
  for (metric in c("manhattan", "l1", "cosine")) {
    expect_error(
      cuda_ml_agglomerative_clustering(x, 2L, metric, "knn"),
      'With "knn" connectivity, use "euclidean" or "l2".',
      fixed = TRUE
    )
  }
})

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

test_that("Euclidean knn linkage reconnects separated groups", {
  x <- cbind(1, c(1:25, 101:125))
  for (metric in c("euclidean", "l2")) {
    fit <- cuda_ml_agglomerative_clustering(x, 2L, metric, "knn")
    expect_identical(fit$labels == fit$labels[1L], seq_len(nrow(x)) <= 25L)
  }
})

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

test_that("Manhattan linkage preserves small differences at large offsets", {
  x <- matrix(1.5e9 + c(0, 1, 30, 31), ncol = 1)
  for (metric in c("manhattan", "l1")) {
    fit <- cuda_ml_agglomerative_clustering(x, n_clusters = 2L, metric = metric)
    expect_identical(fit$labels == fit$labels[1L], c(TRUE, TRUE, FALSE, FALSE))
  }
})

test_that("Manhattan linkage is invariant to a common positive scale", {
  x <- cbind(c(0, 1, 30, 31) / 31)
  for (scale in c(1e-50, 1e50, .Machine$double.xmax)) {
    fit <- cuda_ml_agglomerative_clustering(
      x * scale,
      n_clusters = 2L,
      metric = "manhattan"
    )
    expect_identical(fit$labels == fit$labels[1L], c(TRUE, TRUE, FALSE, FALSE))
  }
})

test_that("Manhattan linkage retains nearby points alongside distant ones", {
  x <- cbind(c(0, 9, 10, 1e9, 1e9 + 128, 1e9 + 384))
  for (sign in c(-1, 1)) {
    fit <- cuda_ml_agglomerative_clustering(
      sign * x,
      n_clusters = 5L,
      metric = "manhattan"
    )
    expect_identical(which(fit$labels == fit$labels[2L]), c(2L, 3L))
  }
})

test_that("Manhattan centering stays finite near the largest double", {
  x <- cbind(c(3 * 2^970, 2^1020, 2^1022, .Machine$double.xmax))
  fit <- cuda_ml_agglomerative_clustering(x, 2L, "manhattan")
  expect_identical(fit$labels == fit$labels[1L], c(TRUE, TRUE, TRUE, FALSE))
})

test_that("Manhattan scaling retains small values across a wide range", {
  x <- cbind(c(0, 9e-30, 1e-29, 1e20, 2e20))
  for (scale in c(1, 1e200, -1e-200)) {
    fit <- cuda_ml_agglomerative_clustering(x * scale, 4L, "manhattan")
    expect_identical(which(fit$labels == fit$labels[2L]), c(2L, 3L))
  }
})

test_that("Manhattan linkage keeps distinct steps just above a large offset", {
  x <- cbind(1e16 + c(0, 4, 6, 1e9))
  fit <- cuda_ml_agglomerative_clustering(
    x,
    n_clusters = 3L,
    metric = "manhattan"
  )
  expect_identical(which(fit$labels == fit$labels[2L]), c(2L, 3L))
})

test_that("Manhattan roundoff cleanup preserves exact steps near an offset", {
  x <- cbind(2^52 + c(0, 2, 3, 4), c(0, 2, 3, 2^47))
  for (data in list(x, cbind(2^52 + c(0, 2, 3, 2^47)))) {
    for (input in list(data, rbind(data, data[4L, ]))) {
      fit <- cuda_ml_agglomerative_clustering(input, 3L, "manhattan")
      expect_identical(which(fit$labels == fit$labels[2L]), c(2L, 3L))
    }
  }
})

test_that("Manhattan roundoff cleanup respects distances between whole rows", {
  b <- 2^52 + 2^28
  x <- cbind(b + c(0, 2, 2, 2^48), c(0, 1, 3, 0))
  # A close pair in one column can still be farther apart than a pair
  # distinguished solely by the other column.
  y <- cbind(b + c(0, 2, 2^48, 2^48), c(0, 0, 0, 1))
  cases <- list(
    x,
    rbind(x, x[2L, ]),
    rbind(x, x[4L, ]),
    y,
    rbind(y, y[4L, ]),
    y[c(4, 2, 3, 1), ],
    rbind(x, x[4L, ])[c(5, 3, 4, 2, 1), ],
    cbind(b + c(0, 2, 2^48, 2^48)),
    cbind(c(0.1 + 0.2, 0.3, 0.4, 0.4))
  )
  for (data in cases) {
    for (rows in list(seq_len(nrow(data)), rev(seq_len(nrow(data))))) {
      input <- data[rows, , drop = FALSE]
      fit <- cuda_ml_agglomerative_clustering(input, 3L, "manhattan")
      ref <- cutree(hclust(dist(input, "manhattan"), method = "single"), 3L)
      expect_identical(
        outer(fit$labels, fit$labels, "=="),
        outer(ref, ref, "==")
      )
    }
  }
})

test_that("Manhattan rescaling preserves adjacent single-precision values", {
  for (offset in c(0, 4, 20)) {
    x <- cbind(c(offset, offset + 1, 1e8, 1e8 + 8, 1.8e8))
    fit <- cuda_ml_agglomerative_clustering(x, 4L, "manhattan")
    expect_identical(which(fit$labels == fit$labels[1L]), c(1L, 2L))
  }
})

test_that("Manhattan linkage keeps adjacent floats distinct near short edges", {
  e <- 2^-23
  # Adding the original offset after expansion can merge the first pair.
  # At a smaller offset, subtracting it can have the same effect.
  for (first in list(
    c(1.875, 1.875 + e, 1.5 + e, 1.5 + e, 2^28),
    c(1.875, 1.875 + e, 0.5 + e / 2, 0.5 + e / 2, 2^30)
  )) {
    x <- cbind(first, e * c(0, 1 / 4, 0, 1 / 2, 0))
    # Rows 3 and 4 are e/2 apart. Rows 1 and 2 are 5e/4 apart.
    for (sign in c(1, -1)) {
      fit <- cuda_ml_agglomerative_clustering(sign * x, 4L, "manhattan")
      expect_identical(which(fit$labels == fit$labels[3L]), c(3L, 4L))
    }
  }
})

test_that("cosine linkage groups proportional vectors", {
  x <- cbind(1, 0.3 + c(0, 1, 0, 1)) * c(1, 1, 3, 7)
  fit <- cuda_ml_agglomerative_clustering(x, n_clusters = 2L, metric = "cosine")
  expect_identical(fit$labels == fit$labels[1L], c(TRUE, FALSE, TRUE, FALSE))
})

test_that("cosine linkage handles roundoff in a constant unit coordinate", {
  inputs <- list(
    cbind(1, c(1.3, -1.3, 1.3, -1.3)) * c(1, 1, 7, 1),
    cbind(1, 0.7, c(0.05, -0.05, 0.05, -0.05)) * 1:4
  )
  for (x in inputs) {
    fit <- cuda_ml_agglomerative_clustering(x, metric = "cosine")
    expect_identical(fit$labels == fit$labels[1L], c(TRUE, FALSE, TRUE, FALSE))
  }
})

test_that("Manhattan linkage handles roundoff beside an exact duplicate", {
  # The ratio of these two distances overflows even in double precision.
  x <- cbind(c(0, 1e-308, 1e37, 1e37))
  fit <- cuda_ml_agglomerative_clustering(x, metric = "manhattan")
  expect_identical(fit$labels == fit$labels[1L], c(TRUE, TRUE, FALSE, FALSE))

  for (other in c(1, 0.4, 0.32)) {
    x <- cbind(c(0.1 + 0.2, 0.3, other, other))
    for (scale in c(1, 1e200, -1e-200)) {
      fit <- cuda_ml_agglomerative_clustering(x * scale, metric = "manhattan")
      expect_identical(
        fit$labels == fit$labels[1L],
        c(TRUE, TRUE, FALSE, FALSE)
      )
    }
  }

  # These last two rows coincide only after conversion to single precision.
  x <- cbind(c(0.1 + 0.2, 0.3, 0.4, 0.4 + .Machine$double.eps))
  fit <- cuda_ml_agglomerative_clustering(x, metric = "manhattan")
  expect_identical(fit$labels == fit$labels[1L], c(TRUE, TRUE, FALSE, FALSE))

  # The same difference is meaningful when the entire range is tiny.
  x <- cbind(c(0.1 + 0.2, 0.3, rep(0.3 + .Machine$double.eps, 2)))
  fit <- cuda_ml_agglomerative_clustering(
    x,
    n_clusters = 3L,
    metric = "manhattan"
  )
  expect_identical(which(fit$labels == fit$labels[3L]), c(3L, 4L))
})

test_that("cosine linkage separates nearly parallel directions", {
  for (offset in c(0, 1)) {
    x <- cbind(1, offset + c(0, 2^-28, 0, 2^-28))
    fit <- cuda_ml_agglomerative_clustering(
      x,
      n_clusters = 2L,
      metric = "cosine"
    )
    expect_identical(fit$labels == fit$labels[1L], c(TRUE, FALSE, TRUE, FALSE))
  }
})
