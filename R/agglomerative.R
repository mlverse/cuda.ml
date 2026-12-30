#' Perform single-linkage agglomerative clustering.
#'
#' Recursively merge the pair of clusters that minimally increases a given
#' linkage distance.
#'
#' @template model-with-numeric-input
#' @param n_clusters The number of clusters to find. Default: 2L.
#' @param metric Metric used for linkage computation. Must be one of
#'   \{"euclidean", "l1", "l2", "manhattan", "cosine"\}. Cosine distance
#'   requires a nonzero vector in every row of \code{x}. "knn"
#'   connectivity requires "euclidean" or its alias "l2". The backend uses
#'   Euclidean distances to join disconnected components. Default: "euclidean".
#' @param connectivity The type of connectivity matrix to compute. Must be one
#'   of \{"pairwise", "knn"\}. Default: "pairwise".
#'     - 'pairwise' will compute the entire fully-connected graph of pairwise
#'        distances between each set of points. This requires O(n^2) space.
#'        For Manhattan and cosine distances, cuda.ml builds the complete
#'        graph by requesting every neighbor.
#'     - 'knn' will sparsify the fully-connected connectivity matrix to save
#'       memory and enable much larger inputs. "n_neighbors" will control the
#'       amount of memory used and the graph will be connected automatically in
#'       the event "n_neighbors" was not large enough to connect it.
#' @param n_neighbors The offset added to \code{floor(log2(nrow(x)))} to
#'   determine the number of neighbors when \code{connectivity} is "knn".
#'   The count is capped at the number of rows. Default: 15L.
#'
#' @details The backend computes distances in single precision. For Manhattan
#'   and cosine linkage, cuda.ml removes common offsets and rescales the
#'   coordinates in double precision first. When values span a wide range,
#'   small differences can still disappear in single precision and cause ties.
#'   On RAPIDS 26.06, several distances that are very small relative to the
#'   largest distance can prevent the backend from constructing the minimum
#'   spanning tree. This can happen even when all rows are distinct.
#'
#' @return A clustering object with the following attributes:
#'   "n_clusters": The number of clusters found by the algorithm.
#'   "children": The children of each non-leaf node. Values less than
#'     \code{nrow(x)} correspond to leaves of the tree which are the original
#'     samples. \code{children[i + 1][1]} and \code{children[i + 1][2]} were
#'     merged to form node \code{(nrow(x) + i)} in the \code{i}-th iteration.
#'   "labels": cluster label of each data point.
#'
#' @examples
#'
#' library(cuda.ml)
#' if (interactive() && cuda_ml_backend_info()$runtime_installed) {
#'   library(MASS)
#'   library(purrr)
#'
#'   set.seed(0)
#'
#'   gen_pts <- function() {
#'     centers <- list(c(1000, 1000), c(-1000, -1000), c(-1000, 1000))
#'     pts <- centers |>
#'       map(\(center) mvrnorm(50, mu = center, Sigma = diag(2)))
#'
#'     do.call(rbind, pts)
#'   }
#'
#'   clust <- cuda_ml_agglomerative_clustering(
#'     x = gen_pts(),
#'     metric = "euclidean",
#'     n_clusters = 3
#'   )
#'
#'   print(clust$labels)
#' }
#' @export
cuda_ml_agglomerative_clustering <- function(
  x,
  n_clusters = 2L,
  metric = c("euclidean", "l1", "l2", "manhattan", "cosine"),
  connectivity = c("pairwise", "knn"),
  n_neighbors = 15L
) {
  metric <- match.arg(metric)
  connectivity <- match.arg(connectivity)
  if (connectivity == "knn" && !metric %in% c("euclidean", "l2")) {
    stop('With "knn" connectivity, use "euclidean" or "l2".', call. = FALSE)
  }
  x <- as.matrix(x)
  if (metric == "cosine") {
    # Squared L2 between unit vectors is twice their cosine distance.
    # Scale first so the norms stay in range even for very large or tiny rows.
    scales <- apply(abs(x), 1L, max)
    if (any(scales == 0)) {
      stop("Cosine distance is undefined for zero vectors.", call. = FALSE)
    }
    x <- x / scales
    x <- x / sqrt(rowSums(x * x))
  }

  # Use direct differences (L2Unexpanded) for cosine to avoid cancellation
  # when the dot product of two nearly parallel unit vectors rounds to one.
  distance <- switch(
    metric,
    euclidean = 1L,
    l2 = 1L,
    l1 = 3L,
    manhattan = 3L,
    cosine = 4L
  )
  if (distance != 1L) {
    bounds <- apply(x, 2L, range)
    origin <- if (metric == "cosine") {
      # Center unit vectors symmetrically. Tiny residuals at a range endpoint
      # can break the 26.06 spanning tree for proportional vectors.
      colMeans(bounds)
    } else {
      # Remove common offsets without moving small L1 coordinates away from zero.
      pmin(pmax(0, bounds[1L, ]), bounds[2L, ])
    }
    x <- sweep(x, 2L, origin, "-")
    span <- pmax(bounds[2L, ] - origin, origin - bounds[1L, ])
    scale <- max(span)
    if (scale > 0) {
      if (metric == "cosine") {
        # Normalizing proportional rows can introduce tiny residuals even
        # in a constant unit coordinate.
        roundoff <- 2 * .Machine$double.eps * abs(origin)
        tolerance <- pmin(roundoff, 2^-23 * scale)
        x[sweep(abs(x), 2L, tolerance, "<=")] <- 0
      }

      # A power-of-two divisor preserves adjacent floats. For Manhattan
      # distances, put the largest coordinate below 2^126 / ncol(x).
      # The sum of absolute differences then fits below 2^127, leaving
      # room for rounding and the spanning tree's tie-breaking adjustment.
      exponent <- floor(log2(scale))
      if (distance == 3L) {
        exponent <- exponent - 125 + ceiling(log2(ncol(x)))
      }
      divisor <- 2^max(exponent, .Machine$double.min.exp)
      x <- x / divisor

      if (distance == 3L) {
        # Adding the correction before scaling can overflow a finite input.
        offset <- manhattan_centering_offset(origin, span)
        x <- shift_manhattan_coordinates(x, offset / divisor)
      }
    }
    # cuVS's dense linkage kernel only accepts L2. An offset of n gives
    # the complete neighbor graph for all other pairwise metrics.
    connectivity <- "knn"
    n_neighbors <- nrow(x)
  }

  .agglomerative_clustering(
    x = x,
    pairwise_conn = identical(connectivity, "pairwise"),
    metric = distance,
    n_neighbors = as.integer(n_neighbors),
    n_clusters = as.integer(n_clusters)
  )
}

# Subtracting floats within a factor of two is exact. For wider ranges,
# align the shift to a float step at the far end so that subtracting half
# a step cannot collapse adjacent floats.
manhattan_centering_offset <- function(origin, span) {
  step <- 2^(floor(log2(span)) - 23)
  wide <- span > abs(origin) & step > 0
  shift <- origin
  shift[wide] <- round(origin[wide] / step[wide]) * step[wide]
  origin - shift
}

# On RAPIDS 26.06 two very short edges, including a possible zero edge,
# can break the spanning tree. Preserve the order of those edges and ties.
shift_manhattan_coordinates <- function(x, offset) {
  shifted <- x
  if (any(offset != 0)) {
    shifted <- sweep(x, 2L, offset, "+")
  }
  float_eps <- 2^-23
  scale <- max(abs(x))
  if (!any(x != 0 & abs(x) <= float_eps^2 * scale)) {
    return(shifted)
  }

  # Find whole rows that would coincide at backend precision if we
  # ignored the small coordinates. Keep those coordinates in the fit.
  margin <- float_eps / 16
  small <- abs(x) <= margin * scale
  projected <- shifted
  projected[small] <- offset[col(x)[small]]
  bytes <- writeBin(as.vector(projected), raw(), size = 4L)
  projected[] <- readBin(bytes, numeric(), length(x), size = 4L)
  shared <- duplicated(projected)
  if (sum(shared) < 2L) {
    return(shifted)
  }

  # The smallest remaining step bounds the distance between different
  # projected rows. Expand close pairs by the same power of two, leaving
  # their total displacement well below a float rounding step at that gap.
  gap <- min(apply(projected, 2L, function(values) {
    min(c(Inf, diff(sort(unique(values)))))
  }))

  # L1 sums differences across columns. Give the small coordinates their
  # own columns and align them at their own scale. Adding the original
  # offset after expansion can round distinct values to the same float.
  residual <- x * small
  span <- apply(abs(residual), 2L, max)
  correction <- manhattan_centering_offset(offset, span)
  residual[small] <- residual[small] + correction[col(x)[small]]

  # Scale in two steps since the ratio itself can overflow.
  largest <- max(rowSums(abs(residual)))
  unit <- 2^ceiling(log2(largest))
  target <- 2^floor(log2(margin * gap))
  if (unit >= target) {
    return(shifted)
  }
  paired <- shared | duplicated(projected, fromLast = TRUE)
  shifted[paired, ] <- projected[paired, ]
  residual[!paired, ] <- 0
  cbind(shifted, residual[, span > 0, drop = FALSE] / unit * target)
}
