.cuda_ml_state <- new.env(parent = emptyenv())

cuda_ml_backend_metadata <- function(pkgname = "cuda.ml") {
  path <- system.file("cuda-ml-backend.dcf", package = pkgname)
  if (!nzchar(path)) {
    stop(
      "The cuda.ml backend manifest is missing from this installation.",
      call. = FALSE
    )
  }

  metadata <- read.dcf(path)
  required <- c(
    "Schema",
    "Backend",
    "Build-Mode",
    "CUDA",
    "RAPIDS",
    "nvForest",
    "Treelite",
    "Platform",
    "Minimum-glibc",
    "Minimum-Driver",
    "Architectures"
  )
  if (nrow(metadata) != 1L || !all(required %in% colnames(metadata))) {
    stop("The cuda.ml backend manifest is invalid.", call. = FALSE)
  }
  metadata <- metadata[1L, , drop = TRUE]
  if (
    !identical(unname(metadata[["Schema"]]), "3") ||
      !identical(unname(metadata[["Backend"]]), "download") ||
      !identical(unname(metadata[["Build-Mode"]]), "release")
  ) {
    stop("The cuda.ml backend manifest is invalid.", call. = FALSE)
  }
  metadata
}

#' Report native-backend metadata
#'
#' Performs cheap, read-only cache and inventory checks for routine inspection.
#' It reports whether the selected backend cache is complete, but does not
#' verify every recorded hash or native registration. It does not create or
#' modify the cache, access the network, inspect an NVIDIA GPU or driver, or
#' load native code.
#'
#' Once a backend is loaded, its selection and library versions stay fixed
#' in that R session, even if another session changes the shared cache.
#'
#' Use \code{cuda_ml_runtime_audit()} when an explicit deep integrity check is
#' needed. The audit recomputes recorded hashes, validates native registration,
#' and, for the complete downloaded backend, validates the managed-runtime
#' dependency closure.
#'
#' @return A named list describing the selected backend, pinned library
#'   versions, cache status, and CPU-only nvForest backend status.
#' @seealso \code{\link{cuda_ml_runtime_audit}()}
#' @export
cuda_ml_backend_info <- function() {
  metadata <- .cuda_ml_state$metadata
  value <- function(name) {
    result <- unname(metadata[[name]])
    if (nzchar(result)) result else NA_character_
  }
  selection <- cuda_ml_backend_selection()
  backend <- value("Backend")
  build_mode <- value("Build-Mode")
  architectures <- value("Architectures")
  runtime_installed <- FALSE
  runtime_path <- NA_character_
  if (identical(selection$backend, "source")) {
    backend <- "source"
    build_mode <- "local"
    versions <- cuda_ml_source_versions()
    metadata[names(versions)] <- versions
    backend_available <- nzchar(system.file("backend-src", package = "cuda.ml"))
    architectures <- character()
    if (cuda_ml_supported_platform()) {
      candidate_backend <- cuda_ml_source_backend_path(selection$source_hash)
      runtime_installed <- cuda_ml_source_backend_complete(
        candidate_backend,
        selection$source_hash
      )
      if (runtime_installed) {
        runtime_path <- candidate_backend
        source_metadata <- cuda_ml_complete_metadata(candidate_backend)
        architectures <- strsplit(
          unname(source_metadata[["Architectures"]]),
          ";",
          fixed = TRUE
        )[[1L]]
      }
    }
  } else {
    release <- cuda_ml_backend_release(required = FALSE)
    backend_available <- !is.null(release)
    if (backend_available && cuda_ml_supported_platform()) {
      runtime_identity <- cuda_ml_runtime_identity()
      candidate_runtime <- cuda_ml_runtime_path(runtime_identity)
      backend_identity <- cuda_ml_backend_identity(release)
      candidate_backend <- cuda_ml_backend_cache_path(
        runtime_identity,
        backend_identity
      )
      runtime_installed <- cuda_ml_runtime_complete(
        candidate_runtime,
        runtime_identity
      ) &&
        cuda_ml_backend_complete(
          candidate_backend,
          runtime_identity,
          backend_identity
        )
      if (runtime_installed) {
        runtime_path <- candidate_runtime
      }
    }
  }
  if (length(architectures) == 1L) {
    if (is.na(architectures)) {
      architectures <- character()
    } else {
      architectures <- strsplit(architectures, ";", fixed = TRUE)[[1L]]
    }
  }

  nvforest_cpu_release <- cuda_ml_nvforest_cpu_backend_release(
    required = FALSE
  )
  nvforest_cpu_backend_available <- !is.null(nvforest_cpu_release)
  nvforest_cpu_runtime_installed <- FALSE
  nvforest_cpu_runtime_path <- NA_character_
  if (nvforest_cpu_backend_available && cuda_ml_supported_platform()) {
    nvforest_cpu_identity <- cuda_ml_nvforest_cpu_backend_identity(
      nvforest_cpu_release
    )
    candidate <- cuda_ml_nvforest_cpu_backend_path(nvforest_cpu_identity)
    nvforest_cpu_runtime_installed <- cuda_ml_nvforest_cpu_backend_complete(
      candidate,
      nvforest_cpu_identity
    )
    if (nvforest_cpu_runtime_installed) {
      nvforest_cpu_runtime_path <- candidate
    }
  }

  list(
    package_version = as.character(utils::packageVersion("cuda.ml")),
    backend = backend,
    build_mode = build_mode,
    backend_available = backend_available,
    r_version = cuda_ml_r_version(),
    cuda_version = value("CUDA"),
    rapids_version = value("RAPIDS"),
    nvforest_version = value("nvForest"),
    treelite_version = value("Treelite"),
    platform = value("Platform"),
    minimum_glibc = value("Minimum-glibc"),
    minimum_driver = {
      driver <- value("Minimum-Driver")
      if (is.na(driver)) NA_integer_ else as.integer(driver)
    },
    architectures = architectures,
    runtime_installed = runtime_installed,
    runtime_path = runtime_path,
    backend_loaded = !is.null(.cuda_ml_state$dll),
    nvforest_cpu_backend_available = nvforest_cpu_backend_available,
    nvforest_cpu_runtime_installed = nvforest_cpu_runtime_installed,
    nvforest_cpu_runtime_path = nvforest_cpu_runtime_path,
    nvforest_cpu_backend_loaded = !is.null(
      .cuda_ml_state$nvforest_cpu_dll
    )
  )
}

cuda_ml_native_symbols <- function(pkgname = "cuda.ml") {
  path <- system.file("native-symbols.txt", package = pkgname)
  if (!nzchar(path)) {
    stop(
      "The cuda.ml native-symbol manifest is missing from this installation.",
      call. = FALSE
    )
  }

  symbols <- tryCatch(
    utils::read.delim(
      path,
      stringsAsFactors = FALSE,
      check.names = FALSE,
      colClasses = c("character", "integer")
    ),
    error = function(e) NULL
  )
  valid <- !is.null(symbols) &&
    identical(names(symbols), c("symbol", "arity")) &&
    nrow(symbols) > 0L &&
    all(grepl("^_cuda_ml_[[:alnum:]_]+$", symbols$symbol)) &&
    !anyDuplicated(symbols$symbol) &&
    all(symbols$arity >= 0L)
  if (!valid) {
    stop("The cuda.ml native-symbol manifest is invalid.", call. = FALSE)
  }
  symbols
}

cuda_ml_nvforest_cpu_native_symbols <- function(pkgname = "cuda.ml") {
  path <- system.file("nvforest-native-symbols.txt", package = pkgname)
  if (!nzchar(path)) {
    stop(
      "The CPU-only nvForest native-symbol manifest is missing from this installation.",
      call. = FALSE
    )
  }

  symbols <- tryCatch(
    utils::read.delim(
      path,
      stringsAsFactors = FALSE,
      check.names = FALSE,
      colClasses = c("character", "integer")
    ),
    error = function(e) NULL
  )
  valid <- !is.null(symbols) &&
    identical(names(symbols), c("symbol", "arity")) &&
    nrow(symbols) > 0L &&
    all(grepl("^_cuda_ml_nvforest_[[:alnum:]_]+$", symbols$symbol)) &&
    !anyDuplicated(symbols$symbol) &&
    all(symbols$arity >= 0L)
  if (!valid) {
    stop(
      "The CPU-only nvForest native-symbol manifest is invalid.",
      call. = FALSE
    )
  }
  symbols
}

cuda_ml_cache_dir <- function() {
  cache <- Sys.getenv("CUDA_ML_CACHE_DIR", unset = "")
  if (!nzchar(cache)) {
    cache <- tools::R_user_dir("cuda.ml", "cache")
  }
  normalizePath(path.expand(cache), mustWork = FALSE)
}

cuda_ml_r_version <- function() {
  paste(
    R.version$major,
    strsplit(R.version$minor, ".", fixed = TRUE)[[1L]][[1L]],
    sep = "."
  )
}

cuda_ml_glibc_version <- function() {
  output <- suppressWarnings(tryCatch(
    system2("getconf", "GNU_LIBC_VERSION", stdout = TRUE, stderr = FALSE),
    error = function(e) character()
  ))
  match <- regexec("^glibc ([0-9]+[.][0-9]+)$", output)
  values <- regmatches(output, match)
  if (length(values) != 1L || length(values[[1L]]) != 2L) {
    return(NA_character_)
  }
  values[[1L]][[2L]]
}

cuda_ml_supported_platform <- function() {
  sysinfo <- Sys.info()
  if (
    !identical(unname(sysinfo[["sysname"]]), "Linux") ||
      !unname(sysinfo[["machine"]]) %in% c("x86_64", "amd64")
  ) {
    return(FALSE)
  }
  glibc <- cuda_ml_glibc_version()
  !is.na(glibc) &&
    base::package_version(glibc) >=
      base::package_version(.cuda_ml_state$metadata[["Minimum-glibc"]])
}

cuda_ml_platform <- function() {
  if (!cuda_ml_supported_platform()) {
    stop(
      "The cuda.ml native backend requires Linux x86_64 with glibc ",
      .cuda_ml_state$metadata[["Minimum-glibc"]],
      " or newer.",
      call. = FALSE
    )
  }
  unname(.cuda_ml_state$metadata[["Platform"]])
}

cuda_ml_runtime_manifest <- function() {
  platform <- cuda_ml_platform()
  manifest_path <- system.file(
    "runtime",
    paste0(platform, ".tsv"),
    package = "cuda.ml"
  )
  metadata_path <- system.file(
    "runtime",
    "runtime.dcf",
    package = "cuda.ml"
  )
  if (!nzchar(manifest_path) || !nzchar(metadata_path)) {
    stop(
      "The cuda.ml runtime lock is missing from this installation.",
      call. = FALSE
    )
  }

  manifest <- utils::read.delim(
    manifest_path,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
  required <- c(
    "component",
    "package",
    "version",
    "filename",
    "url",
    "sha256",
    "size",
    "extract_regex"
  )
  stopifnot(identical(names(manifest), required), nrow(manifest) > 0L)

  metadata <- read.dcf(metadata_path)
  required_metadata <- c(
    "Schema",
    "CUDA",
    "CUDA-Toolkit",
    "RAPIDS",
    "nvForest",
    "Platform",
    "Minimum-Driver"
  )
  stopifnot(
    nrow(metadata) == 1L,
    all(required_metadata %in% colnames(metadata))
  )
  metadata <- metadata[1L, , drop = TRUE]
  stopifnot(
    metadata[["Schema"]] %in% c("2", "3"),
    identical(unname(metadata[["Platform"]]), platform)
  )
  if (metadata[["Schema"]] == "2") {
    old <- metadata[["NVRTC-Needed-Old"]]
    new <- metadata[["NVRTC-Needed-New"]]
    stopifnot(
      nzchar(old),
      nzchar(new),
      identical(basename(old), old),
      identical(basename(new), new),
      !identical(old, new)
    )
  }
  list(
    path = manifest_path,
    metadata_path = metadata_path,
    data = manifest,
    metadata = metadata
  )
}

cuda_ml_backend_catalog <- function() {
  platform <- unname(.cuda_ml_state$metadata[["Platform"]])
  path <- system.file(
    "backends",
    paste0(platform, ".tsv"),
    package = "cuda.ml"
  )
  if (!nzchar(path)) {
    stop("The cuda.ml backend catalog is missing.", call. = FALSE)
  }
  catalog <- tryCatch(
    utils::read.delim(
      path,
      stringsAsFactors = FALSE,
      check.names = FALSE,
      colClasses = c(
        "character",
        "character",
        "character",
        "character",
        "numeric",
        "character",
        "character"
      )
    ),
    error = function(e) NULL
  )
  required <- c(
    "r_version",
    "package_version",
    "filename",
    "url",
    "size",
    "sha256",
    "backend_sha256"
  )
  valid <- !is.null(catalog) &&
    identical(names(catalog), required) &&
    !anyDuplicated(catalog$r_version) &&
    all(grepl("^[0-9]+[.][0-9]+$", catalog$r_version)) &&
    all(grepl("^[0-9]+([.-][0-9]+)+$", catalog$package_version)) &&
    all(nzchar(catalog$filename)) &&
    all(basename(catalog$filename) == catalog$filename) &&
    all(endsWith(catalog$filename, ".tar.gz")) &&
    all(startsWith(catalog$url, "https://")) &&
    all(endsWith(catalog$url, paste0("/", catalog$filename))) &&
    all(catalog$size > 0) &&
    all(grepl("^[[:xdigit:]]{64}$", catalog$sha256)) &&
    all(grepl("^[[:xdigit:]]{64}$", catalog$backend_sha256))
  if (!valid) {
    stop("The cuda.ml backend catalog is invalid.", call. = FALSE)
  }
  catalog
}

cuda_ml_backend_release <- function(required = TRUE) {
  catalog <- cuda_ml_backend_catalog()
  release <- catalog[catalog$r_version == cuda_ml_r_version(), , drop = FALSE]
  if (!nrow(release)) {
    if (!required) {
      return(NULL)
    }
    stop(
      "No prebuilt cuda.ml backend is published for R ",
      cuda_ml_r_version(),
      " on ",
      .cuda_ml_state$metadata[["Platform"]],
      ".",
      call. = FALSE
    )
  }
  stopifnot(nrow(release) == 1L)
  release
}

cuda_ml_nvforest_cpu_backend_catalog <- function() {
  platform <- unname(.cuda_ml_state$metadata[["Platform"]])
  path <- system.file(
    "nvforest-backends",
    paste0(platform, "-nvforest-cpu.tsv"),
    package = "cuda.ml"
  )
  if (!nzchar(path)) {
    stop(
      "The CPU-only nvForest backend catalog is missing.",
      call. = FALSE
    )
  }
  catalog <- tryCatch(
    utils::read.delim(
      path,
      stringsAsFactors = FALSE,
      check.names = FALSE,
      colClasses = c(
        "character",
        "character",
        "character",
        "character",
        "numeric",
        "character",
        "character"
      )
    ),
    error = function(e) NULL
  )
  required <- c(
    "r_version",
    "package_version",
    "filename",
    "url",
    "size",
    "sha256",
    "backend_sha256"
  )
  valid <- !is.null(catalog) &&
    identical(names(catalog), required) &&
    !anyDuplicated(catalog$r_version) &&
    all(grepl("^[0-9]+[.][0-9]+$", catalog$r_version)) &&
    all(grepl("^[0-9]+([.-][0-9]+)+$", catalog$package_version)) &&
    all(nzchar(catalog$filename)) &&
    all(basename(catalog$filename) == catalog$filename) &&
    all(endsWith(catalog$filename, ".tar.gz")) &&
    all(startsWith(catalog$url, "https://")) &&
    all(endsWith(catalog$url, paste0("/", catalog$filename))) &&
    all(catalog$size > 0) &&
    all(grepl("^[[:xdigit:]]{64}$", catalog$sha256)) &&
    all(grepl("^[[:xdigit:]]{64}$", catalog$backend_sha256))
  if (!valid) {
    stop(
      "The CPU-only nvForest backend catalog is invalid.",
      call. = FALSE
    )
  }
  catalog
}

cuda_ml_nvforest_cpu_backend_release <- function(required = TRUE) {
  catalog <- cuda_ml_nvforest_cpu_backend_catalog()
  release <- catalog[
    catalog$r_version == cuda_ml_r_version(),
    ,
    drop = FALSE
  ]
  if (!nrow(release)) {
    if (!required) {
      return(NULL)
    }
    stop(
      "No prebuilt CPU-only nvForest backend is published for R ",
      cuda_ml_r_version(),
      " on ",
      .cuda_ml_state$metadata[["Platform"]],
      ".",
      call. = FALSE
    )
  }
  stopifnot(nrow(release) == 1L)
  release
}

cuda_ml_hash_file <- function(path) {
  unname(digest::digest(file = path, algo = "sha256", serialize = FALSE))
}

cuda_ml_runtime_identity <- function() {
  manifest <- cuda_ml_runtime_manifest()
  if (
    !identical(
      unname(.cuda_ml_state$metadata[["CUDA"]]),
      unname(manifest$metadata[["CUDA-Toolkit"]])
    ) ||
      !identical(
        unname(.cuda_ml_state$metadata[["RAPIDS"]]),
        unname(manifest$metadata[["RAPIDS"]])
      ) ||
      !identical(
        unname(.cuda_ml_state$metadata[["nvForest"]]),
        unname(manifest$metadata[["nvForest"]])
      )
  ) {
    stop(
      "The cuda.ml backend lock does not match its managed runtime lock.",
      call. = FALSE
    )
  }

  lock_hashes <- vapply(
    c(manifest$path, manifest$metadata_path),
    cuda_ml_hash_file,
    character(1)
  )
  list(
    manifest = manifest,
    runtime_hash = unname(digest::digest(
      paste(lock_hashes, collapse = ":"),
      algo = "sha256",
      serialize = FALSE
    ))
  )
}

cuda_ml_backend_identity <- function(release = cuda_ml_backend_release()) {
  list(
    release = release,
    backend_hash = unname(release[["sha256"]]),
    backend_dso_hash = unname(release[["backend_sha256"]]),
    r_version = cuda_ml_r_version()
  )
}

cuda_ml_nvforest_cpu_backend_identity <- function(
  release = cuda_ml_nvforest_cpu_backend_release()
) {
  list(
    release = release,
    backend_hash = unname(release[["sha256"]]),
    backend_dso_hash = unname(release[["backend_sha256"]]),
    r_version = cuda_ml_r_version()
  )
}

cuda_ml_backend_url <- function(backend_identity) {
  mirror <- Sys.getenv("CUDA_ML_BACKEND_MIRROR", unset = "")
  if (!nzchar(mirror)) {
    return(unname(backend_identity$release[["url"]]))
  }
  if (
    !startsWith(mirror, "https://") &&
      !startsWith(mirror, "file://")
  ) {
    stop(
      "CUDA_ML_BACKEND_MIRROR must be an https:// or file:// URL.",
      call. = FALSE
    )
  }
  paste0(
    sub("/+$", "", mirror),
    "/",
    backend_identity$release[["filename"]]
  )
}

cuda_ml_nvforest_cpu_backend_url <- function(backend_identity) {
  mirror <- Sys.getenv("CUDA_ML_BACKEND_MIRROR", unset = "")
  if (!nzchar(mirror)) {
    return(unname(backend_identity$release[["url"]]))
  }
  if (!startsWith(mirror, "https://") && !startsWith(mirror, "file://")) {
    stop(
      "CUDA_ML_BACKEND_MIRROR must be an https:// or file:// URL.",
      call. = FALSE
    )
  }
  paste0(
    sub("/+$", "", mirror),
    "/",
    backend_identity$release[["filename"]]
  )
}

cuda_ml_runtime_path <- function(identity) {
  file.path(
    cuda_ml_cache_dir(),
    "runtime-v3",
    cuda_ml_platform(),
    identity$runtime_hash
  )
}

cuda_ml_backend_asset_path <- function(backend_identity) {
  file.path(
    cuda_ml_cache_dir(),
    "backend-assets-v1",
    cuda_ml_platform(),
    paste0("r-", backend_identity$r_version),
    backend_identity$backend_hash
  )
}

cuda_ml_backend_cache_path <- function(runtime_identity, backend_identity) {
  file.path(
    cuda_ml_cache_dir(),
    "backends-v3",
    cuda_ml_platform(),
    paste0("r-", backend_identity$r_version),
    backend_identity$backend_hash,
    runtime_identity$runtime_hash
  )
}

cuda_ml_nvforest_cpu_backend_path <- function(backend_identity) {
  file.path(
    cuda_ml_cache_dir(),
    "nvforest-cpu-backends-v1",
    cuda_ml_platform(),
    paste0("r-", backend_identity$r_version),
    backend_identity$backend_hash
  )
}

cuda_ml_read_inventory <- function(path) {
  tryCatch(
    utils::read.delim(
      file.path(path, "inventory.tsv"),
      stringsAsFactors = FALSE,
      check.names = FALSE,
      colClasses = c("character", "numeric", "character", "character"),
      na.strings = character()
    ),
    error = function(e) NULL
  )
}

cuda_ml_inventory_complete <- function(path, audit = FALSE) {
  files <- cuda_ml_read_inventory(path)
  valid_library <- startsWith(files$file, "lib/") &
    dirname(files$file) == "lib" &
    basename(files$file) == sub("^lib/", "", files$file)
  valid_binary <- files$file == "bin/patchelf"
  if (
    is.null(files) ||
      !identical(names(files), c("file", "size", "sha256", "link")) ||
      !nrow(files) ||
      any(!(valid_library | valid_binary))
  ) {
    return(FALSE)
  }

  paths <- file.path(path, files$file)
  actual <- file.path(
    "lib",
    list.files(
      file.path(path, "lib"),
      full.names = FALSE,
      all.files = TRUE,
      no.. = TRUE
    )
  )
  if (file.exists(file.path(path, "bin", "patchelf"))) {
    actual <- c(actual, "bin/patchelf")
  }
  if (
    !identical(sort(actual), sort(files$file)) ||
      any(!file.exists(paths)) ||
      !identical(
        as.numeric(file.info(paths)[["size"]]),
        as.numeric(files$size)
      ) ||
      !identical(
        unname(vapply(paths, Sys.readlink, character(1))),
        unname(files$link)
      )
  ) {
    return(FALSE)
  }

  if (!audit) {
    return(TRUE)
  }
  regular <- !nzchar(files$link)
  identical(
    unname(vapply(paths[regular], cuda_ml_hash_file, character(1))),
    unname(files$sha256[regular])
  )
}

cuda_ml_complete_metadata <- function(path) {
  marker <- file.path(path, ".complete")
  inventory <- file.path(path, "inventory.tsv")
  if (!file.exists(marker) || !file.exists(inventory)) {
    return(NULL)
  }
  metadata <- tryCatch(read.dcf(marker), error = function(e) NULL)
  if (is.null(metadata) || nrow(metadata) != 1L) {
    return(NULL)
  }
  metadata[1L, , drop = TRUE]
}

cuda_ml_runtime_complete <- function(path, identity, audit = FALSE) {
  marker <- file.path(path, ".complete")
  inventory <- file.path(path, "inventory.tsv")
  patchelf <- file.path(path, "bin", "patchelf")
  if (
    !file.exists(marker) ||
      !file.exists(inventory) ||
      !file.exists(patchelf)
  ) {
    return(FALSE)
  }

  metadata <- cuda_ml_complete_metadata(path)
  fields <- c("Schema", "Runtime-SHA256", "Inventory-SHA256")
  if (is.null(metadata) || !all(fields %in% names(metadata))) {
    return(FALSE)
  }
  if (
    !identical(unname(metadata[["Schema"]]), "2") ||
      !identical(unname(metadata[["Runtime-SHA256"]]), identity$runtime_hash) ||
      !identical(
        unname(metadata[["Inventory-SHA256"]]),
        cuda_ml_hash_file(inventory)
      )
  ) {
    return(FALSE)
  }

  cuda_ml_inventory_complete(path, audit = audit)
}

cuda_ml_backend_complete <- function(
  path,
  runtime_identity,
  backend_identity,
  audit = FALSE
) {
  backend <- file.path(path, "lib", paste0("cuda.ml", .Platform$dynlib.ext))
  if (!file.exists(backend)) {
    return(FALSE)
  }

  metadata <- cuda_ml_complete_metadata(path)
  fields <- c(
    "Schema",
    "Runtime-SHA256",
    "Asset-SHA256",
    "Backend-SHA256",
    "Inventory-SHA256"
  )
  if (
    is.null(metadata) ||
      !all(fields %in% names(metadata)) ||
      !identical(unname(metadata[["Schema"]]), "3") ||
      !identical(
        unname(metadata[["Runtime-SHA256"]]),
        runtime_identity$runtime_hash
      ) ||
      !identical(
        unname(metadata[["Asset-SHA256"]]),
        backend_identity$backend_hash
      ) ||
      !identical(
        unname(metadata[["Backend-SHA256"]]),
        backend_identity$backend_dso_hash
      ) ||
      !identical(
        unname(metadata[["Inventory-SHA256"]]),
        cuda_ml_hash_file(file.path(path, "inventory.tsv"))
      )
  ) {
    return(FALSE)
  }
  cuda_ml_inventory_complete(path, audit = audit)
}

cuda_ml_backend_asset_complete <- function(
  path,
  backend_identity,
  audit = FALSE
) {
  backend <- file.path(path, "lib", paste0("cuda.ml", .Platform$dynlib.ext))
  metadata_path <- file.path(path, "lib", "backend.dcf")
  if (!file.exists(backend) || !file.exists(metadata_path)) {
    return(FALSE)
  }

  metadata <- cuda_ml_complete_metadata(path)
  fields <- c(
    "Schema",
    "Asset-SHA256",
    "Backend-SHA256",
    "Inventory-SHA256"
  )
  if (
    is.null(metadata) ||
      !all(fields %in% names(metadata)) ||
      !identical(unname(metadata[["Schema"]]), "3") ||
      !identical(
        unname(metadata[["Asset-SHA256"]]),
        backend_identity$backend_hash
      ) ||
      !identical(
        unname(metadata[["Backend-SHA256"]]),
        backend_identity$backend_dso_hash
      ) ||
      !identical(
        unname(metadata[["Inventory-SHA256"]]),
        cuda_ml_hash_file(file.path(path, "inventory.tsv"))
      )
  ) {
    return(FALSE)
  }
  cuda_ml_inventory_complete(path, audit = audit)
}

cuda_ml_nvforest_cpu_backend_complete <- function(
  path,
  backend_identity,
  audit = FALSE
) {
  backend <- file.path(
    path,
    "lib",
    paste0("cuda.ml.nvforest", .Platform$dynlib.ext)
  )
  metadata_path <- file.path(path, "lib", "backend.dcf")
  if (!file.exists(backend) || !file.exists(metadata_path)) {
    return(FALSE)
  }

  metadata <- cuda_ml_complete_metadata(path)
  fields <- c(
    "Schema",
    "Asset-SHA256",
    "Backend-SHA256",
    "Inventory-SHA256"
  )
  if (
    is.null(metadata) ||
      !all(fields %in% names(metadata)) ||
      !identical(unname(metadata[["Schema"]]), "1") ||
      !identical(
        unname(metadata[["Asset-SHA256"]]),
        backend_identity$backend_hash
      ) ||
      !identical(
        unname(metadata[["Backend-SHA256"]]),
        backend_identity$backend_dso_hash
      ) ||
      !identical(
        unname(metadata[["Inventory-SHA256"]]),
        cuda_ml_hash_file(file.path(path, "inventory.tsv"))
      )
  ) {
    return(FALSE)
  }
  cuda_ml_inventory_complete(path, audit = audit)
}

cuda_ml_download <- function(component, url, destination, size, sha256) {
  message(
    "Downloading ",
    component,
    " (",
    format(round(as.numeric(size) / 1024^2, 1), trim = TRUE),
    " MiB)"
  )
  old_timeout <- getOption("timeout")
  on.exit(options(timeout = old_timeout), add = TRUE)
  options(timeout = max(600, old_timeout))

  attempts <- 3L
  for (attempt in seq_len(attempts)) {
    unlink(destination, force = TRUE)
    if (attempt > 1L) {
      message(
        "Retrying ",
        component,
        " (attempt ",
        attempt,
        " of ",
        attempts,
        ")"
      )
    }
    status <- tryCatch(
      utils::download.file(url, destination, mode = "wb", quiet = FALSE),
      error = function(e) e
    )
    downloaded <- !inherits(status, "error") && identical(status, 0L)
    if (downloaded) {
      actual_size <- file.info(destination)[["size"]]
      size_matches <- identical(
        as.numeric(actual_size),
        as.numeric(size)
      )
      if (size_matches) {
        actual_hash <- cuda_ml_hash_file(destination)
        if (identical(actual_hash, sha256)) {
          return(invisible(destination))
        }
      }
    }
  }
  unlink(destination, force = TRUE)
  stop(
    "Failed to download and verify component '",
    component,
    "' after ",
    attempts,
    " attempts.",
    call. = FALSE
  )
}

cuda_ml_backend_archive_metadata <- function(path, backend_identity) {
  metadata <- tryCatch(read.dcf(path), error = function(e) NULL)
  required <- c(
    "Schema",
    "Package",
    "Package-Version",
    "R-Version",
    "Platform",
    "CUDA",
    "RAPIDS",
    "nvForest",
    "Treelite",
    "Backend-SHA256",
    "Source-Commit"
  )
  valid <- !is.null(metadata) &&
    nrow(metadata) == 1L &&
    identical(colnames(metadata), required)
  if (!valid) {
    stop("The downloaded cuda.ml backend metadata is invalid.", call. = FALSE)
  }
  metadata <- metadata[1L, , drop = TRUE]
  expected <- c(
    Schema = "1",
    Package = "cuda.ml",
    `Package-Version` = unname(
      backend_identity$release[["package_version"]]
    ),
    `R-Version` = backend_identity$r_version,
    Platform = unname(.cuda_ml_state$metadata[["Platform"]]),
    CUDA = unname(.cuda_ml_state$metadata[["CUDA"]]),
    RAPIDS = unname(.cuda_ml_state$metadata[["RAPIDS"]]),
    nvForest = unname(.cuda_ml_state$metadata[["nvForest"]]),
    Treelite = unname(.cuda_ml_state$metadata[["Treelite"]]),
    `Backend-SHA256` = backend_identity$backend_dso_hash
  )
  if (
    !identical(unname(metadata[names(expected)]), unname(expected)) ||
      !grepl("^[[:xdigit:]]{40}$", metadata[["Source-Commit"]])
  ) {
    stop(
      "The downloaded cuda.ml backend does not match this R package.",
      call. = FALSE
    )
  }
  metadata
}

cuda_ml_nvforest_cpu_archive_metadata <- function(path, backend_identity) {
  metadata <- tryCatch(read.dcf(path), error = function(e) NULL)
  required <- c(
    "Schema",
    "Package",
    "Backend",
    "Package-Version",
    "R-Version",
    "Platform",
    "nvForest",
    "Treelite",
    "Backend-SHA256",
    "Source-Commit"
  )
  valid <- !is.null(metadata) &&
    nrow(metadata) == 1L &&
    identical(colnames(metadata), required)
  if (!valid) {
    stop(
      "The downloaded CPU-only nvForest backend metadata is invalid.",
      call. = FALSE
    )
  }
  metadata <- metadata[1L, , drop = TRUE]
  expected <- c(
    Schema = "1",
    Package = "cuda.ml",
    Backend = "nvforest-cpu",
    `Package-Version` = unname(
      backend_identity$release[["package_version"]]
    ),
    `R-Version` = backend_identity$r_version,
    Platform = unname(.cuda_ml_state$metadata[["Platform"]]),
    nvForest = unname(.cuda_ml_state$metadata[["nvForest"]]),
    Treelite = unname(.cuda_ml_state$metadata[["Treelite"]]),
    `Backend-SHA256` = backend_identity$backend_dso_hash
  )
  if (
    !identical(unname(metadata[names(expected)]), unname(expected)) ||
      !grepl("^[[:xdigit:]]{40}$", metadata[["Source-Commit"]])
  ) {
    stop(
      "The downloaded CPU-only nvForest backend does not match this R package.",
      call. = FALSE
    )
  }
  metadata
}

cuda_ml_install_backend_asset <- function(backend_identity, final_path) {
  lock <- cuda_ml_acquire_lock(paste0(
    "backend-asset-",
    backend_identity$backend_hash
  ))
  on.exit(filelock::unlock(lock), add = TRUE)
  if (cuda_ml_backend_asset_complete(final_path, backend_identity)) {
    return(final_path)
  }

  dir.create(dirname(final_path), recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile(
    paste0(basename(final_path), "-staging-"),
    tmpdir = dirname(final_path)
  )
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE, force = TRUE), add = TRUE)

  release <- backend_identity$release
  archive <- file.path(staging, release[["filename"]])
  cuda_ml_download(
    paste0("cuda.ml backend for R ", backend_identity$r_version),
    cuda_ml_backend_url(backend_identity),
    archive,
    release[["size"]],
    release[["sha256"]]
  )

  expected <- c("backend.dcf", paste0("cuda.ml", .Platform$dynlib.ext))
  files <- tryCatch(utils::untar(archive, list = TRUE), error = function(e) {
    NULL
  })
  if (is.null(files) || !identical(sort(files), sort(expected))) {
    stop("The downloaded cuda.ml backend archive is invalid.", call. = FALSE)
  }
  extract <- file.path(staging, "extract")
  dir.create(extract)
  utils::untar(archive, files = expected, exdir = extract)
  metadata_path <- file.path(extract, "backend.dcf")
  backend <- file.path(extract, paste0("cuda.ml", .Platform$dynlib.ext))
  cuda_ml_backend_archive_metadata(metadata_path, backend_identity)
  if (
    !cuda_ml_is_elf(backend) ||
      !identical(cuda_ml_hash_file(backend), backend_identity$backend_dso_hash)
  ) {
    stop("The downloaded cuda.ml backend library is invalid.", call. = FALSE)
  }

  libdir <- file.path(staging, "lib")
  dir.create(libdir)
  copied <- file.copy(
    c(metadata_path, backend),
    file.path(libdir, basename(c(metadata_path, backend))),
    copy.mode = TRUE,
    copy.date = TRUE
  )
  if (!all(copied)) {
    stop("Unable to stage the downloaded cuda.ml backend.", call. = FALSE)
  }
  unlink(archive, force = TRUE)
  unlink(extract, recursive = TRUE, force = TRUE)
  inventory <- cuda_ml_write_inventory(staging)
  cuda_ml_write_backend_asset_complete(
    staging,
    backend_identity,
    cuda_ml_hash_file(inventory)
  )

  if (dir.exists(final_path)) {
    unlink(final_path, recursive = TRUE, force = TRUE)
  }
  if (!file.rename(staging, final_path)) {
    stop("Unable to publish the downloaded cuda.ml backend.", call. = FALSE)
  }
  final_path
}

cuda_ml_nvforest_cpu_archive_files <- function(files) {
  backend <- paste0("cuda.ml.nvforest", .Platform$dynlib.ext)
  license <- "THIRD-PARTY-LICENSES.txt"
  required <- c("backend.dcf", backend, license)
  if (!identical(sort(files), sort(required))) {
    stop(
      "The downloaded CPU-only nvForest backend archive is invalid.",
      call. = FALSE
    )
  }
  files
}

cuda_ml_install_nvforest_cpu_backend <- function(
  backend_identity,
  final_path
) {
  lock <- cuda_ml_acquire_lock(paste0(
    "nvforest-cpu-backend-",
    backend_identity$backend_hash
  ))
  on.exit(filelock::unlock(lock), add = TRUE)
  if (cuda_ml_nvforest_cpu_backend_complete(final_path, backend_identity)) {
    return(final_path)
  }

  dir.create(dirname(final_path), recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile(
    paste0(basename(final_path), "-staging-"),
    tmpdir = dirname(final_path)
  )
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE, force = TRUE), add = TRUE)

  release <- backend_identity$release
  archive <- file.path(staging, release[["filename"]])
  cuda_ml_download(
    paste0("CPU-only nvForest backend for R ", backend_identity$r_version),
    cuda_ml_nvforest_cpu_backend_url(backend_identity),
    archive,
    release[["size"]],
    release[["sha256"]]
  )

  files <- tryCatch(utils::untar(archive, list = TRUE), error = function(e) {
    NULL
  })
  if (is.null(files)) {
    stop(
      "The downloaded CPU-only nvForest backend archive is invalid.",
      call. = FALSE
    )
  }
  files <- cuda_ml_nvforest_cpu_archive_files(files)
  libdir <- file.path(staging, "lib")
  dir.create(libdir)
  utils::untar(archive, files = files, exdir = libdir)
  unlink(archive, force = TRUE)

  metadata_path <- file.path(libdir, "backend.dcf")
  license_path <- file.path(libdir, "THIRD-PARTY-LICENSES.txt")
  backend <- file.path(
    libdir,
    paste0("cuda.ml.nvforest", .Platform$dynlib.ext)
  )
  license_info <- file.info(license_path)
  if (
    !file.exists(license_path) ||
      is.na(license_info[["isdir"]]) ||
      license_info[["isdir"]] ||
      license_info[["size"]] <= 0 ||
      nzchar(Sys.readlink(license_path))
  ) {
    stop(
      "The downloaded CPU-only nvForest license notice is invalid.",
      call. = FALSE
    )
  }
  cuda_ml_nvforest_cpu_archive_metadata(metadata_path, backend_identity)
  if (
    !cuda_ml_is_elf(backend) ||
      !identical(cuda_ml_hash_file(backend), backend_identity$backend_dso_hash)
  ) {
    stop(
      "The downloaded CPU-only nvForest backend library is invalid.",
      call. = FALSE
    )
  }
  if (nzchar(Sys.readlink(backend))) {
    stop(
      "The downloaded CPU-only nvForest backend library is invalid.",
      call. = FALSE
    )
  }

  inventory <- cuda_ml_write_inventory(staging)
  cuda_ml_write_nvforest_cpu_backend_complete(
    staging,
    backend_identity,
    cuda_ml_hash_file(inventory)
  )

  if (dir.exists(final_path)) {
    unlink(final_path, recursive = TRUE, force = TRUE)
  }
  if (!file.rename(staging, final_path)) {
    stop(
      "Unable to publish the CPU-only nvForest backend cache.",
      call. = FALSE
    )
  }
  final_path
}

cuda_ml_extract_component <- function(archive, row, directory) {
  listing <- utils::unzip(archive, list = TRUE)
  files <- listing$Name[
    grepl(row[["extract_regex"]], listing$Name, perl = TRUE)
  ]
  if (!length(files)) {
    stop(
      "Runtime component '",
      row[["component"]],
      "' did not contain any locked files.",
      call. = FALSE
    )
  }

  component_dir <- file.path(directory, row[["component"]])
  dir.create(component_dir, recursive = TRUE)
  utils::unzip(archive, files = files, exdir = component_dir)
  file.path(component_dir, files)
}

cuda_ml_is_elf <- function(path) {
  if (file.info(path)[["isdir"]]) {
    return(FALSE)
  }
  con <- file(path, open = "rb")
  on.exit(close(con))
  magic <- readBin(con, what = "raw", n = 4L)
  identical(magic, as.raw(c(0x7f, 0x45, 0x4c, 0x46)))
}

cuda_ml_copy_runtime_file <- function(source, libdir) {
  destination <- file.path(libdir, basename(source))
  if (file.exists(destination)) {
    if (!identical(cuda_ml_hash_file(source), cuda_ml_hash_file(destination))) {
      stop(
        "Runtime components contain conflicting files named '",
        basename(source),
        "'.",
        call. = FALSE
      )
    }
    return(invisible(destination))
  }
  if (!file.copy(source, destination, copy.mode = TRUE, copy.date = TRUE)) {
    stop(
      "Failed to stage runtime file '",
      basename(source),
      "'.",
      call. = FALSE
    )
  }
  invisible(destination)
}

cuda_ml_patchelf <- function(patchelf, file) {
  status <- system2(
    patchelf,
    c(
      "--force-rpath",
      "--set-rpath",
      shQuote("$ORIGIN"),
      shQuote(file)
    ),
    stdout = TRUE,
    stderr = TRUE
  )
  code <- attr(status, "status", exact = TRUE)
  if (!is.null(code) && !identical(code, 0L)) {
    stop("Failed to patch runtime file '", basename(file), "'.", call. = FALSE)
  }
  invisible(file)
}

cuda_ml_needed <- function(patchelf, file) {
  needed <- system2(
    patchelf,
    c("--print-needed", shQuote(file)),
    stdout = TRUE,
    stderr = TRUE
  )
  code <- attr(needed, "status", exact = TRUE)
  if (!is.null(code) && !identical(code, 0L)) {
    stop(
      "Unable to inspect runtime dependencies in '",
      basename(file),
      "'.",
      call. = FALSE
    )
  }
  unname(needed)
}

cuda_ml_replace_needed <- function(patchelf, file, old, new) {
  stopifnot(
    file.exists(file),
    identical(old, basename(old)),
    identical(new, basename(new)),
    !identical(old, new)
  )

  needed <- cuda_ml_needed(patchelf, file)
  if (sum(needed == old) != 1L || new %in% needed) {
    stop(
      "The locked NVRTC dependency in '",
      basename(file),
      "' does not match the runtime manifest.",
      call. = FALSE
    )
  }

  status <- system2(
    patchelf,
    c(
      "--replace-needed",
      shQuote(old),
      shQuote(new),
      shQuote(file)
    ),
    stdout = TRUE,
    stderr = TRUE
  )
  code <- attr(status, "status", exact = TRUE)
  if (!is.null(code) && !identical(code, 0L)) {
    stop(
      "Failed to replace the locked NVRTC dependency in '",
      basename(file),
      "'.",
      call. = FALSE
    )
  }

  needed <- cuda_ml_needed(patchelf, file)
  if (old %in% needed || sum(needed == new) != 1L) {
    stop(
      "Failed to validate the replacement NVRTC dependency in '",
      basename(file),
      "'.",
      call. = FALSE
    )
  }
  invisible(file)
}

cuda_ml_create_soname_links <- function(patchelf, files, libdir) {
  for (file in files) {
    soname <- system2(
      patchelf,
      c("--print-soname", shQuote(file)),
      stdout = TRUE,
      stderr = TRUE
    )
    code <- attr(soname, "status", exact = TRUE)
    if (!is.null(code) && !identical(code, 0L)) {
      stop("Unable to inspect runtime SONAMEs.", call. = FALSE)
    }
    if (!length(soname) || !nzchar(soname[[1L]])) {
      next
    }

    soname <- soname[[1L]]
    if (!identical(soname, basename(soname))) {
      stop("A managed runtime library has an invalid SONAME.", call. = FALSE)
    }
    link <- file.path(libdir, soname)
    if (!identical(basename(file), soname)) {
      existing_link <- Sys.readlink(link)
      if (file.exists(link) || nzchar(existing_link)) {
        same_file <- file.exists(link) &&
          identical(
            normalizePath(link, mustWork = TRUE),
            normalizePath(file, mustWork = TRUE)
          )
        if (!same_file) {
          stop(
            "Runtime components contain a conflicting SONAME '",
            soname,
            "'.",
            call. = FALSE
          )
        }
      } else if (!file.symlink(basename(file), link)) {
        stop(
          "Unable to preserve runtime SONAME '",
          soname,
          "'.",
          call. = FALSE
        )
      }
    }
  }
  invisible(TRUE)
}

cuda_ml_system_library <- function(library) {
  grepl(
    paste0(
      "^(lib(R|c|m|dl|pthread|rt|gcc_s|stdc\\+\\+|z|bz2|lzma|crypt|util|",
      "resolv|cuda|nvidia-ml)\\.so(\\..*)?|ld-linux-x86-64\\.so\\.2)$"
    ),
    library
  )
}

cuda_ml_validate_dependencies <- function(patchelf, libdir) {
  files <- list.files(libdir, full.names = TRUE)
  if (any(grepl("^libcuda[.]so([.].*)?$", basename(files)))) {
    stop(
      "The managed runtime must not bundle the NVIDIA driver.",
      call. = FALSE
    )
  }

  elf_files <- files[vapply(files, cuda_ml_is_elf, logical(1))]
  available <- basename(files)

  for (file in elf_files) {
    rpath <- system2(
      patchelf,
      c("--print-rpath", shQuote(file)),
      stdout = TRUE,
      stderr = TRUE
    )
    code <- attr(rpath, "status", exact = TRUE)
    if (
      (!is.null(code) && !identical(code, 0L)) ||
        !identical(rpath, "$ORIGIN")
    ) {
      stop(
        "The managed runtime contains an invalid RPATH in ",
        basename(file),
        ".",
        call. = FALSE
      )
    }

    needed <- cuda_ml_needed(patchelf, file)
    missing <- needed[
      !needed %in% available &
        !vapply(needed, cuda_ml_system_library, logical(1))
    ]
    if (length(missing)) {
      stop(
        "The managed runtime is missing shared libraries required by ",
        basename(file),
        ": ",
        paste(missing, collapse = ", "),
        call. = FALSE
      )
    }
  }
  invisible(TRUE)
}

cuda_ml_write_inventory <- function(path) {
  files <- list.files(
    file.path(path, "lib"),
    full.names = TRUE,
    all.files = TRUE,
    no.. = TRUE
  )
  patchelf <- file.path(path, "bin", "patchelf")
  if (file.exists(patchelf)) {
    files <- c(files, patchelf)
  }
  files <- sort(files)
  stopifnot(length(files) > 0L)
  links <- vapply(files, Sys.readlink, character(1))
  hashes <- rep.int("", length(files))
  regular <- !nzchar(links)
  hashes[regular] <- vapply(
    files[regular],
    cuda_ml_hash_file,
    character(1)
  )
  inventory <- data.frame(
    file = substring(files, nchar(path) + 2L),
    size = as.numeric(file.info(files)[["size"]]),
    sha256 = hashes,
    link = links,
    stringsAsFactors = FALSE
  )
  inventory_path <- file.path(path, "inventory.tsv")
  utils::write.table(
    inventory,
    file = inventory_path,
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
  )
  inventory_path
}

cuda_ml_write_runtime_complete <- function(path, identity, inventory_hash) {
  write.dcf(
    matrix(
      c(
        "2",
        identity$runtime_hash,
        inventory_hash
      ),
      nrow = 1L,
      dimnames = list(
        NULL,
        c(
          "Schema",
          "Runtime-SHA256",
          "Inventory-SHA256"
        )
      )
    ),
    file = file.path(path, ".complete")
  )
}

cuda_ml_write_backend_complete <- function(
  path,
  runtime_identity,
  backend_identity,
  inventory_hash
) {
  write.dcf(
    matrix(
      c(
        "3",
        runtime_identity$runtime_hash,
        backend_identity$backend_hash,
        backend_identity$backend_dso_hash,
        inventory_hash
      ),
      nrow = 1L,
      dimnames = list(
        NULL,
        c(
          "Schema",
          "Runtime-SHA256",
          "Asset-SHA256",
          "Backend-SHA256",
          "Inventory-SHA256"
        )
      )
    ),
    file = file.path(path, ".complete")
  )
}

cuda_ml_write_backend_asset_complete <- function(
  path,
  backend_identity,
  inventory_hash
) {
  write.dcf(
    matrix(
      c(
        "3",
        backend_identity$backend_hash,
        backend_identity$backend_dso_hash,
        inventory_hash
      ),
      nrow = 1L,
      dimnames = list(
        NULL,
        c(
          "Schema",
          "Asset-SHA256",
          "Backend-SHA256",
          "Inventory-SHA256"
        )
      )
    ),
    file = file.path(path, ".complete")
  )
}

cuda_ml_write_nvforest_cpu_backend_complete <- function(
  path,
  backend_identity,
  inventory_hash
) {
  write.dcf(
    matrix(
      c(
        "1",
        backend_identity$backend_hash,
        backend_identity$backend_dso_hash,
        inventory_hash
      ),
      nrow = 1L,
      dimnames = list(
        NULL,
        c(
          "Schema",
          "Asset-SHA256",
          "Backend-SHA256",
          "Inventory-SHA256"
        )
      )
    ),
    file = file.path(path, ".complete")
  )
}

cuda_ml_acquire_lock <- function(name) {
  cache <- cuda_ml_cache_dir()
  lock_dir <- file.path(cache, "locks")
  dir.create(lock_dir, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(lock_dir)) {
    stop(
      "Unable to create the cuda.ml cache directory '",
      cache,
      "'.",
      call. = FALSE
    )
  }

  lock <- filelock::lock(
    file.path(lock_dir, paste0(name, ".lock")),
    timeout = 60 * 60 * 1000
  )
  if (is.null(lock)) {
    stop(
      "Timed out waiting for another cuda.ml cache operation to finish.",
      call. = FALSE
    )
  }
  lock
}

cuda_ml_install_runtime <- function(identity, final_path) {
  lock <- cuda_ml_acquire_lock(paste0("runtime-", identity$runtime_hash))
  on.exit(filelock::unlock(lock), add = TRUE)
  if (cuda_ml_runtime_complete(final_path, identity)) {
    return(final_path)
  }

  dir.create(dirname(final_path), recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile(
    paste0(basename(final_path), "-staging-"),
    tmpdir = dirname(final_path)
  )
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE, force = TRUE), add = TRUE)

  download_dir <- file.path(staging, "downloads")
  extract_dir <- file.path(staging, "extract")
  libdir <- file.path(staging, "lib")
  bindir <- file.path(staging, "bin")
  dir.create(download_dir)
  dir.create(extract_dir)
  dir.create(libdir)
  dir.create(bindir)

  patchelf <- NULL
  manifest <- identity$manifest$data
  for (i in seq_len(nrow(manifest))) {
    row <- manifest[i, , drop = FALSE]
    archive <- file.path(download_dir, row[["filename"]])
    cuda_ml_download(
      row[["component"]],
      row[["url"]],
      archive,
      row[["size"]],
      row[["sha256"]]
    )
    extracted <- cuda_ml_extract_component(archive, row, extract_dir)
    if (identical(row[["component"]], "patchelf")) {
      stopifnot(length(extracted) == 1L)
      patchelf <- file.path(bindir, "patchelf")
      if (!file.copy(extracted, patchelf, copy.mode = TRUE)) {
        stop("Unable to stage the locked patchelf executable.", call. = FALSE)
      }
      Sys.chmod(patchelf, mode = "0755")
    } else {
      for (file in extracted) {
        if (cuda_ml_is_elf(file)) {
          cuda_ml_copy_runtime_file(file, libdir)
        }
      }
    }
  }
  if (is.null(patchelf) || !file.exists(patchelf)) {
    stop("The managed runtime lock does not contain patchelf.", call. = FALSE)
  }

  # The 26.06 wheel links to a private NVRTC name. In 26.12 cuVS
  # links to libnvrtc.so.13 directly.
  metadata <- identity$manifest$metadata
  if (metadata[["Schema"]] == "2") {
    cuda_ml_replace_needed(
      patchelf,
      file.path(libdir, "libcuml.so"),
      metadata[["NVRTC-Needed-Old"]],
      metadata[["NVRTC-Needed-New"]]
    )
  }

  elf_files <- list.files(libdir, full.names = TRUE)
  elf_files <- elf_files[vapply(elf_files, cuda_ml_is_elf, logical(1))]
  for (file in elf_files) {
    cuda_ml_patchelf(patchelf, file)
  }
  cuda_ml_create_soname_links(patchelf, elf_files, libdir)
  cuda_ml_validate_dependencies(patchelf, libdir)

  unlink(download_dir, recursive = TRUE, force = TRUE)
  unlink(extract_dir, recursive = TRUE, force = TRUE)
  inventory <- cuda_ml_write_inventory(staging)
  cuda_ml_write_runtime_complete(
    staging,
    identity,
    cuda_ml_hash_file(inventory)
  )

  if (dir.exists(final_path)) {
    unlink(final_path, recursive = TRUE, force = TRUE)
  }
  if (!file.rename(staging, final_path)) {
    stop("Unable to publish the prepared cuda.ml runtime cache.", call. = FALSE)
  }
  final_path
}

cuda_ml_link_runtime <- function(runtime_path, backend_path) {
  sources <- sort(list.files(
    file.path(runtime_path, "lib"),
    full.names = TRUE,
    all.files = TRUE,
    no.. = TRUE
  ))
  stopifnot(length(sources) > 0L)
  libdir <- file.path(backend_path, "lib")
  dir.create(libdir, recursive = TRUE, showWarnings = FALSE)

  for (source in sources) {
    link <- file.path(libdir, basename(source))
    target <- normalizePath(source, mustWork = TRUE)
    if (!file.symlink(target, link)) {
      stop(
        "Unable to link the shared runtime library '",
        basename(source),
        "'.",
        call. = FALSE
      )
    }
  }
  invisible(libdir)
}

cuda_ml_install_backend <- function(
  runtime_identity,
  backend_identity,
  backend_asset_path,
  runtime_path,
  final_path
) {
  lock_name <- paste0(
    "backend-",
    backend_identity$backend_hash,
    "-",
    runtime_identity$runtime_hash
  )
  lock <- cuda_ml_acquire_lock(lock_name)
  on.exit(filelock::unlock(lock), add = TRUE)
  if (
    cuda_ml_backend_complete(
      final_path,
      runtime_identity,
      backend_identity
    )
  ) {
    return(final_path)
  }

  dir.create(dirname(final_path), recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile(
    paste0(basename(final_path), "-staging-"),
    tmpdir = dirname(final_path)
  )
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE, force = TRUE), add = TRUE)

  libdir <- cuda_ml_link_runtime(runtime_path, staging)
  backend <- file.path(libdir, paste0("cuda.ml", .Platform$dynlib.ext))
  source_backend <- file.path(
    backend_asset_path,
    "lib",
    paste0("cuda.ml", .Platform$dynlib.ext)
  )
  if (
    !file.copy(
      source_backend,
      backend,
      copy.mode = TRUE,
      copy.date = TRUE
    )
  ) {
    stop("Unable to stage the downloaded cuda.ml backend.", call. = FALSE)
  }

  patchelf <- file.path(runtime_path, "bin", "patchelf")
  cuda_ml_validate_dependencies(patchelf, libdir)
  inventory <- cuda_ml_write_inventory(staging)
  cuda_ml_write_backend_complete(
    staging,
    runtime_identity,
    backend_identity,
    cuda_ml_hash_file(inventory)
  )

  if (dir.exists(final_path)) {
    unlink(final_path, recursive = TRUE, force = TRUE)
  }
  if (!file.rename(staging, final_path)) {
    stop("Unable to publish the prepared cuda.ml backend cache.", call. = FALSE)
  }
  final_path
}

cuda_ml_prepare_runtime <- function() {
  cuda_ml_platform()
  backend_identity <- cuda_ml_backend_identity()
  backend_asset_path <- cuda_ml_backend_asset_path(backend_identity)
  if (!cuda_ml_backend_asset_complete(backend_asset_path, backend_identity)) {
    cuda_ml_install_backend_asset(backend_identity, backend_asset_path)
  }

  runtime_identity <- cuda_ml_runtime_identity()
  runtime_path <- cuda_ml_runtime_path(runtime_identity)
  if (!cuda_ml_runtime_complete(runtime_path, runtime_identity)) {
    cuda_ml_install_runtime(runtime_identity, runtime_path)
  }

  backend_path <- cuda_ml_backend_cache_path(
    runtime_identity,
    backend_identity
  )
  if (
    !cuda_ml_backend_complete(
      backend_path,
      runtime_identity,
      backend_identity
    )
  ) {
    cuda_ml_install_backend(
      runtime_identity,
      backend_identity,
      backend_asset_path,
      runtime_path,
      backend_path
    )
  }

  list(runtime = runtime_path, backend = backend_path)
}

cuda_ml_prepare_nvforest_cpu_backend <- function() {
  cuda_ml_platform()
  backend_identity <- cuda_ml_nvforest_cpu_backend_identity()
  backend_path <- cuda_ml_nvforest_cpu_backend_path(backend_identity)
  if (!cuda_ml_nvforest_cpu_backend_complete(backend_path, backend_identity)) {
    cuda_ml_install_nvforest_cpu_backend(backend_identity, backend_path)
  }
  backend_path
}

cuda_ml_resident_selection <- function(dll, cpu_dll) {
  if (is.null(dll) && is.null(cpu_dll)) {
    return(NULL)
  }

  # Manually loaded DLLs survive unloadNamespace(). Identify the build
  # from the resident library's own cache, even if the selection changed.
  selected <- list(backend = "download", source_hash = NULL)
  valid <- TRUE
  if (!is.null(dll)) {
    path <- dirname(dirname(dll[["path"]]))
    marker <- cuda_ml_complete_metadata(path)
    versions <- .cuda_ml_state$metadata
    if ("Source-SHA256" %in% names(marker)) {
      # The package lock may have changed since this library was loaded.
      # Only its build marker records the CUDA toolkit patch version.
      versions <- marker[c("CUDA", "RAPIDS", "nvForest", "Treelite")]
      selected <- list(
        backend = "source",
        source_hash = unname(marker[["Source-SHA256"]]),
        versions = versions
      )
      valid <- cuda_ml_source_backend_complete(
        path,
        selected$source_hash,
        versions = versions
      )
    } else {
      # Downloads can be rebuilt without changing the registered versions.
      valid <- cuda_ml_backend_complete(
        path,
        cuda_ml_runtime_identity(),
        cuda_ml_backend_identity()
      )
    }
    valid <- valid && cuda_ml_backend_registration_valid(dll, versions)
  }
  if (!is.null(cpu_dll)) {
    valid <- valid &&
      selected$backend == "download" &&
      cuda_ml_nvforest_cpu_backend_complete(
        dirname(dirname(cpu_dll[["path"]])),
        cuda_ml_nvforest_cpu_backend_identity()
      ) &&
      cuda_ml_nvforest_cpu_registration_valid(cpu_dll)
  }
  if (!valid) {
    stop(
      "A loaded backend is incompatible with this cuda.ml installation. Restart R.",
      call. = FALSE
    )
  }
  selected
}

cuda_ml_require_backend <- function() {
  if (!is.null(.cuda_ml_state$dll)) {
    return(.cuda_ml_state$dll)
  }

  cuda_ml_platform()

  selection <- cuda_ml_backend_selection()
  if (identical(selection$backend, "source")) {
    backend_path <- cuda_ml_source_backend_path(selection$source_hash)
    if (!cuda_ml_source_backend_complete(backend_path, selection$source_hash)) {
      stop(
        "The source-built cuda.ml backend is not installed. ",
        "Call cuda_ml_install(source = TRUE) before using native ",
        "cuda.ml operations.",
        call. = FALSE
      )
    }
    selection$versions <- cuda_ml_source_versions()
    dll <- cuda_ml_load_backend(backend_path, selection$versions)
    .cuda_ml_state$dll <- dll
    .cuda_ml_state$loaded_selection <- selection
    return(dll)
  }

  runtime_identity <- cuda_ml_runtime_identity()
  runtime_path <- cuda_ml_runtime_path(runtime_identity)
  backend_identity <- cuda_ml_backend_identity()
  backend_path <- cuda_ml_backend_cache_path(
    runtime_identity,
    backend_identity
  )
  if (
    !cuda_ml_runtime_complete(runtime_path, runtime_identity) ||
      !cuda_ml_backend_complete(
        backend_path,
        runtime_identity,
        backend_identity
      )
  ) {
    stop(
      "The managed cuda.ml runtime is not installed. ",
      "Call cuda_ml_install() once before using native cuda.ml operations.",
      call. = FALSE
    )
  }

  dll <- cuda_ml_load_backend(backend_path)
  .cuda_ml_state$dll <- dll
  .cuda_ml_state$loaded_selection <- selection
  dll
}

cuda_ml_require_nvforest_cpu_backend <- function() {
  if (!is.null(.cuda_ml_state$nvforest_cpu_dll)) {
    return(.cuda_ml_state$nvforest_cpu_dll)
  }

  cuda_ml_platform()
  backend_identity <- cuda_ml_nvforest_cpu_backend_identity()
  backend_path <- cuda_ml_nvforest_cpu_backend_path(backend_identity)
  if (!cuda_ml_nvforest_cpu_backend_complete(backend_path, backend_identity)) {
    stop(
      "The CPU-only nvForest backend is not installed. ",
      "Call cuda_ml_install(device = \"cpu\") once before CPU inference.",
      call. = FALSE
    )
  }

  dll <- cuda_ml_load_nvforest_cpu_backend(backend_path)
  .cuda_ml_state$nvforest_cpu_dll <- dll
  .cuda_ml_state$loaded_selection <- list(
    backend = "download",
    source_hash = NULL
  )
  dll
}

cuda_ml_nvforest_cpu_symbol <- function(name) {
  stopifnot(
    is.character(name),
    length(name) == 1L,
    !is.na(name),
    startsWith(name, "_cuda_ml_nvforest_")
  )
  dll <- cuda_ml_require_nvforest_cpu_backend()
  if (is.null(.cuda_ml_state$nvforest_cpu_symbols)) {
    .cuda_ml_state$nvforest_cpu_symbols <-
      getDLLRegisteredRoutines(dll)[[".Call"]]
  }
  symbol <- .cuda_ml_state$nvforest_cpu_symbols[[name]]
  if (is.null(symbol)) {
    stop(
      "The CPU-only nvForest backend does not register '",
      name,
      "'.",
      call. = FALSE
    )
  }
  symbol
}

cuda_ml_probe_backend <- function(backend, metadata, require_load = TRUE) {
  # Unloading an R DLL can leave its CUDA dependencies resident. Run the
  # current validator in a fresh process without loading another copy of
  # cuda.ml, which can be a different version during development.
  callr::r(
    cuda_ml_backend_registration_valid,
    args = list(
      dll = backend,
      metadata = metadata,
      symbols = .cuda_ml_state$native_symbols,
      require_load = require_load
    ),
    user_profile = FALSE
  )
}

cuda_ml_load_backend <- function(
  runtime_dir,
  metadata = .cuda_ml_state$metadata,
  probe = FALSE
) {
  backend <- file.path(
    runtime_dir,
    "lib",
    paste0("cuda.ml", .Platform$dynlib.ext)
  )
  if (probe) {
    if (cuda_ml_probe_backend(backend, metadata)) return(invisible(TRUE))
  } else {
    dll <- dyn.load(backend, local = FALSE, now = TRUE)
    if (cuda_ml_backend_registration_valid(dll, metadata)) {
      return(dll)
    }
    dyn.unload(backend)
  }
  stop(
    "The cached cuda.ml backend failed its registration check.",
    call. = FALSE
  )
}

cuda_ml_load_nvforest_cpu_backend <- function(runtime_dir) {
  backend <- file.path(
    runtime_dir,
    "lib",
    paste0("cuda.ml.nvforest", .Platform$dynlib.ext)
  )
  dll <- dyn.load(backend, local = TRUE, now = TRUE)
  if (!cuda_ml_nvforest_cpu_registration_valid(dll)) {
    dyn.unload(backend)
    stop(
      "The cached CPU-only nvForest backend failed its registration check.",
      call. = FALSE
    )
  }
  dll
}

cuda_ml_backend_registration_valid <- function(
  dll,
  metadata = .cuda_ml_state$metadata,
  symbols = .cuda_ml_state$native_symbols,
  require_load = TRUE
) {
  if (is.character(dll)) {
    loadNamespace("Rcpp")
    # Only CPU installation can replace a source build that fails to load.
    # Audits and post-build checks need the original loader diagnostic.
    dll <- tryCatch(
      dyn.load(dll, local = FALSE, now = TRUE),
      error = if (require_load) stop else function(e) NULL
    )
    if (is.null(dll)) return(FALSE)
  }
  tryCatch(
    {
      registered <- getDLLRegisteredRoutines(dll)[[".Call"]]
      registered_manifest <- data.frame(
        symbol = names(registered),
        arity = as.integer(vapply(
          registered,
          `[[`,
          numeric(1),
          "numParameters"
        )),
        stringsAsFactors = FALSE
      )
      registered_manifest <- registered_manifest[
        order(registered_manifest$symbol),
        ,
        drop = FALSE
      ]
      expected_manifest <- symbols[order(symbols$symbol), , drop = FALSE]
      rownames(registered_manifest) <- NULL
      rownames(expected_manifest) <- NULL
      version_symbol <- getNativeSymbolInfo(
        "_cuda_ml_backend_versions",
        PACKAGE = dll,
        withRegistrationInfo = TRUE
      )
      versions <- do.call(.Call, list(version_symbol))
      toolkit <- as.integer(strsplit(
        unname(metadata[["CUDA"]]),
        ".",
        fixed = TRUE
      )[[1L]])
      expected_cudart <- toolkit[[1L]] * 1000L + toolkit[[2L]] * 10L
      identical(
        registered_manifest,
        expected_manifest
      ) &&
        identical(
          names(versions),
          c("cuml", "nvforest", "treelite", "cuda_runtime")
        ) &&
        identical(
          package_version(versions[["cuml"]]),
          package_version(unname(metadata[["RAPIDS"]]))
        ) &&
        identical(
          package_version(versions[["nvforest"]]),
          package_version(unname(metadata[["nvForest"]]))
        ) &&
        identical(
          package_version(versions[["treelite"]]),
          package_version(unname(metadata[["Treelite"]]))
        ) &&
        identical(as.integer(versions[["cuda_runtime"]]), expected_cudart)
    },
    error = function(e) FALSE
  )
}

cuda_ml_nvforest_cpu_registration_valid <- function(dll) {
  tryCatch(
    {
      registered <- getDLLRegisteredRoutines(dll)[[".Call"]]
      registered_manifest <- data.frame(
        symbol = names(registered),
        arity = as.integer(vapply(
          registered,
          `[[`,
          numeric(1),
          "numParameters"
        )),
        stringsAsFactors = FALSE
      )
      registered_manifest <- registered_manifest[
        order(registered_manifest$symbol),
        ,
        drop = FALSE
      ]
      expected_manifest <- cuda_ml_nvforest_cpu_native_symbols()
      expected_manifest <- expected_manifest[
        order(expected_manifest$symbol),
        ,
        drop = FALSE
      ]
      rownames(registered_manifest) <- NULL
      rownames(expected_manifest) <- NULL
      version_symbol <- getNativeSymbolInfo(
        "_cuda_ml_nvforest_backend_versions",
        PACKAGE = dll,
        withRegistrationInfo = TRUE
      )
      versions <- do.call(.Call, list(version_symbol))
      identical(registered_manifest, expected_manifest) &&
        identical(names(versions), c("nvforest", "treelite")) &&
        identical(
          package_version(versions[["nvforest"]]),
          package_version(unname(.cuda_ml_state$metadata[["nvForest"]]))
        ) &&
        identical(
          package_version(versions[["treelite"]]),
          package_version(unname(.cuda_ml_state$metadata[["Treelite"]]))
        )
    },
    error = function(e) FALSE
  )
}

#' Install a cuda.ml native backend
#'
#' By default, downloads, verifies, extracts, and caches the precompiled backend
#' and its runtime libraries. Alternatively, bootstraps a locked CUDA and RAPIDS
#' build toolchain and compiles the native backend on the host. Calling it again
#' with the same inputs is a no-op. Use \code{device = "cpu"} to install the
#' separate nvForest CPU inference backend, roughly 1 MiB to download and
#' 3 MiB when installed, without the complete CUDA and RAPIDS runtime.
#' Installation never occurs implicitly during model loading or prediction.
#'
#' @param source A logical value. If \code{FALSE}, install the requested
#'   prebuilt backend. If \code{TRUE}, compile the complete GPU backend from the
#'   native sources included in the R package. Source installation is not
#'   supported for \code{device = "cpu"}.
#' @param dependencies For a source installation, either \code{"managed"} to
#'   download and cache the exact locked build dependencies, or \code{"host"}
#'   to use explicit host installations.
#' @param architectures For a source installation, \code{NULL}, \code{"native"},
#'   \code{"portable"}, or an explicit semicolon-separated CMake CUDA
#'   architecture list. Managed source builds detect CUDA-visible GPUs by
#'   default and otherwise use the package's portable architecture list.
#'   \code{"native"} requires detection, and \code{"portable"} forces the
#'   package list. Host source builds use \code{CUML_CUDA_ARCHITECTURES} when
#'   this argument is \code{NULL}.
#' @param device Backend to install: \code{"gpu"} installs the complete CUDA and
#'   RAPIDS backend used for training and GPU inference; \code{"cpu"} installs
#'   only the CPU nvForest inference backend. CPU installation does not
#'   provision the complete CUDA and RAPIDS runtime or any cuML algorithms.
#'
#' @return Invisibly returns \code{TRUE}.
#'
#' @details
#' The default cache is \code{tools::R_user_dir("cuda.ml", "cache")}. Set
#' \code{CUDA_ML_CACHE_DIR} to use a different cache root. Set
#' \code{CUDA_ML_BACKEND_MIRROR} to an \code{https://} or \code{file://}
#' directory containing the exact locked backend archive.
#'
#' The CPU-only backend supports nvForest model loading, restoration, and
#' inference. It does not provide cuML training or GPU inference and requires
#' neither an NVIDIA GPU nor an NVIDIA driver. It contains no CUDA runtime
#' libraries. Install the complete backend separately with
#' \code{cuda_ml_install()} when training or GPU inference is needed.
#'
#' The prebuilt backends use RAPIDS 26.06 and Treelite 4.7.0. A managed
#' source installation downloads and verifies CUDA 13.4.3 and RAPIDS 26.12
#' development artifacts, CMake, and Ninja. It builds Treelite 4.8.1 statically
#' and caches the toolchain. The host needs Linux x86_64 with glibc 2.28 or
#' newer and GNU C++ 14 or newer. When \code{CUDA_ML_CXX} is unset, the
#' installer prefers \code{g++-14}, then \code{g++}, on \code{PATH}. Set
#' \code{CUDA_ML_CXX} to override this discovery.
#'
#' The selected source backend handles both CPU and GPU inference, even when
#' the separate CPU backend is installed. If the selected source build can
#' no longer load, \code{cuda_ml_install(device = "cpu")} selects the
#' prebuilt backend in a fresh session. Forest states require the same
#' Treelite version for training and restoration. To use the prebuilt
#' backends again, start a fresh R session and run \code{cuda_ml_install()}.
#'
#' By default, a managed source build uses \code{nvidia-smi} to detect distinct
#' CUDA-visible GPU compute capabilities and compiles their real targets. It
#' honors \code{CUDA_VISIBLE_DEVICES}. If detection is unavailable, it uses the
#' package's portable list, so GPU-free build hosts remain supported. Set
#' \code{architectures = "native"} to require detection or
#' \code{architectures = "portable"} to force the package list. Native targets
#' usually reduce build time and backend size, but the resulting backend
#' supports only those GPU architectures.
#'
#' A host source installation makes no downloads. Set \code{CUDA_HOME} to
#' CUDA Toolkit 13.4.3 and \code{CUML_PREFIX} to a prefix containing RAPIDS
#' 26.12 (cuML, cuVS, KvikIO, RAFT, RMM, and nvForest), Treelite 4.8.1
#' headers, and \code{lib/libtreelite_static.a}. Set
#' \code{CUML_CUDA_ARCHITECTURES} to an explicit CMake CUDA architecture
#' list and \code{CUDA_ML_CXX} to GNU C++ 14 or newer. CMake 3.25.2 or
#' newer must be on \code{PATH}.
#'
#' @examples
#' \dontrun{
#' cuda_ml_install()
#'
#' cuda_ml_install(device = "cpu")
#'
#' cuda_ml_install(source = TRUE)
#'
#' cuda_ml_install(source = TRUE, architectures = "native")
#'
#' cuda_ml_install(source = TRUE, architectures = "portable")
#'
#' Sys.setenv(
#'   CUDA_HOME = "/usr/local/cuda-13.4",
#'   CUML_PREFIX = "/opt/rapids-26.12",
#'   CUML_CUDA_ARCHITECTURES = "86-real",
#'   CUDA_ML_CXX = "/usr/bin/g++-14"
#' )
#' cuda_ml_install(source = TRUE, dependencies = "host")
#' }
#' @export
cuda_ml_install <- function(
  source = FALSE,
  dependencies = "managed",
  architectures = NULL,
  device = c("gpu", "cpu")
) {
  stopifnot(
    is.logical(source),
    length(source) == 1L,
    !is.na(source),
    is.character(dependencies),
    length(dependencies) == 1L,
    !is.na(dependencies),
    dependencies %in% c("managed", "host"),
    is.null(architectures) ||
      (is.character(architectures) &&
        length(architectures) == 1L &&
        !is.na(architectures))
  )
  device <- match.arg(device)
  if (
    !source &&
      (!identical(dependencies, "managed") || !is.null(architectures))
  ) {
    stop(
      "dependencies and architectures apply only to source installations.",
      call. = FALSE
    )
  }
  if (identical(device, "cpu") && source) {
    stop(
      "CPU-only nvForest source installation is not supported.",
      call. = FALSE
    )
  }

  if (identical(device, "cpu")) {
    cuda_ml_platform()
    cuda_ml_nvforest_cpu_backend_release()
    lock <- cuda_ml_acquire_lock("cache-install")
    on.exit(filelock::unlock(lock), add = TRUE)
    cuda_ml_prepare_nvforest_cpu_backend()
    selected <- cuda_ml_backend_selection()
    if (
      is.null(.cuda_ml_state$loaded_selection) && selected$backend == "source"
    ) {
      path <- cuda_ml_source_backend_path(selected$source_hash)
      usable <- cuda_ml_source_backend_complete(
        path,
        selected$source_hash,
        probe = TRUE
      )
      if (!usable) {
        cuda_ml_write_backend_selection("download")
      }
    }
    return(invisible(TRUE))
  }

  requested <- if (source) "source" else "download"
  selected <- cuda_ml_backend_selection()
  loaded <- !is.null(.cuda_ml_state$loaded_selection)
  if (loaded && !identical(selected$backend, requested)) {
    stop(
      "Restart R before changing the selected cuda.ml backend.",
      call. = FALSE
    )
  }
  if (source) {
    inputs <- cuda_ml_source_build_inputs(dependencies, architectures)
    if (loaded) {
      identity <- cuda_ml_source_identity(inputs)
      if (!identical(selected$source_hash, identity$source_hash)) {
        stop(
          "Restart R before changing the source-build inputs.",
          call. = FALSE
        )
      }
    }
  } else {
    cuda_ml_platform()
    cuda_ml_backend_release()
  }

  lock <- cuda_ml_acquire_lock("cache-install")
  on.exit(filelock::unlock(lock), add = TRUE)
  if (source) {
    prepared <- cuda_ml_prepare_source_backend(inputs)
    cuda_ml_write_backend_selection(
      "source",
      prepared$identity$source_hash
    )
  } else {
    cuda_ml_prepare_runtime()
    cuda_ml_write_backend_selection("download")
  }
  invisible(TRUE)
}

#' Audit the installed native backend
#'
#' Performs an explicit deep integrity check. It recomputes the hashes recorded
#' when the requested backend was installed and validates native registration,
#' loading the backend temporarily when needed. For the complete downloaded
#' backend, it also validates the managed-runtime dependency closure.
#'
#' Use \code{cuda_ml_backend_info()} for routine, read-only inspection. That
#' function performs only fast cache and inventory checks and does not load
#' native code. Ordinary runtime reuse likewise performs only fast marker,
#' inventory, size, and link checks.
#'
#' @param device Backend to audit: the complete \code{"gpu"} backend or the
#'   CPU-only nvForest backend.
#'
#' @return Invisibly returns \code{TRUE}.
#' @seealso \code{\link{cuda_ml_backend_info}()}
#' @export
cuda_ml_runtime_audit <- function(device = c("gpu", "cpu")) {
  device <- match.arg(device)
  cuda_ml_platform()

  lock <- cuda_ml_acquire_lock("cache-install")
  on.exit(filelock::unlock(lock), add = TRUE)
  if (identical(device, "cpu")) {
    backend_identity <- cuda_ml_nvforest_cpu_backend_identity()
    backend_path <- cuda_ml_nvforest_cpu_backend_path(backend_identity)
    if (
      !cuda_ml_nvforest_cpu_backend_complete(
        backend_path,
        backend_identity,
        audit = TRUE
      )
    ) {
      stop(
        "The installed CPU-only nvForest backend failed its content audit. ",
        "Run cuda_ml_cache_clean(), then ",
        "cuda_ml_install(device = \"cpu\").",
        call. = FALSE
      )
    }
    if (is.null(.cuda_ml_state$nvforest_cpu_dll)) {
      dll <- cuda_ml_load_nvforest_cpu_backend(backend_path)
      on.exit(dyn.unload(dll[["path"]]), add = TRUE)
    } else if (
      !cuda_ml_nvforest_cpu_registration_valid(
        .cuda_ml_state$nvforest_cpu_dll
      )
    ) {
      stop(
        "The loaded CPU-only nvForest backend failed its registration check.",
        call. = FALSE
      )
    }
    return(invisible(TRUE))
  }

  selection <- cuda_ml_backend_selection()
  if (identical(selection$backend, "source")) {
    backend_path <- cuda_ml_source_backend_path(selection$source_hash)
    if (
      !cuda_ml_source_backend_complete(
        backend_path,
        selection$source_hash,
        audit = TRUE
      )
    ) {
      stop(
        "The source-built cuda.ml backend failed its content audit. ",
        "Run cuda_ml_cache_clean(), then ",
        "cuda_ml_install(source = TRUE).",
        call. = FALSE
      )
    }
    if (is.null(.cuda_ml_state$dll)) {
      cuda_ml_load_backend(
        backend_path,
        cuda_ml_source_versions(),
        probe = TRUE
      )
    } else if (
      !cuda_ml_backend_registration_valid(
        .cuda_ml_state$dll,
        cuda_ml_source_versions()
      )
    ) {
      stop(
        "The loaded cuda.ml backend failed its registration check.",
        call. = FALSE
      )
    }
    return(invisible(TRUE))
  }

  runtime_identity <- cuda_ml_runtime_identity()
  runtime_path <- cuda_ml_runtime_path(runtime_identity)
  backend_identity <- cuda_ml_backend_identity()
  backend_asset_path <- cuda_ml_backend_asset_path(backend_identity)
  backend_path <- cuda_ml_backend_cache_path(
    runtime_identity,
    backend_identity
  )
  if (
    !cuda_ml_backend_asset_complete(
      backend_asset_path,
      backend_identity,
      audit = TRUE
    ) ||
      !cuda_ml_runtime_complete(runtime_path, runtime_identity, audit = TRUE) ||
      !cuda_ml_backend_complete(
        backend_path,
        runtime_identity,
        backend_identity,
        audit = TRUE
      )
  ) {
    stop(
      "The installed cuda.ml runtime failed its content audit. ",
      "Run cuda_ml_cache_clean(), then cuda_ml_install().",
      call. = FALSE
    )
  }

  cuda_ml_validate_dependencies(
    file.path(runtime_path, "bin", "patchelf"),
    file.path(backend_path, "lib")
  )
  if (is.null(.cuda_ml_state$dll)) {
    cuda_ml_load_backend(backend_path, probe = TRUE)
  } else if (!cuda_ml_backend_registration_valid(.cuda_ml_state$dll)) {
    stop(
      "The loaded cuda.ml backend failed its registration check.",
      call. = FALSE
    )
  }
  invisible(TRUE)
}

#' Remove cuda.ml native-backend caches
#'
#' Removes downloaded and source-built runtime and backend cache generations,
#' including the selected-backend record. Restart R before calling this function
#' if the native backend has been loaded in this process.
#'
#' @return Invisibly returns \code{TRUE}.
#' @export
cuda_ml_cache_clean <- function() {
  if (!is.null(.cuda_ml_state$loaded_selection)) {
    stop(
      "Restart R before cleaning a loaded cuda.ml backend cache.",
      call. = FALSE
    )
  }

  lock <- cuda_ml_acquire_lock("cache-install")
  on.exit(filelock::unlock(lock), add = TRUE)
  cache <- cuda_ml_cache_dir()
  generations <- c(
    "runtime-v2",
    "backends-v2",
    "runtime-v3",
    "backend-assets-v1",
    "backends-v3",
    "source-backends-v1",
    "backend-selection-v1",
    "source-toolchains-v1",
    "nvforest-cpu-backends-v1"
  )
  targets <- file.path(cache, generations)
  stopifnot(
    all(dirname(targets) == cache),
    identical(basename(targets), generations)
  )
  for (target in targets[dir.exists(targets)]) {
    unlink(target, recursive = TRUE, force = TRUE)
  }
  if (any(dir.exists(targets))) {
    stop("Unable to remove the cuda.ml managed cache.", call. = FALSE)
  }
  invisible(TRUE)
}
