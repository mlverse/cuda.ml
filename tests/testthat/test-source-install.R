skip_if_not(
  native_platform_supported,
  "requires the native backend platform"
)

test_that("managed installation checks the compiler without attached packages", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      file.create(file.path(bin, "apt"))
      Sys.chmod(file.path(bin, "apt"), mode = "0755")
      Sys.setenv(
        CUDA_ML_CACHE_DIR = cache,
        CUDA_ML_CXX = file.path(cache, "missing-g++"),
        PATH = bin
      )
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES"
        )
      )
      error <- tryCatch(
        cuda.ml::cuda_ml_install(source = TRUE),
        error = identity
      )
      list(
        error = conditionMessage(error),
        cache_exists = dir.exists(cache)
      )
    },
    args = list(cache = cache),
    env = c(R_DEFAULT_PACKAGES = "NULL")
  )

  expect_match(state$error, "GNU C[+][+] 14 or newer")
  expect_match(
    state$error,
    "nvForest 26.12 binary uses GCC 14 C++ symbol mangling",
    fixed = TRUE
  )
  expect_match(
    state$error,
    "sudo apt update && sudo apt install g++-14",
    fixed = TRUE
  )
  expect_match(
    state$error,
    'Sys.setenv(CUDA_ML_CXX = "/usr/bin/g++-14")',
    fixed = TRUE
  )
  expect_false(grepl("CUDA_HOME|CUML_PREFIX", state$error))
  expect_false(state$cache_exists)
})

test_that("managed source installation identifies an unselected compiler", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      cxx <- file.path(bin, "g++-14")
      writeLines(c("#!/bin/sh", "echo 14.2.0"), cxx)
      Sys.chmod(cxx, mode = "0755")
      Sys.setenv(
        CUDA_ML_CACHE_DIR = cache,
        CUDA_ML_CXX = file.path(cache, "missing-g++"),
        PATH = bin
      )
      suppressPackageStartupMessages(library(cuda.ml))

      error <- tryCatch(
        cuda_ml_install(source = TRUE),
        error = identity
      )
      conditionMessage(error)
    },
    args = list(cache = cache)
  )

  expect_match(state, "GNU C[+][+] 14 or newer")
  expect_match(state, "g++-14 is installed but not selected", fixed = TRUE)
  expect_match(state, "Sys.setenv(CUDA_ML_CXX", fixed = TRUE)
})

test_that("managed source installation discovers GNU C++ 14", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      writeLines(c("#!/bin/sh", "echo 13.3.0"), file.path(bin, "g++"))
      writeLines(c("#!/bin/sh", "echo 14.2.0"), file.path(bin, "g++-14"))
      Sys.chmod(file.path(bin, c("g++", "g++-14")), mode = "0755")
      Sys.setenv(
        CUDA_ML_CACHE_DIR = cache,
        CUML_BOOTSTRAP_CACHE = file.path(cache, "bootstrap"),
        PATH = bin
      )
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUDA_VISIBLE_DEVICES",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES",
          "CUDA_ML_CXX"
        )
      )
      suppressPackageStartupMessages(library(cuda.ml))
      trace(
        "download.file",
        where = asNamespace("utils"),
        tracer = quote(stop("download reached")),
        print = FALSE
      )

      messages <- character()
      error <- withCallingHandlers(
        tryCatch(
          cuda_ml_install(source = TRUE),
          error = identity
        ),
        message = function(condition) {
          messages <<- c(messages, conditionMessage(condition))
          invokeRestart("muffleMessage")
        }
      )
      list(error = conditionMessage(error), messages = messages)
    },
    args = list(cache = cache)
  )

  expect_match(state$error, "Failed to download and verify", fixed = TRUE)
  expect_false(grepl("GNU C[+][+] 14 or newer", state$error))
  expect_true(any(grepl(
    "No CUDA-visible NVIDIA GPU was detected; using portable CUDA architectures.",
    state$messages,
    fixed = TRUE
  )))
})

test_that("managed source installation detects visible GPUs by default", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      writeLines(c("#!/bin/sh", "echo 14.2.0"), file.path(bin, "g++-14"))
      writeLines(
        c(
          "#!/bin/sh",
          paste0(
            "printf '0, GPU-aaaa, 8.6\\n1, GPU-bbbb, 7.5\\n",
            "2, GPU-cccc, 8.6\\n3, GPU-dddd, 9.0\\n'"
          )
        ),
        file.path(bin, "nvidia-smi")
      )
      Sys.chmod(file.path(bin, c("g++-14", "nvidia-smi")), mode = "0755")
      Sys.setenv(
        CUDA_ML_CACHE_DIR = cache,
        CUDA_VISIBLE_DEVICES = "GPU-bbbb,GPU-aaaa,GPU-cccc",
        CUML_BOOTSTRAP_CACHE = file.path(cache, "bootstrap"),
        PATH = bin
      )
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES",
          "CUDA_ML_CXX"
        )
      )
      suppressPackageStartupMessages(library(cuda.ml))
      trace(
        "download.file",
        where = asNamespace("utils"),
        tracer = quote(stop("download reached")),
        print = FALSE
      )

      messages <- character()
      error <- withCallingHandlers(
        tryCatch(
          cuda_ml_install(source = TRUE),
          error = identity
        ),
        message = function(condition) {
          messages <<- c(messages, conditionMessage(condition))
          invokeRestart("muffleMessage")
        }
      )
      list(error = conditionMessage(error), messages = messages)
    },
    args = list(cache = cache)
  )

  expect_match(state$error, "Failed to download and verify", fixed = TRUE)
  expect_true(any(grepl(
    "Detected CUDA architectures: 75-real, 86-real.",
    state$messages,
    fixed = TRUE
  )))
})

test_that("source installation can force portable architectures", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      writeLines(c("#!/bin/sh", "echo 14.2.0"), file.path(bin, "g++-14"))
      Sys.chmod(file.path(bin, "g++-14"), mode = "0755")
      Sys.setenv(
        CUDA_ML_CACHE_DIR = cache,
        CUML_BOOTSTRAP_CACHE = file.path(cache, "bootstrap"),
        PATH = bin
      )
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUDA_VISIBLE_DEVICES",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES",
          "CUDA_ML_CXX"
        )
      )
      suppressPackageStartupMessages(library(cuda.ml))
      trace(
        "download.file",
        where = asNamespace("utils"),
        tracer = quote(stop("download reached")),
        print = FALSE
      )

      messages <- character()
      error <- withCallingHandlers(
        tryCatch(
          cuda_ml_install(source = TRUE, architectures = "portable"),
          error = identity
        ),
        message = function(condition) {
          messages <<- c(messages, conditionMessage(condition))
          invokeRestart("muffleMessage")
        }
      )
      list(error = conditionMessage(error), messages = messages)
    },
    args = list(cache = cache)
  )

  expect_match(state$error, "Failed to download and verify", fixed = TRUE)
  expect_true(any(grepl(
    "Using portable CUDA architectures.",
    state$messages,
    fixed = TRUE
  )))
})

test_that("native source architecture requires a detectable GPU", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      bin <- tempfile("cuda-ml-source-bin-")
      dir.create(bin)
      file.symlink(Sys.which("getconf"), file.path(bin, "getconf"))
      writeLines(c("#!/bin/sh", "echo 14.2.0"), file.path(bin, "g++-14"))
      Sys.chmod(file.path(bin, "g++-14"), mode = "0755")
      Sys.setenv(CUDA_ML_CACHE_DIR = cache, PATH = bin)
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUDA_VISIBLE_DEVICES",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES",
          "CUDA_ML_CXX"
        )
      )
      suppressPackageStartupMessages(library(cuda.ml))

      error <- tryCatch(
        cuda_ml_install(source = TRUE, architectures = "native"),
        error = identity
      )
      list(
        error = conditionMessage(error),
        cache_exists = dir.exists(cache)
      )
    },
    args = list(cache = cache)
  )

  expect_match(
    state$error,
    'Unable to detect architectures = "native" with nvidia-smi.',
    fixed = TRUE
  )
  expect_match(state$error, 'architectures = "86-real"', fixed = TRUE)
  expect_false(state$cache_exists)
})

test_that("host source installation requires explicit build inputs", {
  cache <- tempfile("cuda-ml-source-cache-")

  state <- callr::r(
    function(cache) {
      Sys.setenv(CUDA_ML_CACHE_DIR = cache)
      Sys.unsetenv(
        c(
          "CUDA_HOME",
          "CUML_PREFIX",
          "CUML_CUDA_ARCHITECTURES",
          "CUDA_ML_CXX"
        )
      )
      suppressPackageStartupMessages(library(cuda.ml))

      error <- tryCatch(
        cuda_ml_install(source = TRUE, dependencies = "host"),
        error = identity
      )
      list(
        error = conditionMessage(error),
        cache_exists = dir.exists(cache)
      )
    },
    args = list(cache = cache)
  )

  expect_match(state$error, "requires explicit build inputs")
  expect_match(
    state$error,
    paste(
      "CUDA_HOME, CUML_PREFIX, CUML_CUDA_ARCHITECTURES,",
      "and CUDA_ML_CXX"
    ),
    fixed = TRUE
  )
  expect_false(state$cache_exists)
})

test_that("host source installation checks CUDA C++20 support before nvcc", {
  errors <- callr::r(function() {
    root <- tempfile("cuda-ml-toolkit-")
    bin <- file.path(root, "bin")
    dir.create(bin, recursive = TRUE)
    writeLines(c("#!/bin/sh", "echo 14.2.0"), file.path(bin, "g++"))
    writeLines(
      c("#!/bin/sh", "echo 'release 13.2, V13.2.86'"),
      file.path(bin, "nvcc")
    )
    Sys.chmod(file.path(bin, c("g++", "nvcc")), "0755")
    Sys.setenv(
      CUDA_ML_CACHE_DIR = file.path(root, "cache"),
      CUDA_HOME = root,
      CUML_PREFIX = root,
      CUDA_ML_CXX = file.path(bin, "g++"),
      PATH = paste(bin, Sys.getenv("PATH"), sep = .Platform$path.sep)
    )
    library(cuda.ml)
    check <- function(version) {
      cmake <- file.path(bin, "cmake")
      writeLines(c("#!/bin/sh", paste("echo cmake version", version)), cmake)
      Sys.chmod(cmake, "0755")
      tryCatch(
        cuda_ml_install(
          source = TRUE,
          dependencies = "host",
          architectures = "75-real"
        ),
        error = conditionMessage
      )
    }
    c(check("3.25.1"), check("3.25.2"))
  })
  expect_match(errors[[1L]], "CMake 3.25.2 or newer", fixed = TRUE)
  expect_match(
    errors[[2L]],
    "CUDA 13.4.3 toolchain (nvcc 13.4.92)",
    fixed = TRUE
  )
})

test_that("an installed source backend reports its own library versions", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  expect_identical(info$cuda_version, "13.4.3")
  expect_identical(info$rapids_version, "26.12")
  expect_identical(info$nvforest_version, "26.12.0")
  expect_identical(info$treelite_version, "4.8.1")
})

test_that("changing the cache cannot relabel a loaded source model", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  state <- callr::r(
    function(path) {
      library(cuda.ml)
      model <- cuda_ml_nvforest_load_model(path, device = "cpu")
      Sys.setenv(CUDA_ML_CACHE_DIR = tempfile("cuda-ml-fresh-cache-"))
      list(
        backend = cuda_ml_backend_info()$backend,
        versions = unserialize(cuda_ml_serialize(model))$backend
      )
    },
    args = list(
      path = normalizePath(test_path("fixtures", "nvforest", "xgboost.ubj"))
    )
  )
  expect_identical(state$backend, "source")
  expect_identical(state$versions$treelite_version, info$treelite_version)
})

test_that("replacing the source lock cannot relabel a loaded model", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  fields <- c("cuda_version", "treelite_version")

  for (reload in c(FALSE, TRUE)) {
    versions <- callr::r(
      function(path, reload, fields) {
        lib <- tempfile("cuda-ml-private-library-")
        dir.create(lib)
        stopifnot(file.copy(find.package("cuda.ml"), lib, recursive = TRUE))
        .libPaths(c(lib, .libPaths()))
        library(cuda.ml)
        model <- cuda_ml_nvforest_load_model(path, device = "cpu")
        state <- cuda_ml_serialize(model)
        lock <- file.path(
          lib,
          "cuda.ml",
          "artifacts",
          paste0(cuda_ml_backend_info()$platform, ".tsv")
        )
        old <- readLines(lock)
        if (reload) {
          # The CUDA runtime reports only major and minor versions.
          patched <- sub("^(# CUDA-Toolkit: .+)[.][0-9]+$", "\\1.999", old)
          stopifnot(!identical(old, patched))
          writeLines(patched, lock)
          detach("package:cuda.ml", unload = TRUE)
          library(cuda.ml)
          old <- patched
        }
        updated <- sub("^# Treelite: .*", "# Treelite: 0.0.0", old)
        stopifnot(!identical(old, updated))
        writeLines(updated, lock)

        restored <- cuda_ml_unserialize(state, device = "cpu")
        stopifnot(cuda_ml_runtime_audit())
        list(
          cuda_ml_backend_info()[fields],
          unserialize(cuda_ml_serialize(model))$backend[fields],
          unserialize(cuda_ml_serialize(restored))$backend[fields]
        )
      },
      args = list(
        path = normalizePath(test_path("fixtures", "nvforest", "xgboost.ubj")),
        reload = reload,
        fields = fields
      )
    )
    expect_identical(versions, rep(list(info[fields]), 3L))
  }
})

test_that("reloading rejects a source backend from another package version", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  error <- callr::r(
    function(path) {
      library(cuda.ml)
      cuda_ml_nvforest_load_model(path, device = "cpu")
      detach("package:cuda.ml", unload = TRUE)
      stopifnot(!isNamespaceLoaded("cuda.ml"))

      # Change only the installed package version, leaving symbols intact.
      lib <- tempfile("cuda-ml-private-library-")
      dir.create(lib)
      stopifnot(file.copy(find.package("cuda.ml"), lib, recursive = TRUE))
      .libPaths(c(lib, .libPaths()))
      meta <- file.path(lib, "cuda.ml", "Meta", "package.rds")
      pkg <- readRDS(meta)
      pkg$DESCRIPTION["Version"] <- paste0(pkg$DESCRIPTION["Version"], ".1")
      saveRDS(pkg, meta)
      tryCatch(library(cuda.ml), error = conditionMessage)
    },
    args = list(
      path = normalizePath(test_path("fixtures", "nvforest", "xgboost.ubj"))
    )
  )
  expect_match(error, "Restart R", fixed = TRUE)
})

test_that("the first restore loads the backend used to check compatibility", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  model <- cuda_ml_nvforest_load_model(
    test_path("fixtures", "nvforest", "xgboost.ubj"),
    device = "cpu"
  )
  versions <- callr::r(
    function(state) {
      library(cuda.ml)
      # Expose the same source files with the default download selection.
      original <- Sys.getenv(
        "CUDA_ML_CACHE_DIR",
        tools::R_user_dir("cuda.ml", "cache")
      )
      cache <- tempfile("cuda-ml-switched-cache-")
      dir.create(cache)
      stopifnot(file.symlink(
        file.path(original, "source-backends-v1"),
        file.path(cache, "source-backends-v1")
      ))
      # Switch after compatibility checks and before the first native call.
      registerS3method("as.integer", "switch_backend", function(x, ...) {
        Sys.setenv(CUDA_ML_CACHE_DIR = cache)
        unclass(x)
      })
      restored <- cuda_ml_unserialize(
        state,
        device = "cpu",
        align_bytes = structure(64L, class = "switch_backend")
      )
      stopifnot(identical(Sys.getenv("CUDA_ML_CACHE_DIR"), cache))
      unserialize(cuda_ml_serialize(restored))$backend
    },
    args = list(state = cuda_ml_serialize(model))
  )
  expect_identical(versions$treelite_version, info$treelite_version)
})

test_that("CPU installation checks the selected source build's dependencies", {
  info <- cuda_ml_backend_info()
  skip_if_not(info$backend == "source" && info$runtime_installed)
  skip_if_not(info$nvforest_cpu_runtime_installed)

  # Keep the installed libraries intact and change only the test selection.
  original <- Sys.getenv(
    "CUDA_ML_CACHE_DIR",
    tools::R_user_dir("cuda.ml", "cache")
  )
  cache <- tempfile("cuda-ml-source-upgrade-")
  dir.create(cache)
  on.exit(unlink(cache, recursive = TRUE))
  libraries <- c("source-backends-v1", "nvforest-cpu-backends-v1")
  stopifnot(
    file.symlink(file.path(original, libraries), file.path(cache, libraries)),
    file.copy(
      file.path(original, "backend-selection-v1"),
      cache,
      recursive = TRUE
    )
  )
  install <- function(path) {
    library(cuda.ml)
    before <- cuda_ml_backend_info()
    stopifnot(before$backend == "source", before$runtime_installed)
    cuda_ml_install(device = "cpu")
    cuda_ml_nvforest_load_model(path, device = "cpu")
    cuda_ml_backend_info()$backend
  }
  args <- list(
    path = normalizePath(test_path("fixtures", "nvforest", "xgboost.ubj"))
  )
  env <- c(CUDA_ML_CACHE_DIR = cache)
  expect_identical(callr::r(install, args = args, env = env), "source")

  # Shadow a linked library to simulate a broken host RAPIDS installation.
  file.create(file.path(cache, "libcuml.so"))
  env["LD_LIBRARY_PATH"] <- paste(
    cache,
    Sys.getenv("LD_LIBRARY_PATH"),
    sep = ":"
  )
  audit_error <- callr::r(
    function() {
      tryCatch(cuda.ml::cuda_ml_runtime_audit(), error = conditionMessage)
    },
    env = env
  )
  expect_match(audit_error, "libcuml.so", fixed = TRUE)
  expect_identical(callr::r(install, args = args, env = env), "download")
})
