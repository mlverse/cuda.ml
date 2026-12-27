# Run only when packaging a new set of backends. A normal configure must
# preserve the runtime and metadata of the published downloads.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, nzchar(args[[1L]]))
output <- args[[1L]]
cuml_artifact_root <- function() file.path("inst", "artifacts")
source("inst/build-tools/artifacts.R")

lock <- cuml_artifact_metadata()
artifacts <- cuml_artifact_lock()
runtime <- artifacts[
  nzchar(artifacts$runtime_extract_regex),
  c(
    "component",
    "package",
    "version",
    "filename",
    "url",
    "sha256",
    "size",
    "runtime_extract_regex"
  )
]
names(runtime)[[8L]] <- "extract_regex"
directory <- file.path(output, "runtime")
dir.create(directory, recursive = TRUE, showWarnings = FALSE)
utils::write.table(
  runtime,
  file = file.path(directory, paste0(lock[["Platform"]], ".tsv")),
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)

write_manifest <- function(fields, path) {
  writeLines(paste0(names(fields), ": ", fields), path)
}
write_manifest(
  c(
    Schema = "3",
    lock[c(
      "CUDA",
      "CUDA-Toolkit",
      "RAPIDS",
      "nvForest",
      "Platform",
      "Minimum-Driver"
    )]
  ),
  file.path(directory, "runtime.dcf")
)
write_manifest(
  c(
    Schema = "3",
    Backend = "download",
    `Build-Mode` = "release",
    cuml_backend_versions(),
    Platform = lock[["Platform"]],
    `Minimum-glibc` = "2.28",
    lock[c("Minimum-Driver", "Architectures")]
  ),
  file.path(output, "cuda-ml-backend.dcf")
)
