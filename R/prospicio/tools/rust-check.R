# Run by configure and configure.win before the package compiles (#1276).
# Finds cargo and rustc, on the PATH or in ~/.cargo/bin where rustup puts
# them, prints their versions in the installation log, and stops with a
# clear message when either is missing or rustc is older than the version
# DESCRIPTION's SystemRequirements names. The package never installs Rust
# itself (CRAN's policy for Rust).

sysreqs <- read.dcf("DESCRIPTION", fields = "SystemRequirements")[1, 1]
msrv <- regmatches(sysreqs, regexpr("(?<=rustc >= )[0-9]+\\.[0-9]+(\\.[0-9]+)?", sysreqs, perl = TRUE))
if (length(msrv) != 1) {
  stop("DESCRIPTION's SystemRequirements must name 'rustc >= <version>'", call. = FALSE)
}

install_help <- c(
  sprintf("Install Rust %s or later with rustup (https://rustup.rs/), or from your", msrv),
  "system's packages if they are recent enough:",
  "  Debian/Ubuntu: apt-get install cargo rustc",
  "  Fedora:        dnf install cargo rustc",
  "  macOS:         brew install rust",
  "On Windows, install Rust with rustup and add the GNU target that Rtools",
  "links with: rustup target add x86_64-pc-windows-gnu"
)

home_bin <- file.path(Sys.getenv("HOME"), ".cargo", "bin")
if (.Platform$OS.type == "windows") {
  home_bin <- file.path(Sys.getenv("USERPROFILE"), ".cargo", "bin")
}

tool_version <- function(tool) {
  path <- Sys.which(tool)
  if (!nzchar(path)) {
    candidate <- file.path(home_bin, paste0(tool, if (.Platform$OS.type == "windows") ".exe" else ""))
    if (file.exists(candidate)) path <- candidate
  }
  out <- if (nzchar(path)) {
    tryCatch(suppressWarnings(system2(path, "--version", stdout = TRUE, stderr = TRUE)), error = function(e) character())
  } else {
    character()
  }
  if (length(out) == 0 || !grepl("^[a-z]+ [0-9]", out[1])) {
    stop(paste(c(
      sprintf("------------------ [%s NOT FOUND] ------------------", toupper(tool)),
      sprintf("prospicio compiles Rust code and needs '%s', which was not found", tool),
      "on the PATH or in ~/.cargo/bin.",
      install_help,
      "------------------------------------------------------"
    ), collapse = "\n"), call. = FALSE)
  }
  out[1]
}

cargo <- tool_version("cargo")
rustc <- tool_version("rustc")
message("prospicio: using ", cargo)
message("prospicio: using ", rustc)

found <- regmatches(rustc, regexpr("[0-9]+\\.[0-9]+\\.[0-9]+", rustc))
if (utils::compareVersion(found, msrv) < 0) {
  stop(paste(c(
    "------------------ [RUST TOO OLD] ------------------",
    sprintf("prospicio needs rustc %s or later; this is rustc %s.", msrv, found),
    "With rustup: rustup update stable",
    install_help,
    "----------------------------------------------------"
  ), collapse = "\n"), call. = FALSE)
}
