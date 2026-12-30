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

tool_path <- function(tool) {
  path <- Sys.which(tool)
  if (!nzchar(path)) {
    candidate <- file.path(home_bin, paste0(tool, if (.Platform$OS.type == "windows") ".exe" else ""))
    if (file.exists(candidate)) path <- candidate
  }
  path
}

tool_version <- function(tool) {
  path <- tool_path(tool)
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

# On Windows the package's DLL is linked by Rtools' GCC. Since Rust 1.101
# thread-local data sits in the DLL's TLS section, and GNU ld before 2.44
# (Rtools45 has 2.43) also relocates the offsets into that section, so R
# crashes at the first use. The LLD that comes with rustc links it
# correctly: src/rust-lld.specs tells GCC to use it (src/Makevars.win).
# Older compilers, which only the CRAN tarball accepts, keep Rtools' own
# linker: their thread-local data does not use that section.
if (.Platform$OS.type == "windows") {
  unlink(file.path("src", "rust-lld.specs"))
}
if (.Platform$OS.type == "windows" && utils::compareVersion(found, "1.101.0") >= 0) {
  specs <- file.path("src", "rust-lld.specs")
  rustc_path <- tool_path("rustc")
  sysroot <- system2(rustc_path, c("--print", "sysroot"), stdout = TRUE)[1]
  host <- sub("^host: ", "", grep("^host: ", system2(rustc_path, "-vV", stdout = TRUE), value = TRUE))
  lld <- file.path(sysroot, "lib", "rustlib", host, "bin", "gcc-ld", "ld.lld.exe")
  if (file.exists(lld)) {
    # The folder's short path has no spaces, which a specs file would split
    # at. The file keeps its name: Rust's wrapper refuses to run as LDLLD~1.
    lld <- file.path(gsub("\\", "/", utils::shortPathName(dirname(lld)), fixed = TRUE), basename(lld))
    writeLines(c("*linker:", lld, ""), specs)
    message("prospicio: linking with rustc's LLD, ", lld)
  } else {
    ld <- tryCatch(suppressWarnings(system2("ld", "--version", stdout = TRUE, stderr = TRUE)), error = function(e) "")[1]
    ld_version <- regmatches(ld, regexpr("[0-9]+\\.[0-9]+(\\.[0-9]+)?", ld))
    if (length(ld_version) != 1 || utils::compareVersion(ld_version, "2.44") < 0) {
      stop(paste(c(
        "------------------ [NO USABLE LINKER] ------------------",
        "prospicio needs the LLD linker that comes with Rust, or GNU ld 2.44",
        sprintf("or later. %s does not exist, and Rtools has:", lld),
        if (nzchar(ld)) ld else "no ld on the PATH",
        "Install Rust with rustup (https://rustup.rs/), which includes LLD.",
        "--------------------------------------------------------"
      ), collapse = "\n"), call. = FALSE)
    }
    message("prospicio: linking with ", ld)
  }
}
