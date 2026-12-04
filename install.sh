#!/bin/sh
# mot installer for Linux and macOS.
#
# Downloads the pre-built release archive from GitHub, verifies it against the
# SHA-256 checksum published next to it, and installs `mot` into ~/.local/bin.
#
# Environment:
#   MOT_VERSION      release tag to install, e.g. v0.1.0 (default: latest)
#   MOT_INSTALL_DIR  install directory (default: ~/.local/bin)
#   MOT_YES=1        skip the confirmation prompt (required when no terminal is available)
#   MOT_REPO         GitHub owner/repo (default: GuillemCastro/mot)

set -eu

REPO="${MOT_REPO:-GuillemCastro/mot}"
VERSION="${MOT_VERSION:-latest}"
INSTALL_DIR="${MOT_INSTALL_DIR:-$HOME/.local/bin}"
GITHUB="https://github.com/${REPO}"

if [ -t 2 ]; then
  BOLD=$(printf '\033[1m'); RED=$(printf '\033[31m'); YELLOW=$(printf '\033[33m'); RESET=$(printf '\033[0m')
else
  BOLD=''; RED=''; YELLOW=''; RESET=''
fi

die() {
  printf '%serror:%s %s\n' "$RED" "$RESET" "$*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

warn_and_confirm() {
  {
    if [ -t 0 ]; then
      # Script was run from a file: the user had a chance to read it.
      printf '%s%sWarning:%s this will download mot from GitHub and install it to %s/mot\n' "$BOLD" "$YELLOW" "$RESET" "$INSTALL_DIR"
      printf '\n'
      printf 'Safer alternatives:\n'
      printf '  - download a binary:  %s/releases\n' "$GITHUB"
      printf '  - build with cargo:   cargo install --git %s mot\n' "$GITHUB"
      printf '\n'
    else
      # stdin is not a terminal: the script is being piped into the shell (curl | sh).
      printf '%s%s============================== WARNING ==============================%s\n' "$BOLD" "$YELLOW" "$RESET"
      printf '\n'
      printf '%sRunning scripts piped from the internet is unsafe.%s Only continue if you\n' "$BOLD" "$RESET"
      printf 'trust %s and have read this script.\n' "$GITHUB"
      printf '\n'
      printf 'If you continue, this script will:\n'
      printf '  1. download a pre-built mot release binary from GitHub\n'
      printf '  2. check it against the SHA-256 checksum published with that release\n'
      printf '  3. install it as %s/mot\n' "$INSTALL_DIR"
      printf '\n'
      printf 'The checksum only detects a corrupted or altered download. It cannot help if\n'
      printf 'the release itself, or this script, has been tampered with.\n'
      printf '\n'
      printf '%sSafer alternatives (recommended):%s\n' "$BOLD" "$RESET"
      printf '  - Download a pre-built binary yourself from\n'
      printf '        %s/releases\n' "$GITHUB"
      printf '    and verify its .sha256 file manually.\n'
      printf '  - Build it from source with cargo:\n'
      printf '        cargo install --git %s mot\n' "$GITHUB"
      printf '\n'
      printf '%s%s=====================================================================%s\n' "$BOLD" "$YELLOW" "$RESET"
      printf '\n'
    fi
  } >&2

  if [ "${MOT_YES:-}" = "1" ]; then
    printf 'MOT_YES=1 set, continuing without confirmation.\n' >&2
    return
  fi

  # stdin is usually the script itself (curl | sh), so prompt on the terminal.
  printf 'Continue? [y/N] ' >&2
  answer=''
  if ! read -r answer </dev/tty 2>/dev/null; then
    printf '\n' >&2
    die "no terminal available to confirm; re-run interactively or set MOT_YES=1"
  fi
  case "$answer" in
    y | Y | yes | YES | Yes) ;;
    *) die "aborted" ;;
  esac
}

detect_target() {
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Linux) os_part="unknown-linux-gnu" ;;
    Darwin) os_part="apple-darwin" ;;
    *) die "unsupported OS: $os (see ${GITHUB}/releases)" ;;
  esac
  case "$arch" in
    x86_64 | amd64) arch_part="x86_64" ;;
    aarch64 | arm64) arch_part="aarch64" ;;
    *) die "unsupported architecture: $arch (see ${GITHUB}/releases)" ;;
  esac
  TARGET="${arch_part}-${os_part}"
  case "$TARGET" in
    x86_64-unknown-linux-gnu | aarch64-unknown-linux-gnu | x86_64-apple-darwin | aarch64-apple-darwin) ;;
    *) die "no pre-built binary for ${TARGET}" ;;
  esac
}

resolve_version() {
  if [ "$VERSION" = "latest" ]; then
    url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "${GITHUB}/releases/latest") \
      || die "could not resolve the latest release of ${REPO}"
    VERSION=${url##*/}
  fi
  case "$VERSION" in
    [0-9]*) VERSION="v${VERSION}" ;;
  esac
  case "$VERSION" in
    v[0-9]*.[0-9]*.[0-9]*) ;;
    *) die "unexpected release tag: ${VERSION}" ;;
  esac
  case "$VERSION" in
    *[!A-Za-z0-9._+-]*) die "unexpected release tag: ${VERSION}" ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d ' ' -f 1
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | sed 's/^.*= *//'
  else
    die "no SHA-256 tool found (need sha256sum, shasum or openssl)"
  fi
}

main() {
  need curl
  need tar
  need uname
  need mktemp

  warn_and_confirm
  detect_target
  resolve_version

  name="mot-${VERSION}-${TARGET}"
  archive="${name}.tar.gz"
  base="${GITHUB}/releases/download/${VERSION}"

  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT INT TERM HUP

  printf 'Downloading %s (%s)...\n' "$archive" "$VERSION" >&2
  curl -fSL --progress-bar --proto '=https' --tlsv1.2 -o "${tmp}/${archive}" "${base}/${archive}" \
    || die "download failed: ${base}/${archive}"
  curl -fsSL --proto '=https' --tlsv1.2 -o "${tmp}/${archive}.sha256" "${base}/${archive}.sha256" \
    || die "could not download checksum: ${base}/${archive}.sha256"

  expected=$(cut -d ' ' -f 1 "${tmp}/${archive}.sha256" | head -n 1 | tr 'A-F' 'a-f')
  case "$expected" in
    *[!0-9a-f]* | '') die "malformed checksum file" ;;
  esac
  [ "${#expected}" -eq 64 ] || die "malformed checksum file"

  actual=$(sha256_of "${tmp}/${archive}" | tr 'A-F' 'a-f')
  if [ "$actual" != "$expected" ]; then
    die "checksum mismatch for ${archive}
  expected: ${expected}
  actual:   ${actual}"
  fi
  printf 'Checksum OK (sha256 %s)\n' "$actual" >&2

  tar -xzf "${tmp}/${archive}" -C "$tmp" "${name}/mot" || die "could not extract ${archive}"

  mkdir -p "$INSTALL_DIR"
  # Stage next to the destination, then rename: atomic, and safe if mot is running.
  cp "${tmp}/${name}/mot" "${INSTALL_DIR}/.mot.new.$$"
  chmod 755 "${INSTALL_DIR}/.mot.new.$$"
  mv -f "${INSTALL_DIR}/.mot.new.$$" "${INSTALL_DIR}/mot"

  printf '%sInstalled%s mot %s to %s/mot\n' "$BOLD" "$RESET" "$VERSION" "$INSTALL_DIR" >&2
  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) printf 'Note: %s is not in your PATH. Add it, e.g.:\n  export PATH="%s:$PATH"\n' "$INSTALL_DIR" "$INSTALL_DIR" >&2 ;;
  esac
}

main "$@"
