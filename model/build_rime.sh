#!/usr/bin/env bash
# Build librime 1.10.0 + librime-octagram (build_grammar + plugin) from source.
# Works on Ubuntu 22.04 (Colab) and 24.04. Output: $PREFIX/{bin,lib,include}
set -euo pipefail
PREFIX=${PREFIX:-/opt/rime}
SRC=${SRC:-/tmp/rime-src}
LIBRIME_TAG=1.10.0
OCTAGRAM_REV=57d18b9f58e5284bd891d559f6bdd16cf60341e9   # 2026-08 master; includes encoder fix c030e30
export DEBIAN_FRONTEND=noninteractive
if [ -x "$PREFIX/bin/build_grammar" ] && [ -f "$PREFIX/lib/librime.so" ]; then echo "rime already built in $PREFIX"; exit 0; fi
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git cmake ninja-build g++ libboost-dev libboost-regex-dev libboost-locale-dev \
  libgoogle-glog-dev libleveldb-dev libmarisa-dev libopencc-dev libyaml-cpp-dev pkg-config >/dev/null
mkdir -p "$SRC"; cd "$SRC"
[ -d librime ] || git clone -q --depth 1 --branch "$LIBRIME_TAG" https://github.com/rime/librime.git
if [ ! -d librime/plugins/octagram ]; then
  git clone -q https://github.com/lotem/librime-octagram.git librime/plugins/octagram
  git -C librime/plugins/octagram checkout -q "$OCTAGRAM_REV"
  # upstream fix c030e30 (2026-07): non-BMP / Ext-A chars (e.g. U+35CE, U+20D71) collapsed in the old encoder
  grep -q "u <<= 7;" librime/plugins/octagram/src/gram_encoding.cc || sed -i 's/^\(\s*\)\*e++ = char(((u >> 25) \& 0x7F) | 0x80);/&\n\1u <<= 7;/' librime/plugins/octagram/src/gram_encoding.cc
  grep -q "u <<= 7;" librime/plugins/octagram/src/gram_encoding.cc || { echo "encoder patch failed"; exit 1; }
fi
cmake -S librime -B librime/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DBUILD_TEST=OFF -DBUILD_MERGED_PLUGINS=ON -DENABLE_EXTERNAL_PLUGINS=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--no-as-needed -lboost_regex" -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -lboost_regex" >/dev/null   # boost<1.76: regex is not header-only
cmake --build librime/build -j"$(nproc)"
$SUDO cmake --install librime/build >/dev/null
$SUDO mkdir -p "$PREFIX/bin"
$SUDO cp "$(find librime/build -type f -name build_grammar -perm -u+x | head -1)" "$PREFIX/bin/"
ls -la "$PREFIX/bin" "$PREFIX/lib" | head -30
echo "RIME_BUILD_OK"
