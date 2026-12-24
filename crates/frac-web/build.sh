#!/usr/bin/env bash
# Builds the browser module: out/frac_web.wasm (or the path given as $1).
# Needs `rustup target add wasm32-unknown-unknown`.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:-out/frac_web.wasm}"
target="${CARGO_TARGET_DIR:-target}"
# no local paths in the module
export RUSTFLAGS="--remap-path-prefix=$PWD=shardwright --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo"
cargo rustc --release -p frac-web --target wasm32-unknown-unknown --crate-type cdylib \
  --config 'profile.release.debug=0' \
  --config 'profile.release.codegen-units=1' \
  --config 'profile.release.panic="abort"' \
  --config 'profile.release.strip=true'
mkdir -p "$(dirname "$out")"
cp "$target/wasm32-unknown-unknown/release/frac_web.wasm" "$out"
echo "$out: $(wc -c < "$out") bytes"
