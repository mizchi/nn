#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$(cd "$script_dir/../.." && pwd)"

git -C "$repo_dir" submodule update --init --recursive deps/wgpu-native
make -C "$repo_dir/deps/wgpu-native" lib-native-release
