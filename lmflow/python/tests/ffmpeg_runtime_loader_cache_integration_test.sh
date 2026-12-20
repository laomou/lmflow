#!/usr/bin/env bash
# Integration regression for the glibc loader-cache fallback used by the
# allocator/sanitizer-safe FFmpeg preflight. This test must run as root because
# it temporarily registers a non-standard directory with ldconfig.
set -euo pipefail
export LC_ALL=C

if [[ ${EUID} -ne 0 ]]; then
  echo "ffmpeg_runtime_loader_cache_integration_test: must run as root" >&2
  exit 77
fi

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <ffmpeg-lib-dir> <allocator-test> <allocator-dso>" >&2
  exit 2
fi

ffmpeg_lib_dir=$(realpath "$1")
allocator_test=$(realpath "$2")
allocator_dso=$(realpath "$3")
cache_dir=
conf_file=

cleanup() {
  if [[ -n ${conf_file} ]]; then
    rm -f -- "${conf_file}"
  fi
  if [[ -n ${cache_dir} ]]; then
    rm -rf -- "${cache_dir}"
  fi
  if [[ -n ${conf_file} ]]; then
    ldconfig
  fi
}
trap cleanup EXIT

cache_dir=$(mktemp -d /tmp/lmflow-ffmpeg-loader-cache-XXXXXX)
# mktemp creates the file atomically, so concurrent runs and pre-existing system
# configuration cannot be overwritten or removed by this test.
conf_file=$(mktemp --suffix=.conf \
  /etc/ld.so.conf.d/lmflow-ffmpeg-loader-cache-test-XXXXXX)

shopt -s nullglob
library_names=(libavutil libswresample libswscale libavcodec libavformat libavdevice)
libraries=()
for library in "${library_names[@]}"; do
  matches=("${ffmpeg_lib_dir}"/"${library}".so.*)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "ffmpeg_runtime_loader_cache_integration_test: no ${library} libraries in ${ffmpeg_lib_dir}" >&2
    exit 1
  fi
  libraries+=("${matches[@]}")
done
cp -a "${libraries[@]}" "${cache_dir}/"

# Select the real SONAME entry, not the unversioned linker symlink.
avutil_name=
for library in "${cache_dir}"/libavutil.so.*; do
  [[ -f ${library} ]] || continue
  if ! soname=$(readelf -d "${library}" | awk '/\(SONAME\)/ { gsub(/[][]/, "", $5); print $5 }'); then
    continue
  fi
  if [[ $(basename "${library}") == "${soname}" ]]; then
    avutil_name=${soname}
    break
  fi
done
if [[ -z ${avutil_name} || ! -f ${cache_dir}/${avutil_name} ]]; then
  echo "ffmpeg_runtime_loader_cache_integration_test: could not identify the libavutil SONAME entry" >&2
  exit 1
fi

printf '%s\n' "${cache_dir}" > "${conf_file}"
ldconfig
if ! ldconfig -p | awk -v dir="${cache_dir}/" 'index($0, dir) { found = 1 } END { exit !found }'; then
  echo "ffmpeg_runtime_loader_cache_integration_test: ldconfig did not register ${cache_dir}" >&2
  exit 1
fi

# Neither the explicit LMFlow override nor LD_LIBRARY_PATH may participate:
# only /etc/ld.so.cache can resolve the copied runtime libraries.
env -u LMFLOW_FFMPEG_LIBRARY_DIR -u LD_LIBRARY_PATH \
  LD_PRELOAD="${allocator_dso}" \
  "${allocator_test}" --check-allocator "${cache_dir}/${avutil_name}"
