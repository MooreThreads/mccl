#!/bin/bash
#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -e

workdir="$(cd -- "$(dirname "$0")" >/dev/null 2>&1; pwd -P)"

op_type="install"
install_prefix="/usr/local/musa"

usage() {
    cat << EOF
MCCL install script
Usage:
  $0 <options>
    -i, --install              Install MCCL artifacts.
    -u, --uninstall            Uninstall MCCL artifacts from the prefix.
    -d, --prefix <PATH>        Installation prefix. Default: /usr/local/musa
    -h, --help                 Show this help message.

Examples:
  $0 --install --prefix /usr/local/musa
  $0 --uninstall --prefix /usr/local/musa
EOF
}

die() {
    echo "$*" >&2
    exit 2
}

payload_dir() {
    if [ -d "${workdir}/lib" ] || [ -d "${workdir}/include" ] || [ -d "${workdir}/bin" ]; then
        echo "${workdir}"
        return
    fi

    if [ -d "${workdir}/build/lib" ] || [ -d "${workdir}/build/include" ] || [ -d "${workdir}/build/bin" ]; then
        echo "${workdir}/build"
        return
    fi

    die "No installable artifacts found. Build first or run this script from an extracted package."
}

copy_dir_contents() {
    local src_dir="$1"
    local dst_dir="$2"

    if [ -d "${src_dir}" ]; then
        mkdir -p "${dst_dir}"
        cp -a -P "${src_dir}/." "${dst_dir}/"
    fi
}

install_func() {
    local src_root
    src_root="$(payload_dir)"

    mkdir -p "${install_prefix}"
    copy_dir_contents "${src_root}/lib" "${install_prefix}/lib"
    copy_dir_contents "${src_root}/include" "${install_prefix}/include"
    copy_dir_contents "${src_root}/bin" "${install_prefix}/bin"
    copy_dir_contents "${src_root}/cmake" "${install_prefix}/cmake"

    if [ -d "${src_root}/lib/pkgconfig" ]; then
        mkdir -p "${install_prefix}/lib/pkgconfig"
        cp -a -P "${src_root}/lib/pkgconfig/." "${install_prefix}/lib/pkgconfig/"
    fi

    echo -E "Please export ${install_prefix}/lib to LD_LIBRARY_PATH in ~/.bashrc"
    echo -E "export LD_LIBRARY_PATH=${install_prefix}/lib:\${LD_LIBRARY_PATH}"
}

uninstall_func() {
    rm -rf "${install_prefix}"/lib/libmccl*
    rm -rf "${install_prefix}"/lib/pkgconfig/mccl.pc
    rm -rf "${install_prefix}"/include/mccl*
    rm -rf "${install_prefix}"/cmake/FindMCCL.cmake
    rm -rf "${install_prefix}"/bin/mcclras

    echo -E "Please remove following line in ~/.bashrc if necessary"
    echo -E "export LD_LIBRARY_PATH=${install_prefix}/lib:\${LD_LIBRARY_PATH}"
}

TEMP=$(getopt -o iud:h --long install,uninstall,prefix:,help -n 'install.sh' -- "$@")

if [ $? != 0 ]; then
    echo "Error: Failed to parse command-line options. Use --help for usage." >&2
    exit 1
fi

eval set -- "${TEMP}"

while true; do
    case "$1" in
        -i|--install)
            op_type="install"
            shift
            ;;
        -u|--uninstall)
            op_type="uninstall"
            shift
            ;;
        -d|--prefix)
            install_prefix="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "Internal error!" >&2
            exit 1
            ;;
    esac
done

case "${op_type}" in
    install)
        echo "install MCCL ..."
        install_func
        ;;
    uninstall)
        echo "uninstall MCCL ..."
        uninstall_func
        ;;
esac
