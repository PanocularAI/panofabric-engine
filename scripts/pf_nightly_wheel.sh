#!/bin/sh
# Print the URL of one wheel on a PyTorch nightly index, for the Python of a venv:
#
#   sh scripts/pf_nightly_wheel.sh <index-url> <dist> <version> <python>
#   sh scripts/pf_nightly_wheel.sh https://download.pytorch.org/whl/nightly/cu130 \
#       torch 2.15.0.dev20260928 .venv/bin/python
#
# The nightly index lists only the last few weeks of builds, so a pinned nightly drops out
# of it ("there is no version of torch==...") while its wheel file is still served.
# Installing a pin by this URL keeps it installable. The index's last path component is
# the backend (cu130), which is also the wheel's local version. Used by the Makefile,
# scripts/nix_dev_setup.sh and docker/engine.Dockerfile.
#
# POSIX sh, invoked as `sh scripts/pf_nightly_wheel.sh` (see scripts/pf_backend.sh).
set -eu
index=${1%/} dist=$2 version=$3 python=$4
backend=${index##*/}
tag=$("$python" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
printf '%s/%s-%s%%2B%s-%s-%s-manylinux_2_28_%s.whl\n' \
	"$index" "$dist" "$version" "$backend" "$tag" "$tag" "$(uname -m)"
