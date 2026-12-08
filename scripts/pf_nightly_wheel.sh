#!/bin/sh
# Print the URL of one wheel on a PyTorch nightly index, for the Python of a venv:
#
#   sh scripts/pf_nightly_wheel.sh <index-url> <dist> <version> <python> [<tags>]
#   sh scripts/pf_nightly_wheel.sh https://download.pytorch.org/whl/nightly/cu132 \
#       torch 2.17.0.dev20261207 .venv/bin/python
#
# The nightly index lists only the last few weeks of builds, so a pinned nightly drops out
# of it ("there is no version of torch==...") while its wheel file is still served.
# Installing a pin by this URL keeps it installable. The index's last path component is
# the backend (cu132), which is also the wheel's local version. <tags> is the wheel's
# python-abi tag pair; it defaults to the venv Python's (cp312-cp312), and a wheel built
# for every Python passes its own (torchvision's nightlies are py3-none). Used by the Makefile, scripts/nix_dev_setup.sh and
# docker/engine.Dockerfile.
#
# POSIX sh, invoked as `sh scripts/pf_nightly_wheel.sh` (see scripts/pf_backend.sh).
set -eu
index=${1%/} dist=$2 version=$3 python=$4
backend=${index##*/}
if [ $# -ge 5 ]; then
	tags=$5
else
	tags=$("$python" -c 'import sys; print("cp%d%d-cp%d%d" % (sys.version_info[:2] * 2))')
fi
printf '%s/%s-%s%%2B%s-%s-manylinux_2_28_%s.whl\n' \
	"$index" "$dist" "$version" "$backend" "$tags" "$(uname -m)"
