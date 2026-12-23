"""Which PyTorch an env gets: on a node without containers (make install-torch, make all, make
ensure) and in the image. Runs the real recipes and scripts, with the installer, docker, the
GPU probes and torch itself stubbed."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
# What the recipes call, linked one by one: a GPU tool of this machine must not answer.
TOOLS = ("make sh awk cat chmod cp cut date dirname find git grep head hostname ln ls mkdir mv "
         "printf rm sed sha256sum sort stat tail test tr uname xargs").split()
PROBES = {"cu132": "nvidia-smi", "rocm7.2": "rocminfo", "cpu": None}
# A venv (its path in $venv) whose python imports a torch of version $torch.
STUB_VENV = f"""mkdir -p "$venv/bin" "$venv/stubs"
echo "__version__ = '$torch'" > "$venv/stubs/torch.py"
echo > "$venv/stubs/torchtitan.py"; echo > "$venv/stubs/torchft.py"
printf '#!/bin/sh\\nPYTHONPATH=%s exec {sys.executable} "$@"\\n' '"$(dirname "$0")/../stubs"' \\
  > "$venv/bin/python"
chmod +x "$venv/bin/python"
"""


def _pin(name: str) -> str:
    return re.search(rf"^{name} := (\S+)$", (REPO / "Makefile").read_text(), re.M).group(1)


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def node(tmp_path):
    """A node with the engine's sources: `run(backend, *make_args)` calls make there."""
    if Path("/opt/rocm/bin/rocminfo").exists():
        pytest.skip("pf_backend.sh finds this machine's own ROCm")
    src = tmp_path / "engine"
    shutil.copytree(REPO / "scripts", src / "scripts")
    for name in ("Makefile", "pyproject.toml"):
        shutil.copy(REPO / name, src / name)
    calls = tmp_path / "installs"
    calls.write_text("")
    installer = _script(tmp_path / "pip", f'echo "$*" >> {calls}; exit ${{PIP_EXIT:-0}}')

    def run(backend: str, *make_args: str, installer: Path = installer, **env: str):
        bin_dir = tmp_path / f"bin-{backend}"
        if not bin_dir.exists():
            bin_dir.mkdir()
            for tool in TOOLS:
                (bin_dir / tool).symlink_to(shutil.which(tool))
            if (probe := PROBES[backend]) is not None:
                _script(bin_dir / probe, "echo 580.1")
        env = {"PATH": str(bin_dir), "HOME": str(tmp_path / "home"), **env}
        proc = subprocess.run(["make", f"UV_PIP_CMD={installer}", *make_args], cwd=src, env=env,
                              capture_output=True, text=True, timeout=60)
        return proc, calls.read_text().splitlines()

    def venv(torch: str) -> None:
        subprocess.run(["sh", "-ec", STUB_VENV], check=True,
                       env={**os.environ, "venv": str(src / ".venv"), "torch": torch})

    venv(_pin("TORCH_VERSION") + "+cu132")
    run.src, run.venv = src, venv
    return run


@pytest.mark.parametrize(("backend", "pin"), [
    ("cu132", "TORCH_VERSION"), ("cpu", "TORCH_VERSION"), ("rocm7.2", "ROCM_TORCH_VERSION")])
def test_a_node_installs_the_pinned_nightly_not_the_newest(node, backend, pin):
    proc, installs = node(backend, "install-torch")
    assert proc.returncode == 0, proc.stderr
    [install] = installs
    assert f"/nightly/{backend}/torch-{_pin(pin)}%2B{backend}-cp" in install


def test_only_an_explicit_make_argument_changes_the_pin(node):
    """A TORCH_VERSION that happens to be set on one machine must not."""
    _, installs = node("cu132", "install-torch", TORCH_VERSION="9.9.9")
    _, installs = node("cu132", "install-torch", "TORCH_VERSION=2.18.0.dev20270101")
    assert [re.search(r"torch-(.*?)%2B", i).group(1) for i in installs] == [
        _pin("TORCH_VERSION"), "2.18.0.dev20270101"]


def test_a_nightly_that_is_gone_fails_with_its_version_and_installs_no_other(node):
    proc, installs = node("cu132", "install-torch", PIP_EXIT="1")
    assert proc.returncode != 0
    assert f"could not install torch {_pin('TORCH_VERSION')} for cu132" in proc.stderr
    assert "HTTP 403" in proc.stderr
    assert len(installs) == 1


def test_a_missing_uv_is_not_called_a_missing_nightly(node, tmp_path):
    proc, _ = node("cu132", "install-torch", installer=tmp_path / "no-uv")
    assert proc.returncode != 0
    assert "not found" in proc.stderr
    assert "could not install torch" not in proc.stderr


def test_show_backend_needs_no_venv(node):
    shutil.rmtree(node.src / ".venv")
    proc, installs = node("rocm7.2", "show-backend")
    assert proc.stdout == f"rocm7.2: torch {_pin('ROCM_TORCH_VERSION')}\n"
    assert installs == []


def test_make_all_fails_when_a_later_package_replaced_torch(node):
    done = [f"--old-file={t}" for t in ("setup-env", "sync-project", "install-torch",
                                       "install-torchtt-ft", "install-rclone")]
    proc, _ = node("cu132", "all", *done)
    assert proc.returncode == 0, proc.stderr
    node.venv("2.17.0")
    proc, _ = node("cu132", "all", *done)
    assert proc.returncode != 0
    assert f"torch 2.17.0 is installed, not the pinned {_pin('TORCH_VERSION')}" in proc.stderr


def _ensure(node, tmp_path, *make_args, torch: str):
    """`make ensure`, its build stubbed to end up with `torch`: (the process, whether it
    built one, the saved envs)."""
    fake_make = _script(tmp_path / "fake-make", f"""
case "$1" in build-into) ;; *) exit 0;; esac
echo BUILT; venv=${{2#VENV=}} torch={torch}
{STUB_VENV}""")
    proc, _ = node("cu132", "ensure", f"MAKE={fake_make}", *make_args,
                   PF_ENV_CACHE_DIR=str(tmp_path / "cache"))
    return proc, "BUILT" in proc.stdout, sorted((tmp_path / "cache").glob("env-*"))


def test_a_saved_env_is_named_after_its_torch_and_rebuilt_when_the_pin_changes(node, tmp_path):
    pin = _pin("TORCH_VERSION")
    proc, built, [env] = _ensure(node, tmp_path, torch=f"{pin}+cu132")
    assert proc.returncode == 0, proc.stderr
    assert built
    assert pin in env.name
    assert (node.src / ".venv").resolve() == env / ".venv"
    _, built, envs = _ensure(node, tmp_path, torch="unused")
    assert (built, envs) == (False, [env])  # a week later, the same one

    newer = "2.18.0.dev20270101"
    proc, built, envs = _ensure(node, tmp_path, f"TORCH_VERSION={newer}", torch=f"{newer}+cu132")
    assert proc.returncode == 0, proc.stderr
    assert built
    assert env in envs  # a job may still be running from it
    assert newer in (node.src / ".venv").resolve().parent.name


def test_an_env_whose_torch_was_replaced_is_neither_saved_nor_reused(node, tmp_path):
    """uv replaces a pre-release without an error when a later package needs a release."""
    pin = _pin("TORCH_VERSION")
    proc, _, envs = _ensure(node, tmp_path, torch="2.17.0")
    assert proc.returncode != 0
    assert f"torch 2.17.0 is installed, not the pinned {pin}" in proc.stderr
    assert envs == []

    _, _, [env] = _ensure(node, tmp_path, torch=f"{pin}+cu132")
    (env / ".venv/stubs/torch.py").write_text("__version__ = '2.17.0'\n")
    proc, built, _ = _ensure(node, tmp_path, torch=f"{pin}+cu132")
    assert proc.returncode == 0, proc.stderr
    assert built


# ------------------------------------------------------------------ the image
def test_the_image_build_refuses_to_pick_a_torch_itself(tmp_path):
    """Both stages that install torch, run without a TORCH_VERSION."""
    dockerfile = (REPO / "docker/engine.Dockerfile").read_text()
    steps = [s for s in re.findall(r"^RUN ((?:.*\\\n)*.*)$", dockerfile, re.M)
             if "TORCH_VERSION" in s]
    assert len(steps) == 2
    calls = tmp_path / "installs"
    _script(tmp_path / "uv", f'echo "$*" >> {calls}')
    for step in steps:
        body = re.sub(r"--mount=\S+ \\\n", "", step)
        proc = subprocess.run(["sh", "-c", body], capture_output=True, text=True, cwd=tmp_path,
                              env={"PATH": f"{tmp_path}:/usr/bin:/bin", "VIRTUAL_ENV": "/none",
                                   "PYTORCH_BASE_URL": "https://index", "CUDA_TAG": "cu132"})
        assert proc.returncode != 0
        assert "no TORCH_VERSION" in proc.stderr
    assert not calls.exists()


@pytest.mark.parametrize(("cuda_tag", "pin"), [
    ("cu132", "TORCH_VERSION"), ("rocm7.2", "ROCM_TORCH_VERSION")])
def test_the_image_is_built_with_the_makefiles_pin(tmp_path, cuda_tag, pin):
    _script(tmp_path / "docker", f"""echo "$*" >> {tmp_path}/calls
while [ $# -gt 0 ]; do [ "$1" != --iidfile ] || echo sha256:0123456789abcdef > "$2"; shift; done""")
    env = {k: v for k, v in os.environ.items() if k != "TORCH_VERSION"}
    env |= {"PATH": f"{tmp_path}:{env['PATH']}", "CUDA_TAG": cuda_tag, "TARGETS": "train",
            "TORCHTITAN_DIR": str(REPO), "TORCHFT_DIR": str(REPO)}  # any git checkout will do
    subprocess.run([REPO / "docker/build-engine-image.sh"], env=env, check=True,
                   capture_output=True, timeout=60)
    assert f"--build-arg TORCH_VERSION={_pin(pin)} " in (tmp_path / "calls").read_text()


@pytest.mark.parametrize("left, public, code", [
    ("notes.txt", "1", 1), ("notes.txt", "0", 0), ("build/lib/old.py", "1", 1), (None, "1", 0)])
def test_only_committed_files_go_into_a_public_image(tmp_path, left, public, code):
    checkout = tmp_path / "engine"
    subprocess.run(["git", "clone", "-q", "--depth=1", f"file://{REPO}", checkout], check=True)
    shutil.copy(REPO / "docker/build-engine-image.sh", checkout / "docker")
    git = ["git", "-C", checkout, "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-qam", "script", "--allow-empty"], check=True)
    if left:
        (checkout / left).parent.mkdir(parents=True, exist_ok=True)
        (checkout / left).write_text("mine")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "docker", f'''echo "$*" >> {tmp_path}/calls
while [ $# -gt 0 ]; do [ "$1" != --iidfile ] || echo sha256:0 > "$2"; shift; done''')

    env = os.environ | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "PUBLIC": public,
                        "TARGETS": "train", "TORCHTITAN_DIR": str(checkout),
                        "TORCHFT_DIR": str(checkout)}
    proc = subprocess.run([checkout / "docker/build-engine-image.sh"], env=env,
                          capture_output=True, text=True, timeout=60)

    assert proc.returncode == code, proc.stderr
    assert (tmp_path / "calls").exists() == (code == 0)
