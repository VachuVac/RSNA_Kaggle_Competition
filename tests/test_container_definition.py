"""The Training Container definition keeps the milestone 2 decisions (ADR-0003, ADR-0006).

The label image (milestone 6) keeps the same mount and CUDA rules.
"""

import json
import re
from pathlib import Path

import yaml

from rsna.config import load_paths

ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = ROOT / "env" / "docker"
PIP_FILES = ("requirements.txt", "requirements.lock.txt")
CUDA_CEILING = (12, 8)
# Never run in the Submission notebook, so free of the Kaggle Runtime's versions: current JupyterLab
# needs a newer jupyter-lsp than Kaggle's JupyterLab 3.6.8 does.
LOCAL_ONLY = {"jupyterlab", "jupyter-lsp"}
DICOM_DECODERS = ("pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg")
PREP_ENV_LOCK = ROOT / "env" / "windows-prep" / "requirements.lock.txt"
PREP_ENV_YML = ROOT / "env" / "windows-prep" / "environment.yml"
RAM_CACHE_GB = 70
# Memory the WSL VM sees (docs/environment.md); swap is 0, so tmpfs + shm must leave the run room.
WSL_VM_GB = 283


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(filename):
    text = (DOCKER_DIR / filename).read_text(encoding="utf8")
    return parse_pins(text)


def parse_pins(text):
    lines = [ln.split("#")[0].strip() for ln in text.splitlines()]
    return {normalize(name): version for name, version in (ln.split("==") for ln in lines if "==" in ln)}


def compose_file():
    return yaml.safe_load((DOCKER_DIR / "compose.yaml").read_text(encoding="utf8"))


def services():
    return compose_file()["services"]


def train_service():
    return services()["train"]


def jupyter_service():
    return services()["jupyter"]


def label_service():
    return services()["label"]


def training_image_services():
    return {name: s for name, s in services().items() if s["image"] == train_service()["image"]}


def dockerfile(filename="Dockerfile"):
    return (DOCKER_DIR / filename).read_text(encoding="utf8")


def label_dockerfile():
    return dockerfile("label.Dockerfile")


def test_shared_packages_have_the_kaggle_runtime_version():
    kaggle = pins("kaggle-runtime.txt")
    for filename in PIP_FILES:
        ours = pins(filename)
        mismatched = {
            name: (v, kaggle[name])
            for name, v in ours.items()
            if name in kaggle and name not in LOCAL_ONLY and v != kaggle[name]
        }
        assert not mismatched, f"{filename} differs from kaggle-runtime.txt (ours, kaggle): {mismatched}"


def test_loose_requirements_list_the_agreed_packages():
    agreed = {
        "numpy",
        "pandas",
        "pyarrow",
        "pydicom",
        "opencv-python-headless",
        "scikit-learn",
        "scipy",
        "pyyaml",
        "pillow",
        "timm",
        "albumentations",
        "pytest",
        "polars",
        "nbclient",
        "ipykernel",
        "nbconvert",
    }
    assert agreed <= set(pins("requirements.txt"))


def test_image_exempts_only_torch_and_local_only_packages_from_kaggle_versions():
    exempt = re.search(r"grep -vE '\^\(([^)]+)\)==' > kaggle\.txt", dockerfile()).group(1).split("|")
    assert set(exempt) == {"torch", "torchvision", "torchaudio"} | LOCAL_ONLY


def test_dicom_decoders_are_pinned_in_the_container_definition():
    for filename in PIP_FILES:
        missing = [name for name in DICOM_DECODERS if name not in pins(filename)]
        assert not missing, f"{filename} lacks {missing}"


def test_dicom_decoders_have_the_prep_env_version():
    prep = parse_pins(PREP_ENV_LOCK.read_text(encoding="utf8"))
    prep_yml = parse_pins(PREP_ENV_YML.read_text(encoding="utf8").replace("- ", ""))
    assert {n: prep_yml.get(n) for n in DICOM_DECODERS} == {n: prep.get(n) for n in DICOM_DECODERS}, (
        "environment.yml pins differ from its lock; refreeze with create.ps1 -Lock"
    )
    for filename in PIP_FILES:
        ours = pins(filename)
        differ = {
            name: (ours.get(name), prep.get(name))
            for name in DICOM_DECODERS
            if ours.get(name) != prep.get(name)
        }
        assert not differ, f"{filename} and the Prep Env decode differently (ours, prep): {differ}"


def test_torch_is_absent_from_pip_files():
    for filename in PIP_FILES:
        names = set(pins(filename))
        assert not names & {"torch", "torchvision", "torchaudio"}, (
            f"{filename} would let pip replace the base image's torch"
        )


def base_image(text):
    return re.search(r"^FROM\s+(\S+)", text, re.MULTILINE).group(1)


def test_base_image_is_pinned_by_digest_within_the_cuda_ceiling():
    base = base_image(dockerfile())
    assert re.search(r"@sha256:[0-9a-f]{64}$", base), f"base image not pinned by digest: {base}"
    major, minor = re.search(r"cuda(\d+)\.(\d+)", base).groups()
    assert (int(major), int(minor)) <= CUDA_CEILING


def test_label_base_image_is_pinned_by_digest():
    base = base_image(label_dockerfile())
    assert re.search(r"@sha256:[0-9a-f]{64}$", base), f"base image not pinned by digest: {base}"


def test_label_build_fails_above_the_cuda_ceiling():
    # The vLLM image's tag names no CUDA version, so the build asserts torch's own.
    check = re.search(r"torch\.version\.cuda == '(\d+)\.(\d+)'", label_dockerfile())
    assert check, "label.Dockerfile must assert torch.version.cuda at build time"
    assert (int(check.group(1)), int(check.group(2))) <= CUDA_CEILING


def test_label_image_installs_the_nvml_hook():
    # vLLM's engine process initialises CUDA too; the WSL2 cuInit crash is per process.
    assert re.search(
        r"^COPY env/docker/wsl_nvml_first\.py env/docker/wsl_nvml_first\.pth ",
        label_dockerfile(),
        re.MULTILINE,
    )


def test_label_image_runs_as_ubuntu_with_no_entrypoint():
    text = label_dockerfile()
    assert re.findall(r"^USER (\S+)", text, re.MULTILINE)[-1] == "ubuntu"
    assert re.search(r"^ENTRYPOINT \[\]$", text, re.MULTILINE), "the vLLM image would start its API server"


def test_label_service_has_its_own_image_behind_a_profile():
    assert label_service()["image"] == "rsna-label:dev"
    assert label_service()["build"]["dockerfile"] == "env/docker/label.Dockerfile"
    assert label_service().get("profiles"), "a plain compose up would start the labeller"


def test_label_service_names_one_gpu():
    # CLAUDE.md hard rule 9: never empty. GPUs 0-2 stay free for training.
    assert label_service()["environment"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert label_service()["environment"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", (
        "3 must mean nvidia-smi's GPU 3"
    )


def test_repo_is_the_only_bind_mount():
    for name, service in services().items():
        binds = [v for v in service["volumes"] if v["type"] == "bind"]
        assert [(b["source"], b["target"]) for b in binds] == [("../..", "/workspace")], name


def test_ram_cache_is_a_capped_tmpfs_at_the_container_profile_path():
    ram_cache = load_paths("container").ram_cache.as_posix()
    for name, service in training_image_services().items():
        tmpfs = [v for v in service["volumes"] if v["type"] == "tmpfs"]
        assert [v["target"] for v in tmpfs] == [ram_cache], name
        assert parse_gb(tmpfs[0]["tmpfs"]["size"]) == RAM_CACHE_GB, name


def test_ram_cache_leaves_room_for_shared_memory_in_the_wsl_vm():
    assert RAM_CACHE_GB + parse_gb(train_service()["shm_size"]) <= WSL_VM_GB - 100


def test_docker_stop_leaves_time_to_save_a_checkpoint():
    grace = re.fullmatch(r"(\d+)([sm])", train_service()["stop_grace_period"])
    assert int(grace.group(1)) * {"s": 1, "m": 60}[grace.group(2)] >= 120


def parse_gb(size):
    return int(re.fullmatch(r"(\d+)gb?", str(size)).group(1))


def named_volumes():
    return [v for v in train_service()["volumes"] if v["type"] == "volume"]


def test_named_volumes_are_rsna_prefixed():
    sources = [v["source"] for v in named_volumes()]
    assert sources, "the Claude config and shell history volumes are missing"
    assert all(s.startswith("rsna-") for s in sources), f"named volume without the rsna- prefix: {sources}"


def test_named_volumes_keep_their_names():
    declared = {spec["name"] for spec in compose_file()["volumes"].values()}
    assert {v["source"] for v in named_volumes()} <= declared, "compose would prefix an undeclared name"


def test_named_volume_mount_points_belong_to_ubuntu():
    chown = re.search(r"chown ubuntu:ubuntu ([^\n\\]+)", dockerfile()).group(1).split()
    for v in named_volumes():
        assert v["target"] in chown, f"{v['target']} would mount root-owned"


def test_claude_config_dir_is_on_a_named_volume():
    config_dir = re.search(r"CLAUDE_CONFIG_DIR=(\S+)", dockerfile()).group(1)
    volumes = {v["target"]: v["type"] for v in train_service()["volumes"]}
    assert volumes.get(config_dir) == "volume", f"{config_dir} would be lost with the container"


def test_claude_code_is_pinned_without_auto_update():
    assert re.search(r"^ARG CLAUDE_CODE_VERSION=\d+\.\d+\.\d+$", dockerfile(), re.MULTILINE)
    assert re.search(r"DISABLE_AUTOUPDATER=1\b", dockerfile())


def test_image_has_a_cxx_compiler_for_torch_compile():
    # Inductor builds CPU-side C++ even for a GPU model; the base image has only gcc (ticket 10).
    apt = re.search(r"apt-get install[^\n]*", dockerfile()).group(0)
    assert "g++" in apt.split()


def test_ruff_matches_the_pre_commit_revision():
    pre_commit = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf8"))
    rev = next(r["rev"] for r in pre_commit["repos"] if r["repo"].endswith("/ruff-pre-commit"))
    image = re.search(r"ghcr\.io/astral-sh/ruff:([^@\s]+)", dockerfile()).group(1)
    assert image == rev.removeprefix("v")


def test_container_runs_its_own_lf_git_hook():
    hooks_path = re.search(r"core\.hooksPath (\S+)", dockerfile()).group(1)
    assert re.search(rf"^COPY .*env/docker/git-hooks/pre-commit {hooks_path}/?$", dockerfile(), re.MULTILINE)
    assert b"\r" not in (DOCKER_DIR / "git-hooks" / "pre-commit").read_bytes(), "sh cannot run a CRLF hook"


def test_no_share_path_anywhere():
    for filename in ("compose.yaml", "Dockerfile", "label.Dockerfile"):
        text = (DOCKER_DIR / filename).read_text(encoding="utf8")
        assert not re.search(r"\b[Zz]:", text), f"{filename} names Z: (hard rule 3)"


def test_services_run_as_non_root_user():
    for name, service in services().items():
        assert service.get("user") not in {None, "root", "0", "0:0"}, name


def test_services_but_label_share_the_training_image():
    others = {service["image"] for name, service in services().items() if name != "label"}
    assert others == {"rsna-train:dev"}


def devcontainer():
    return json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf8"))


def test_vscode_reopens_in_the_training_service():
    config = devcontainer()
    assert config["dockerComposeFile"] == "../env/docker/compose.yaml"
    assert (config["service"], config["runServices"]) == ("train", ["train"])
    assert (config["workspaceFolder"], config["remoteUser"]) == ("/workspace", "ubuntu")


def test_vscode_adds_no_mounts_ports_or_privileges():
    added = {"mounts", "workspaceMount", "runArgs", "appPort", "forwardPorts", "privileged", "capAdd"}
    assert not added & devcontainer().keys(), "the compose file is the only place mounts and ports are set"


def test_closing_vscode_leaves_the_container_running():
    assert devcontainer()["shutdownAction"] == "none"


def test_jupyter_starts_only_behind_a_profile():
    assert jupyter_service().get("profiles"), "a plain compose up would start JupyterLab"


def test_training_service_starts_without_a_profile():
    assert not train_service().get("profiles")


def test_jupyter_port_is_published_on_loopback_only():
    ports = jupyter_service()["ports"]
    assert ports == ["127.0.0.1:8888:8888"]


def test_jupyter_settings_leave_token_authentication_on():
    settings = " ".join(jupyter_service()["command"]) + str(jupyter_service().get("environment", ""))
    for knob in ("token", "password", "disable_check_xsrf"):
        assert knob not in settings.lower(), f"{knob}: the token is left to JupyterLab, printed to the log"


def test_no_service_shares_the_host_network():
    assert all("network_mode" not in service for service in services().values()), "bypasses 127.0.0.1"


def test_only_jupyter_publishes_ports():
    published = {name for name, service in services().items() if service.get("ports")}
    assert published <= {"jupyter"}


def test_lock_has_only_installable_pins():
    lines = (DOCKER_DIR / "requirements.lock.txt").read_text(encoding="utf8").splitlines()
    unpinned = [ln for ln in lines if ln and not ln.startswith("#") and "==" not in ln]
    assert not unpinned, f"Not installable outside this image: {unpinned}"
    assert len(lines) > 50, "lock is empty; refreeze it (env/docker/README.md)"


def test_ram_cache_is_writable_by_the_service_user():
    # Compose reads YAML 1.2 (0o1777 is 1023); PyYAML reads YAML 1.1 and keeps it a string.
    for name, service in training_image_services().items():
        tmpfs = [v for v in service["volumes"] if v["type"] == "tmpfs"]
        assert tmpfs[0]["tmpfs"]["mode"] in (0o1777, "0o1777"), name
