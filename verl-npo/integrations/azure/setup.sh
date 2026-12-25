#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
if [[ -n "${VERL_AZURE_ENV_FILE:-}" ]]; then
    set -a
    source "$VERL_AZURE_ENV_FILE"
    set +a
fi

if ! command -v addfblob >/dev/null 2>&1; then
    uv pip install --system addftool
fi
if ! command -v azcopy >/dev/null 2>&1; then
    addfblob install --packages azcopy
fi

python3 - "$@" <<'PY'
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from integrations.azure.settings import load_profile

parser = argparse.ArgumentParser()
parser.add_argument("--profile")
args = parser.parse_args()
profile = load_profile(args.profile)
missing = [mount for mount in profile.get("mounts", []) if subprocess.run(
    ["mountpoint", "-q", mount["path"]], check=False
).returncode]
if missing:
    key = os.environ.get("ADDFBLOB_API_KEY")
    if not key:
        raise SystemExit("Blob mounts are missing; set ADDFBLOB_API_KEY or configure AMLT storage mounts")
    if not shutil.which("blobfuse2"):
        release = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
        if release["ID"].strip('"') != "ubuntu":
            raise SystemExit("Install blobfuse2 for this OS before mounting Blob Storage")
        version = release["VERSION_ID"].strip('"')
        with tempfile.TemporaryDirectory() as temporary:
            package = str(Path(temporary) / "packages-microsoft-prod.deb")
            subprocess.run(["curl", "-fsSL", "--retry", "5", "--connect-timeout", "10",
                            f"https://packages.microsoft.com/config/ubuntu/{version}/packages-microsoft-prod.deb",
                            "-o", package], check=True)
            subprocess.run(["dpkg", "-i", package], check=True)
        subprocess.run(["apt-get", "update"], check=True)
        subprocess.run(["apt-get", "install", "-y", "blobfuse2"], check=True)
    for mount in missing:
        result = subprocess.run([
            "addfblob", "mount", "-a", profile["storage"]["token_service"], "-k", key,
            "-n", mount["account"], "-c", mount["container"],
            "--buffer", f"/tmp/blob_buffer/{mount['account']}_{mount['container']}", "-m", mount["path"],
        ], capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(f"Blob mount failed for {mount['path']} (exit {result.returncode})")
for mount in profile.get("mounts", []):
    subprocess.run(["mountpoint", "-q", mount["path"]], check=True)
print("Azure tools and Blob mounts are ready")
PY
