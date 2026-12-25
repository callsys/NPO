#!/usr/bin/env python3
"""Build the job directory of one paper run.

    python3 tools/prepare_job.py experiments/<group>/<method> <output-dir>

Writes:

    job.yaml                 the job file of the run (hyperparameters are in its `environment.env` block);
                             values listed as `unified_env` in the run's run.json are added to that block
    code/verl-src.tar.gz     the library, verl-npo/
    code/batch-node.sh ...   the node entry files from verl-npo/launcher, and the storage profile
    code/data/, code/math_reward.py   packaged training data and scorer (AIME runs only)

Nothing is submitted and nothing in the repository is modified. The job file and `code/profile.yaml` contain
placeholders (YOUR_CLUSTER, yourstorageaccount, YOUR_REGISTRY, ...) for the compute target, storage and
container image; fill them in before submitting.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "verl-npo")
LAUNCHER_FILES = ("launcher/batch-node.sh", "launcher/cluster.py", "launcher/install.sh",
                  "integrations/azure/profile.yaml")
# Source files that must be executable inside the package.
EXECUTABLE = set(json.load(open(os.path.join(ROOT, "tools", "executable_files.json"))))


def read(path):
    with open(path, "rb") as handle:
        return handle.read()


# Never packaged, whatever the working directory contains: local environments, downloaded tools, credentials.
SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
SKIP_TOP = {"tools", "outputs", "wandb"}
SKIP_FILES = {"credentials.env", "dependency-overrides.txt"}


def tracked_files():
    """Paths of verl-npo/ that git tracks, or None when this is not a git checkout."""
    try:
        out = subprocess.run(["git", "-C", LIBRARY, "ls-files", "-z"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    paths = [p for p in out.decode("utf8", "surrogateescape").split("\0") if p]
    return paths or None


def walked_files():
    paths = []
    for base, dirs, names in os.walk(LIBRARY):
        top = os.path.relpath(base, LIBRARY) == "."
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")
                         and not (top and d in SKIP_TOP))
        for name in sorted(names):
            paths.append(os.path.relpath(os.path.join(base, name), LIBRARY).replace(os.sep, "/"))
    return paths


def library_files():
    """The library as {relative path: (bytes, mode)}, and its symlinks as {path: target}.

    Only files tracked by git are packaged; outside a git checkout the directory is walked and local
    environments, downloaded tools and credential files are skipped.
    """
    files, links = {}, {}
    for relative in tracked_files() or walked_files():
        name = os.path.basename(relative)
        path = os.path.join(LIBRARY, relative)
        if name in SKIP_FILES or name.endswith(".pyc"):
            continue
        if os.path.islink(path):
            links[relative] = os.readlink(path)
        elif os.path.isfile(path):
            files[relative] = (read(path), 0o755 if relative in EXECUTABLE else 0o644)
    return files, links


def write_tar(files, links, path):
    with tarfile.open(path, "w:gz") as archive:
        for name in sorted(files):
            data, mode = files[name]
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), mode
            archive.addfile(member, io.BytesIO(data))
        for name in sorted(links):
            member = tarfile.TarInfo(name)
            member.type, member.linkname, member.mode = tarfile.SYMTYPE, links[name], 0o777
            archive.addfile(member)


def job_yaml(run, extra):
    """The job file of the run, with `extra` appended to its environment block."""
    text = open(os.path.join(run, "job.yaml"), encoding="utf8").read().replace("\r\n", "\n")
    if not extra:
        return text
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.rstrip() == "  env:")
    for name in extra:
        if any(line.strip().startswith(name + ":") for line in lines):
            raise SystemExit(f"job.yaml already sets {name}")
    added = [f'    {name}: "{value}"  # see run.json unified_env' for name, value in extra.items()]
    return "\n".join(lines[:start + 1] + added + lines[start + 1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="experiment directory, e.g. experiments/countdown_35b/npo")
    parser.add_argument("output", help="directory to create")
    args = parser.parse_args()
    run = os.path.abspath(args.run)
    info = json.load(open(os.path.join(run, "run.json")))
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} already exists")
    files, links = library_files()
    code = os.path.join(args.output, "code")
    os.makedirs(code)
    with open(os.path.join(args.output, "job.yaml"), "w", encoding="utf8", newline="\n") as handle:
        handle.write(job_yaml(run, info.get("unified_env") or {}))
    for path in LAUNCHER_FILES:
        data, mode = files[path]
        with open(os.path.join(code, os.path.basename(path)), "wb") as handle:
            handle.write(data)
        os.chmod(os.path.join(code, os.path.basename(path)), mode)
    tree = hashlib.sha256(json.dumps([sorted((p, hashlib.sha256(d).hexdigest(), m) for p, (d, m) in files.items()),
                                      sorted(links.items())]).encode())
    with open(os.path.join(code, "SOURCE_REVISION"), "w") as handle:
        handle.write("verl-npo, tree sha256 " + tree.hexdigest() + "\n")
    if info["packaged_data"]:
        shutil.copytree(os.path.join(os.path.dirname(run), "data"), os.path.join(code, "data"))
        shutil.copy2(os.path.join(os.path.dirname(run), "math_reward.py"), os.path.join(code, "math_reward.py"))
    write_tar(files, links, os.path.join(code, "verl-src.tar.gz"))
    print(f"Prepared {args.output}: {info['method']} on {info['table']} ({len(files)} library files).")
    print("Fill in the placeholders in job.yaml and code/profile.yaml, then submit job.yaml to your cluster.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
