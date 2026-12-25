"""AzCopy transport. Credentials stay out of configs, manifests, and exceptions."""

import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, quote, quote_plus

from .settings import Settings


class TransferError(RuntimeError):
    """An upload or download did not complete successfully."""


class BlobNotFound(TransferError):
    """Azure returned BlobNotFound for this exact object."""


def redact(value, secrets=()):
    """Retain diagnostic text while removing credentials and SAS signatures."""
    text = value.decode(errors="replace") if isinstance(value, bytes) else str(value or "")
    values = list(secrets) + [
        os.environ.get(name, "") for name in ("WANDB_API_KEY", "ADDFBLOB_API_KEY", "AZURE_STORAGE_SAS_TOKEN")
    ]
    for value in list(values):
        if value:
            values.extend(parse_qs(value.lstrip("?")).get("sig", []))
    encoded = {variant for value in values if value for variant in (value, quote(value, safe=""), quote_plus(value))}
    for value in sorted(encoded, key=len, reverse=True):
        text = text.replace(value, "<redacted>")
    text = re.sub(r"(?i)(\bsig=)[^&\s\"'<>\\]+", r"\1<redacted>", text)
    text = re.sub(r'(?i)("sig"\s*:\s*")[^"]*', r"\1<redacted>", text)
    return text


def diagnostic(settings, message, *, stdout="", stderr="", secrets=()):
    """Persist sanitized output and return a short, useful console message."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "message": redact(message, secrets),
        "stdout": redact(stdout, secrets),
        "stderr": redact(stderr, secrets),
    }
    path = Path(settings.run_dir) / "logs" / "azure-transfers.jsonl"
    summary = record["message"]
    for stream in ("stderr", "stdout"):
        if record[stream]:
            summary += f"; {stream}: {record[stream][-2000:]}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as log:
            log.write(json.dumps(record) + "\n")
        summary += f"; details: {path}"
    except OSError as exc:
        # A diagnostic write must never replace the original transfer failure.
        summary += f"; could not write diagnostics ({type(exc).__name__})"
    return summary


def warn_failure(settings, context, error):
    message = diagnostic(settings, context, stderr=f"{type(error).__name__}: {error}")
    print(f"[azure] WARNING: {message}", flush=True)


class BlobStore:
    def __init__(self, settings: Settings, token=None):
        self.settings = settings
        self.token = token

    def authorization(self):
        if self.token is not None:
            return self.token
        if self.settings.auth == "azcopy":
            return ""
        if self.settings.auth == "sas":
            token = os.environ.get("AZURE_STORAGE_SAS_TOKEN", "")
        else:
            key = os.environ.get("ADDFBLOB_API_KEY", "")
            if not key:
                raise TransferError("Set ADDFBLOB_API_KEY before starting the Azure launcher")
            try:
                result = subprocess.run(
                    [
                        "addfblob",
                        "token",
                        "-a",
                        self.settings.token_service,
                        "-k",
                        key,
                        "-n",
                        self.settings.account,
                        "-c",
                        self.settings.container,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise TransferError(
                    diagnostic(
                        self.settings,
                        f"Unable to invoke addfblob token ({type(exc).__name__})",
                        stdout=getattr(exc, "stdout", ""),
                        stderr=getattr(exc, "stderr", ""),
                        secrets=(key,),
                    )
                ) from None
            if result.returncode:
                raise TransferError(
                    diagnostic(
                        self.settings,
                        f"addfblob token failed (exit {result.returncode})",
                        stdout=result.stdout,
                        stderr=result.stderr,
                        secrets=(key,),
                    )
                )
            lines = result.stdout.strip().splitlines()
            token = lines[-1].strip() if lines else ""
        token = token.lstrip("?")
        if "sig" not in parse_qs(token):
            raise TransferError("The credential provider did not return a SAS query")
        return token

    def url(self, relative, token):
        if relative.startswith("/") or ".." in relative.split("/") or any(c in relative for c in "?#\\"):
            raise ValueError("Expected a relative Blob object path")
        base = f"https://{self.settings.account}.blob.core.windows.net/{self.settings.container}"
        path = quote(f"{self.settings.blob_path}/{relative}", safe="/")
        return f"{base}/{path}" + (f"?{token}" if token else "")

    def _transfer(self, action, local, relative, *, download=False, directory=False):
        private_dir = Path(self.settings.run_dir) / ".azure" / "azcopy"
        private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        env = os.environ.copy()
        env["AZCOPY_LOG_LOCATION"] = str(private_dir)
        env["AZCOPY_JOB_PLAN_LOCATION"] = str(private_dir)
        last_error = ""
        for attempt in range(self.settings.transfer_attempts):
            token = self.authorization()
            remote = self.url(relative, token)
            source, destination = (remote, str(local)) if download else (str(local), remote)
            command = ["azcopy", action, source, destination, "--output-type=json"]
            if action == "sync":
                command += ["--recursive=true", "--delete-destination=false", "--put-md5", "--compare-hash=MD5"]
            else:
                command += ["--overwrite=true", "--check-length=true"]
                # Restored directories are verified file-by-file against the committed SHA-256 inventory.
                if download:
                    command.append("--check-md5=LogOnly" if directory else "--check-md5=FailIfDifferentOrMissing")
                else:
                    command.append("--put-md5")
                if directory:
                    command += ["--recursive=true", "--as-subdir=false"]
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, env=env, timeout=self.settings.transfer_timeout
                )
                if result.returncode == 0:
                    return
                reason, stdout, stderr = f"exit {result.returncode}", result.stdout, result.stderr
            except subprocess.TimeoutExpired as exc:
                reason, stdout, stderr = "timeout", exc.stdout, exc.stderr
            except OSError as exc:
                raise TransferError(
                    diagnostic(
                        self.settings,
                        "azcopy is unavailable; launcher/install.sh installs it into tools/",
                        stderr=str(exc),
                    )
                ) from None
            if (download and reason.startswith("exit ") and (
                re.search(r"\bBlobNotFound\b", f"{stdout} {stderr}") or any(
                    line.startswith("{") and '"MessageType":"Error"' in line and
                    '"MessageContent":"Cannot perform copy due to error: The specified file was not found."' in line
                    for line in stdout.splitlines()
                )
            )):
                raise BlobNotFound(f"Missing blob: {relative}")
            last_error = diagnostic(
                self.settings,
                f"azcopy {action} failed for {relative}: {reason} "
                f"(attempt {attempt + 1}/{self.settings.transfer_attempts})",
                stdout=stdout,
                stderr=stderr,
                secrets=(token,),
            )
            print(f"[azure] WARNING: {last_error}", flush=True)
            if attempt + 1 < self.settings.transfer_attempts:
                time.sleep(min(2**attempt, 10))
        # CalledProcessError includes the command (and its SAS), so never propagate it.
        raise TransferError(last_error)

    def upload_directory(self, source, relative):
        self._transfer("copy", source, relative, directory=True)

    def sync_directory(self, source, relative):
        self._transfer("sync", source, relative, directory=True)

    def download_directory(self, relative, destination):
        self._transfer("copy", destination, relative, download=True, directory=True)

    def put_json(self, relative, value):
        parent = Path(self.settings.run_dir) / ".azure"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            source = Path(temporary) / "manifest.json"
            source.write_text(json.dumps(value, sort_keys=True) + "\n")
            self._transfer("copy", source, relative)

    def get_json(self, relative):
        parent = Path(self.settings.run_dir) / ".azure"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            destination = Path(temporary) / "manifest.json"
            self._transfer("copy", destination, relative, download=True)
            return json.loads(destination.read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    temporary.replace(path)


def safe_component(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid node or upload identifier")
    return value
