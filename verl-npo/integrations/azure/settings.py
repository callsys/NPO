"""Non-secret settings shared by the launcher and checkpoint callback."""

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    account: str
    container: str
    blob_path: str
    run_dir: str
    auth: str = "addfblob"
    token_service: str = "http://YOUR_TOKEN_SERVICE/api"
    transfer_timeout: int = 3600
    transfer_attempts: int = 3
    keep_local_checkpoints: int = 2

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9]{3,24}", self.account):
            raise ValueError("Invalid Azure storage account")
        for value in (self.container, self.blob_path):
            if not value or value.startswith("/") or ".." in value.split("/") or any(c in value for c in "?#\\"):
                raise ValueError("Blob paths must be relative paths without URL queries")
        if not Path(self.run_dir).is_absolute() or Path(self.run_dir).resolve() == Path("/"):
            raise ValueError("run_dir must be an absolute experiment directory")
        if self.auth not in ("addfblob", "sas", "azcopy"):
            raise ValueError("storage.auth must be addfblob, sas, or azcopy")
        if min(self.transfer_timeout, self.transfer_attempts, self.keep_local_checkpoints) < 1:
            raise ValueError("Transfer limits and retained checkpoint count must be positive")

    def as_dict(self):
        return asdict(self)


def load_profile(path=None):
    import yaml

    path = Path(path) if path else Path(__file__).with_name("profile.yaml")
    return yaml.safe_load(path.read_text())


def settings_for_run(profile, experiment):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", experiment) or experiment in (".", ".."):
        raise ValueError("Experiment names may contain letters, numbers, '.', '_', and '-'")
    storage = profile["storage"]
    return Settings(
        account=storage["account"],
        container=storage["container"],
        blob_path=os.environ.get("VERL_AZURE_BLOB_PATH", f"{storage['prefix'].rstrip('/')}/{experiment}"),
        run_dir=str(Path(os.environ.get("VERL_AZURE_LOCAL_ROOT", profile["local_root"])).expanduser() / experiment),
        auth=os.environ.get("VERL_AZURE_AUTH", storage.get("auth", "addfblob")),
        token_service=storage.get("token_service", Settings.token_service),
        transfer_timeout=int(profile.get("transfer_timeout", 3600)),
        transfer_attempts=int(profile.get("transfer_attempts", 3)),
        keep_local_checkpoints=int(profile.get("keep_local_checkpoints", 2)),
    )
