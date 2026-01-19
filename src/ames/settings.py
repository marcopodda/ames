import os
from pathlib import Path


def set_env_path(key: str, default_path: Path) -> Path:
    if key not in os.environ:
        os.environ[key] = default_path.resolve().as_posix()
    return Path(os.environ[key]).resolve()


PROJECT_ROOT = set_env_path("PROJECT_ROOT", default_path=Path(__file__).parent.parent.parent)
DATA_DIR = set_env_path("DATA_DIR", default_path=PROJECT_ROOT / "data")
CONFIG_DIR = set_env_path("CONFIG_DIR", default_path=PROJECT_ROOT / "config")
LOG_DIR = set_env_path("LOG_DIR", default_path=PROJECT_ROOT / "logs")
