"""Load versioned control files; API secrets never belong in these files."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT / "configs"


def load_control(name):
    path = CONFIG_DIR / f"{name}.json"
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict) or type(value.get("version")) is not int:
        raise ValueError(f"invalid control file: {path.name}")
    return value


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
