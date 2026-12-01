"""Build model instructions exclusively from configs/prompts.json."""
from .config import load_control
from .schema import DOMAINS

_CONTROL = load_control("prompts")
_DOMAINS = "\n".join(f"{key}: {value}" for key, value in DOMAINS.items())
PROMPTS = {
    stage: _CONTROL["base"] + "\n" + text.replace("{{domains}}", _DOMAINS)
    for stage, text in _CONTROL["stages"].items()
}
ADVICE = _CONTROL["advice"]
LESSON_HEADER = _CONTROL["lesson_header"]
