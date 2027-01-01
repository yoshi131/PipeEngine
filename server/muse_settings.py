"""MUSE generation settings. Never import executable paths or environment from JSON."""
from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
import re

MODEL = "muse-glimmer-1.5-pipe2"
OFF = {"none", "off", "minimal", "disabled", "false"}
LEVELS = {"low", "medium", "high", "xhigh"}


def effort(value):
    if value is False:
        return "low"
    if isinstance(value, str):
        name = value.strip().lower()
        if name in {"max", "maximum"}:
            return "xhigh"
        if name in OFF:
            return "low"
        if name in LEVELS:
            return name
    raise ValueError("Invalid reasoning_effort")


def limit(value):
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
        value = int(value)
    if type(value) is float and value.is_integer():
        value = int(value)
    if type(value) is not int or not -1 <= value < 65536:
        raise ValueError("Invalid max_tokens or max_completion_tokens")
    return value


@dataclass(frozen=True)
class Settings:
    reasoning_effort: str = "low"
    max_tokens: int = 1024
    reasoning_budget_tokens: int = 0
    context_length: int = 65536
    temperature: float = 0
    top_p: float = 1
    top_k: int = 0
    min_p: float = 0
    seed: int = -1
    repeat_penalty: float = 1
    frequency_penalty: float = 0
    presence_penalty: float = 0
    penalty_last_n: int = 64

    @property
    def sampling(self):
        return bool(self.temperature or (self.penalty_last_n and (
            self.repeat_penalty != 1 or self.frequency_penalty or self.presence_penalty)))

    def remaining(self, prompt):
        room = min(65520, self.context_length) - prompt
        if room < 1 or self.max_tokens > room:
            raise ValueError("context")
        return self.max_tokens if self.max_tokens > 0 else room

    def override(self, values):
        values = dict(values)
        if set(values) - NAMES:
            raise ValueError("Unknown generation setting")
        if "reasoning_effort" in values:
            values["reasoning_effort"] = effort(values["reasoning_effort"])
        if "max_tokens" in values:
            values["max_tokens"] = limit(values["max_tokens"])
        obj = replace(self, **values)
        for key, lo, hi in (("reasoning_budget_tokens", 0, 65536),
                            ("context_length", 2, 65536), ("top_k", 0, 2**31-1),
                            ("seed", -1, 2**63-1), ("penalty_last_n", -1, 65536)):
            v = getattr(obj, key)
            if type(v) is not int or not lo <= v <= hi:
                raise ValueError("Invalid " + key)
        for key, lo, hi in (("temperature", 0, 100), ("top_p", 0, 1), ("min_p", 0, 1),
                            ("repeat_penalty", 0, 100), ("frequency_penalty", -2, 2),
                            ("presence_penalty", -2, 2)):
            v = getattr(obj, key)
            if type(v) not in (int, float) or not lo <= v <= hi or not math.isfinite(v):
                raise ValueError("Invalid " + key)
        if obj.repeat_penalty < 1e-12:
            raise ValueError("repeat_penalty must be at least 1e-12")
        return obj

    def request(self, body):
        opts = body.get("chat_template_kwargs", {})
        if not isinstance(opts, dict) or set(opts) - {"enable_thinking", "reasoning_effort"}:
            raise ValueError("Unsupported chat_template_kwargs")
        values = {k: body[k] for k in API_NAMES if k in body}
        values.pop("max_tokens", None)
        caps = [limit(body[k]) for k in ("max_completion_tokens", "max_tokens")
                if body.get(k) is not None]
        if caps:
            values["max_tokens"] = next((v for v in caps if v != 0), 0)
        levels = [effort(d["reasoning_effort"]) for d in (body, opts)
                  if d.get("reasoning_effort") is not None]
        values.pop("reasoning_effort", None)
        if "enable_thinking" in opts:
            if type(opts["enable_thinking"]) is not bool:
                raise ValueError("Invalid enable_thinking")
            if not opts["enable_thinking"]:
                levels.append("low")
        if len(set(levels)) > 1:
            raise ValueError("Conflicting reasoning_effort and chat_template_kwargs")
        if levels:
            values["reasoning_effort"] = levels[0]
        return self.override(values)


NAMES = {f.name for f in fields(Settings)}
API_NAMES = NAMES - {"context_length"}


def add_arguments(parser):
    parser.add_argument("--config", type=Path, help="MUSE generation JSON")
    parser.add_argument("--mmproj", "--projector", type=Path, help="MUSE Q8_0 vision projector GGUF")
    parser.add_argument("--vision-mode", choices=["cpu"], help="Image processing device")
    for f in fields(Settings):
        flags = ["--" + f.name.replace("_", "-")]
        if f.name == "context_length":
            flags.extend(["--ctx", "--ctx-size"])
        parser.add_argument(*flags, dest=f.name, type=f.type)


def startup(args):
    settings = Settings()
    if args.config:
        data = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.pop("model_name", MODEL) not in (
            MODEL, "muse-glimmer-1.5-strata"
        ):
            raise ValueError("Expected a MUSE generation config")
        path = data.pop("mmproj", None)
        mode = data.pop("vision_mode", None)
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError("Invalid mmproj path")
        if mode not in (None, "cpu"):
            raise ValueError("Only vision_mode=cpu is supported")
        if path and args.mmproj is None:
            args.mmproj = args.config.parent / path
        if args.vision_mode is None:
            args.vision_mode = mode
        settings = settings.override(data)
    if args.vision_mode and not args.mmproj:
        raise ValueError("--vision-mode requires --mmproj")
    return settings.override({k: getattr(args, k) for k in NAMES if getattr(args, k) is not None})
