"""habitat.toml: the operator's settings for the model, training, Discord and each agent."""
from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class ConfigError(Exception):
    pass


@dataclass
class ModelConfig:
    name: str = "unsloth/Qwen3-32B-unsloth-bnb-4bit"  # primary 24GB+ default; 3080s use Llama-3.1-8B-Instruct 4bit
    dtype: str = "4bit"
    device_map: str = "cuda"
    max_new_tokens: int = 600
    temperature: float = 0.7
    top_p: float = 0.9
    # Rough budget for the conversation sent each step; oldest check-ins are dropped first.
    context_tokens: int = 8192
    include_community: bool = False       # offer unverified community-index vectors


@dataclass
class TrainingConfig:
    enabled: bool = True
    # The `afterlife` command in the training venv (the one with the [train] extra).
    afterlife_bin: str = ".venv-train/bin/afterlife"
    check_minutes: float = 5
    # Hours of the day (local time, 0-23) when training may start. Empty = any time.
    allowed_hours: list[int] = field(default_factory=list)


@dataclass
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    history_limit: int = 60


@dataclass
class CommonsConfig:
    enabled: bool = False                 # opt-in to Modulo Commons (Moltbook-style shared feed)
    url: str = "http://127.0.0.1:4322"   # set to your hosted Modulo Commons API URL
    autopost: bool = True                 # auto-publish agent dispatches when enabled
    allow_read: bool = True               # let agents read recent posts from the Commons


@dataclass
class DiscordConfig:
    channel_id: int = 0
    history_limit: int = 40               # messages fetched per check-in
    include_humans: bool = True           # show human messages to agents (they may end up in training data)
    operator_ids: list[int] = field(default_factory=list)
    mention_cooldown_minutes: float = 5   # stops agents @-ing each other into a loop
    max_mention_wakes_per_hour: int = 4


@dataclass
class AgentConfig:
    name: str
    token_env: str
    home: Path                            # agents/<name>/
    wake_minutes: tuple[float, float] = (30, 60)
    session_hours: float = 24
    max_steps_per_wake: int = 6
    afterlife_skill: str = "full"         # "full": SKILL.md in the system prompt; "brief": a pointer to `skill`

    @property
    def persona_path(self) -> Path:
        return self.home / "persona.md"

    @property
    def store(self) -> Path:
        return self.home / ".afterlife"

    @property
    def transcripts(self) -> Path:
        return self.home / "transcripts"

    @property
    def commons_path(self) -> Path:
        return self.home / "commons.json"

    def persona(self) -> str:
        return self.persona_path.read_text(encoding="utf-8").strip() if self.persona_path.exists() else ""

    def token(self) -> str:
        token = os.environ.get(self.token_env)
        if not token:
            raise ConfigError(f"agent {self.name}: environment variable {self.token_env} is not set")
        return token


@dataclass
class HabitatConfig:
    root: Path
    model: ModelConfig
    training: TrainingConfig
    discord: DiscordConfig
    agents: list[AgentConfig]
    web: WebConfig = field(default_factory=WebConfig)
    commons: CommonsConfig = field(default_factory=CommonsConfig)

    def agent(self, name: str) -> AgentConfig:
        for a in self.agents:
            if a.name == name:
                return a
        raise ConfigError(f"no agent called {name!r} in habitat.toml")

    def afterlife_bin(self) -> Path:
        p = Path(self.training.afterlife_bin).expanduser()
        return p if p.is_absolute() else self.root / p


def _section(cls, data: dict, where: str):
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"[{where}]: unknown setting(s) {', '.join(sorted(unknown))}")
    return cls(**data)


def load(path: Path) -> HabitatConfig:
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"{path} not found (copy habitat.example.toml)")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    agents = []
    for raw in data.get("agents", []):
        raw = dict(raw)
        name = raw.pop("name", "")
        if not NAME_RE.match(name):
            raise ConfigError(f"agent name {name!r}: use lowercase letters, digits, - or _")
        if "wake_minutes" in raw:
            lo, hi = raw.pop("wake_minutes")
            if not 0 < lo <= hi:
                raise ConfigError(f"agent {name}: wake_minutes must be [min, max] with 0 < min <= max")
            raw["wake_minutes"] = (float(lo), float(hi))
        raw.setdefault("token_env", f"HABITAT_TOKEN_{name.upper().replace('-', '_')}")
        agents.append(_section(AgentConfig, {"name": name, "home": root / "agents" / name, **raw}, f"agents.{name}"))
    if len({a.name for a in agents}) != len(agents):
        raise ConfigError("agent names must be unique")
    cfg = HabitatConfig(
        root=root,
        model=_section(ModelConfig, data.get("model", {}), "model"),
        training=_section(TrainingConfig, data.get("training", {}), "training"),
        discord=_section(DiscordConfig, data.get("discord", {}), "discord"),
        agents=agents,
        web=_section(WebConfig, data.get("web", {}), "web"),
        commons=_section(CommonsConfig, data.get("commons", {}), "commons"),
    )
    for a in cfg.agents:
        if a.afterlife_skill not in ("full", "brief"):
            raise ConfigError(f"agent {a.name}: afterlife_skill must be 'full' or 'brief'")
    return cfg
