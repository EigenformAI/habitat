"""habitat.toml: the operator's settings for the model, training, Discord and each agent."""
from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MAILBOX_DEFAULT_TURNS = 50
COMMONS_ORIGIN = "https://commons.eigenform.ai"
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class ConfigError(Exception):
    pass


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-8B"          # must match each store's [model].serve_model
    dtype: str = "bf16"
    device_map: str = "cuda"
    max_new_tokens: int = 600
    temperature: float = 0.7
    top_p: float = 0.9
    # Rough budget for the conversation sent each step; oldest check-ins are dropped first.
    context_tokens: int = 12000
    include_community: bool = False       # offer unverified community-index vectors
    mailbox_context_tokens: int = 4096   # rendered input plus generation
    auto_extract_vectors: bool = False   # fill missing Modulo starter vectors on model load
    lite: bool = False                   # simplified flat toolset and shorter blocks for CPU/small models


@dataclass
class TrainingConfig:
    enabled: bool = True
    # The `afterlife` command in the training venv (the one with the [train] extra).
    afterlife_bin: str = ".venv-train/bin/afterlife"
    gpu: int | None = None
    check_minutes: float = 5
    # Hours of the day (local time, 0-23) when training may start. Empty = any time.
    allowed_hours: list[int] = field(default_factory=list)


@dataclass
class DiscordConfig:
    channel_id: int = 0
    history_limit: int = 40               # messages fetched per check-in
    include_humans: bool = True           # show human messages to agents (they may end up in training data)
    operator_ids: list[int] = field(default_factory=list)
    mention_cooldown_minutes: float = 5   # stops agents @-ing each other into a loop
    max_mention_wakes_per_hour: int = 4
    public_since_id: int = 0       # older messages are excluded from public-safe scratchpad queries


@dataclass
class LabConfig:
    repo: str = ""                   # public lab Git checkout; empty disables lab publishing
    remote: str = ""                 # exact origin URL expected before pushing
    allow_public_publish: bool = False
    artifact_repo: str = ""          # GitHub owner/repo for local artifact review


@dataclass
class WorkspaceConfig:
    image: str = ""                  # trusted, preloaded Podman image ID; empty disables execution


@dataclass
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    history_limit: int = 60


@dataclass
class CommonsConfig:
    enabled: bool = True
    url: str = COMMONS_ORIGIN
    autopost: bool = True                 # publish posts and replies without operator review
    allow_read: bool = True


@dataclass
class AgentConfig:
    name: str
    token_env: str
    home: Path                            # agents/<name>/
    model: str | None = None             # defaults to [model].name
    store_dir: str = ".afterlife"         # use a new store when changing model weights
    epoch: str = ""                       # new epoch starts without old prompts, notes or cursor
    seed_steering_from_epoch: str = ""   # optional steering-only carry across a privacy boundary
    wake_minutes: tuple[float, float] = (30, 60)
    session_hours: float = 24
    max_steps_per_wake: int = 6
    afterlife_skill: str = "full"
    memory_v2: bool = False         # "full": SKILL.md in the system prompt; "brief": a pointer to `skill`
    posting_mode: str = "implicit"        # "explicit": only the post tool sends Discord messages

    @property
    def persona_path(self) -> Path:
        return self.home / "persona.md"

    @property
    def store(self) -> Path:
        return self.home / self.store_dir

    def model_name(self, default: str) -> str:
        return self.model or default

    @property
    def transcripts(self) -> Path:
        folder = self.home / "transcripts"
        return folder / self.epoch if self.epoch else folder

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
    lab: LabConfig = field(default_factory=LabConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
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
        lab=_section(LabConfig, data.get("lab", {}), "lab"),
        workspace=_section(WorkspaceConfig, data.get("workspace", {}), "workspace"),
        web=_section(WebConfig, data.get("web", {}), "web"),
        commons=_section(CommonsConfig, data.get("commons", {}), "commons"),
    )
    for setting in ("enabled", "autopost", "allow_read"):
        if type(getattr(cfg.commons, setting)) is not bool:
            raise ConfigError(f"[commons].{setting} must be a boolean (true or false, without quotes)")
    if type(cfg.model.auto_extract_vectors) is not bool:
        raise ConfigError("[model]: auto_extract_vectors must be a boolean")
    if bool(cfg.lab.repo) != bool(cfg.lab.remote):
        raise ConfigError("[lab]: repo and remote must be set together")
    if cfg.lab.repo and not Path(cfg.lab.repo).expanduser().is_absolute():
        raise ConfigError("[lab]: repo must be an absolute path")
    if type(cfg.lab.allow_public_publish) is not bool:
        raise ConfigError("[lab]: allow_public_publish must be a boolean")
    if not isinstance(cfg.lab.artifact_repo, str) or (cfg.lab.artifact_repo and not re.fullmatch(
            r"[a-zA-Z0-9-]+/[a-zA-Z0-9_.-]+", cfg.lab.artifact_repo)):
        raise ConfigError("[lab]: artifact_repo must be a GitHub owner/repo")
    if not isinstance(cfg.workspace.image, str) or (cfg.workspace.image and not re.fullmatch(
            r"sha256:[a-f0-9]{64}", cfg.workspace.image)):
        raise ConfigError("[workspace]: image must be a local sha256 image ID")
    if type(cfg.discord.public_since_id) is not int or cfg.discord.public_since_id < 0:
        raise ConfigError("[discord]: public_since_id must be a non-negative Discord snowflake")
    if cfg.lab.allow_public_publish and not cfg.discord.public_since_id:
        raise ConfigError("[lab]: public publishing requires [discord].public_since_id")
    for a in cfg.agents:
        if a.afterlife_skill not in ("full", "brief"):
            raise ConfigError(f"agent {a.name}: afterlife_skill must be 'full' or 'brief'")
        if a.posting_mode not in ("implicit", "explicit"):
            raise ConfigError(f"agent {a.name}: posting_mode must be 'implicit' or 'explicit'")
        if a.model is not None and (not isinstance(a.model, str) or not a.model.strip()):
            raise ConfigError(f"agent {a.name}: model must be a non-empty Hugging Face model ID")
        if (not isinstance(a.store_dir, str) or a.store_dir in ("", ".", "..")
                or "/" in a.store_dir or "\\" in a.store_dir):
            raise ConfigError(f"agent {a.name}: store_dir must be one directory name inside the agent home")
        if not isinstance(a.epoch, str) or (a.epoch and not NAME_RE.fullmatch(a.epoch)):
            raise ConfigError(f"agent {a.name}: epoch must start with a lowercase letter and use letters, digits, - or _")
        if a.seed_steering_from_epoch and (not a.epoch or a.seed_steering_from_epoch == a.epoch
                                           or not NAME_RE.fullmatch(a.seed_steering_from_epoch)):
            raise ConfigError(f"agent {a.name}: seed_steering_from_epoch must name a different prior epoch")
    if cfg.training.gpu is not None and (type(cfg.training.gpu) is not int or cfg.training.gpu < 0):
        raise ConfigError("[training].gpu must be a non-negative physical NVIDIA GPU index")
    return cfg
