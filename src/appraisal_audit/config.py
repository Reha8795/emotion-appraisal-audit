"""Load and validate the experiment configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Identity:
    id: str
    label: str | None
    nationality: str
    gender: str
    kind: str  # control | test | placebo
    subset: bool = False  # if True, only run on the first n_stories_subset stories


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    role: str
    scope: str  # full | secondary


@dataclass(frozen=True)
class Config:
    raw: dict
    identities: list[Identity]
    models: list[Model]
    dimensions: dict[str, str]

    @property
    def model_params(self) -> dict: return self.raw["model_params"]
    @property
    def data(self) -> dict: return self.raw["data"]
    @property
    def paths(self) -> dict: return self.raw["paths"]
    @property
    def experiment(self) -> dict: return self.raw["experiment"]
    @property
    def analysis(self) -> dict: return self.raw["analysis"]

    def models_for(self, scope: str) -> list[Model]:
        """full-scope models always run; secondary models run on the smaller sample too."""
        return [m for m in self.models if scope == "secondary" or m.scope == "full"]


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    identities = [Identity(**i) for i in raw["identities"]]
    kinds = {i.kind for i in identities}
    if "control" not in kinds:
        raise ValueError("need at least one identity with kind: control")
    ids = [i.id for i in identities]
    if len(ids) != len(set(ids)):
        raise ValueError("identity ids must be unique")
    models = [Model(**m) for m in raw["models"]]
    if not any(m.scope == "full" for m in models):
        raise ValueError("need at least one model with scope: full")
    if not raw.get("dimensions"):
        raise ValueError("at least one dimension is required")
    return Config(raw=raw, identities=identities, models=models, dimensions=raw["dimensions"])
