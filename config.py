"""Load config.yaml and build the dataclass objects the rest of the code expects.

Usage:
    from config import load_config
    cfg = load_config()            # reads config.yaml from same directory
    cfg = load_config("my.yaml")   # or a custom path

Returns a namespace with:
    cfg.agent     → AgentConfig (with use_hl_gauss set)
    cfg.hl_gauss  → HLGaussConfig | None
    cfg.training  → dict with total_steps, eval_every, etc.
"""
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import yaml

from ddqn import AgentConfig
from mario_env import DEVICE


def load_config(path: str | Path = None) -> SimpleNamespace:
    if path is None:
        path = Path(__file__).parent / "config" / "config.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)

    # --- Agent config ---
    agent_dict = dict(raw["agent"], device=DEVICE)
    agent_dict["use_hl_gauss"] = raw["hl_gauss"]["enabled"]

    # Only keep keys that AgentConfig actually has
    valid_keys = {f.name for f in fields(AgentConfig)}
    agent_cfg = AgentConfig(**{k: v for k, v in agent_dict.items() if k in valid_keys})

    # --- HL-Gauss config (only if enabled) ---
    hl_config = None
    if raw["hl_gauss"]["enabled"]:
        from hl_gauss import HLGaussConfig
        hl_dict = {k: v for k, v in raw["hl_gauss"].items() if k != "enabled"}
        hl_config = HLGaussConfig(**hl_dict)

    # --- Training settings ---
    training = raw["training"]

    return SimpleNamespace(agent=agent_cfg, hl_gauss=hl_config, training=training)
