"""Submission interface used by verify.py: load_policy(path) returns an object with .actions, .reset() and .act(obs).

If you replace the algorithm, keep this interface.
"""
from pathlib import Path

import torch

from ddqn import AgentConfig, DDQNAgent
from mario_env import COURSE_MOVEMENT, validate_actions

ACTIONS = [list(a) for a in COURSE_MOVEMENT]


class GreedyPolicy:
    def __init__(self, agent: DDQNAgent, actions=None):
        self.agent = agent
        self.actions = validate_actions(ACTIONS if actions is None else actions)
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    def act(self, obs):
        self.prev_action = self.agent.select_action(obs, self.prev_action, step=0, exploit_only=True)
        return self.prev_action


def save_policy(agent: DDQNAgent, path, actions=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'state_dim': tuple(agent.state_dim),
        'action_dim': int(agent.action_dim),
        'actions': validate_actions(ACTIONS if actions is None else actions),
        'agent_cfg': vars(agent.cfg),
        'online_state_dict': agent.net.online.state_dict(),
    }
    # Save HL-Gauss config so we can reload correctly
    if agent.hl_config is not None:
        from dataclasses import asdict
        checkpoint['hl_config'] = asdict(agent.hl_config)
    torch.save(checkpoint, path)


def load_agent(path, cfg: AgentConfig | None = None, device: str = 'cpu',
               hl_config=None) -> tuple[DDQNAgent, list]:
    """Rebuild the agent from a checkpoint (for example pretrained.pt); cfg replaces the saved training settings.

    Handles weight mismatch: if loading a regression checkpoint into an HL-Gauss agent,
    matching layers (CNN + first linear) are loaded and the rest is randomly initialized.
    """
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = cfg or AgentConfig(**dict(loaded['agent_cfg'], device=device))

    # If checkpoint saved an HL-Gauss config and none was passed, rebuild it
    if hl_config is None and 'hl_config' in loaded and cfg.use_hl_gauss:
        from hl_gauss import HLGaussConfig
        hl_config = HLGaussConfig(**loaded['hl_config'])

    agent = DDQNAgent(tuple(loaded['state_dim']), int(loaded['action_dim']), cfg, hl_config=hl_config)

    saved_state = loaded['online_state_dict']
    current_state = agent.net.online.state_dict()

    # Check if shapes match — if not, load only matching weights (partial load)
    mismatched = [k for k in saved_state if k in current_state and saved_state[k].shape != current_state[k].shape]
    if mismatched:
        print(f"[load_agent] Shape mismatch in {mismatched} — loading matching weights only (CNN warm-start)")
        compatible = {k: v for k, v in saved_state.items() if k in current_state and v.shape == current_state[k].shape}
        current_state.update(compatible)
        agent.net.online.load_state_dict(current_state)
    else:
        agent.net.online.load_state_dict(saved_state)

    agent.sync_target()
    return agent, validate_actions(loaded['actions'])


def load_policy(path, device: str = 'cpu') -> GreedyPolicy:
    agent, actions = load_agent(path, device=device)
    agent.net.eval()
    return GreedyPolicy(agent, actions)
