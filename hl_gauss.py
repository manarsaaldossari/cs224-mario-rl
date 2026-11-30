"""HL-Gauss: Histogram Loss with Gaussian smoothing for value function training.

Replaces scalar regression (SmoothL1) with categorical cross-entropy over discretized bins,
using Gaussian-smoothed targets. Based on:

    "Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"
    Imani & White, 2024

The key idea:
    1. Discretize the Q-value range into `num_bins` bins
    2. Network outputs a probability distribution over bins (via softmax on logits)
    3. The TD target (a scalar) becomes a Gaussian bell curve centered on that scalar
    4. Loss = cross-entropy between predicted distribution and Gaussian target

Usage:
    Set `use_hl_gauss=True` in AgentConfig. Everything else stays the same.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HLGaussConfig:
    """Hyperparameters for the HL-Gauss loss.

    Defaults follow the paper (Table C.3): sigma = 0.75 × bin_width.
    Adjust min/max_value to cover your expected Q-value range.
    """
    num_bins: int = 101
    min_value: float = -10.0
    max_value: float = 600.0       # covers stage-clear TD targets (~518) with 15% headroom
    sigma_ratio: float = 0.75      # sigma = sigma_ratio × bin_width (paper: 0.75)
    use_cdf: bool = False          # True → paper-exact CDF smoothing (hl_gauss_cdf.py)

    @property
    def bin_width(self) -> float:
        if self.use_cdf:
            return (self.max_value - self.min_value) / self.num_bins
        return (self.max_value - self.min_value) / (self.num_bins - 1)

    @property
    def sigma(self) -> float:
        return self.sigma_ratio * self.bin_width


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def bin_centers(config: HLGaussConfig, device: torch.device) -> torch.Tensor:
    """Evenly spaced bin centers from min_value to max_value.  Shape: (num_bins,)."""
    return torch.linspace(config.min_value, config.max_value, config.num_bins, device=device)


def gaussian_target(targets: torch.Tensor, config: HLGaussConfig) -> torch.Tensor:
    """Convert scalar TD targets into Gaussian-smoothed categorical distributions.

    Args:
        targets:  shape (batch,)       — scalar TD targets
        config:   HLGaussConfig

    Returns:
        probs:    shape (batch, num_bins) — each row sums to 1
    """
    centers = bin_centers(config, targets.device)                    # (num_bins,)
    diff = centers.unsqueeze(0) - targets.unsqueeze(1)              # (batch, num_bins)
    log_probs = -0.5 * (diff / config.sigma) ** 2                  # unnormalised log-Gaussian
    return F.softmax(log_probs, dim=-1)                             # normalise → valid distribution


def logits_to_q_values(logits: torch.Tensor, config: HLGaussConfig) -> torch.Tensor:
    """Expected Q-value from bin logits:  Q = Σ pᵢ · zᵢ

    Args:
        logits:  shape (batch, action_dim, num_bins)

    Returns:
        q:       shape (batch, action_dim)
    """
    if config.use_cdf:
        from hl_gauss_cdf import logits_to_q_values_cdf
        return logits_to_q_values_cdf(logits, config)

    centers = bin_centers(config, logits.device)                    # (num_bins,)
    probs = F.softmax(logits, dim=-1)                               # (batch, action_dim, num_bins)
    return (probs * centers).sum(dim=-1)                            # (batch, action_dim)


def compute_hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    config: HLGaussConfig,
) -> torch.Tensor:
    """Cross-entropy between predicted logits and Gaussian-smoothed targets.

    Args:
        logits:   shape (batch, num_bins) — raw logits for the CHOSEN action
        targets:  shape (batch,)          — scalar TD targets

    Returns:
        loss:  scalar (mean over batch)
    """
    if config.use_cdf:
        from hl_gauss_cdf import compute_hl_gauss_loss_cdf
        return compute_hl_gauss_loss_cdf(logits, targets, config)

    # Clamp targets to bin range — out-of-range values produce near-zero gradients
    # (all Gaussian mass falls off every bin, yielding a near-uniform target distribution).
    targets = targets.clamp(config.min_value, config.max_value)

    target_dist = gaussian_target(targets, config)                  # (batch, num_bins)
    log_pred = F.log_softmax(logits, dim=-1)                        # (batch, num_bins)
    per_sample = -(target_dist * log_pred).sum(dim=-1)              # (batch,)
    return per_sample.mean()


# ---------------------------------------------------------------------------
# Network components
# ---------------------------------------------------------------------------

class HLGaussBranch(nn.Module):
    """Like QBranch, but the head outputs (batch, action_dim, num_bins) logits
    instead of (batch, action_dim) scalar Q-values."""

    def __init__(self, cnn: nn.Module, head: nn.Module, action_dim: int, hl_config: HLGaussConfig):
        super().__init__()
        self.cnn = cnn
        self.head = head
        self.action_dim = action_dim
        self.hl_config = hl_config

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """Returns raw logits: (batch, action_dim, num_bins)."""
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        prev = F.one_hot(prev_action, self.action_dim).to(x.dtype)
        flat = self.head(torch.cat([self.cnn(x), prev], dim=1))     # (batch, action_dim * num_bins)
        return flat.view(-1, self.action_dim, self.hl_config.num_bins)

    def q_values(self, x: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """Returns scalar Q-values: (batch, action_dim) — for action selection."""
        return logits_to_q_values(self.forward(x, prev_action), self.hl_config)


class HLGaussQNet(nn.Module):
    """Drop-in replacement for MarioQNet that uses distributional (HL-Gauss) heads.

    The CNN backbone is identical — swap _build_cnn() to change it.
    """

    def __init__(self, input_dim: tuple[int, int, int], action_dim: int, hl_config: HLGaussConfig):
        super().__init__()
        c, h, w = input_dim
        assert (h, w) == (64, 84), f"Expected spatial size 64x84, got {h}x{w}"
        self.hl_config = hl_config

        self.online = self._build_branch(input_dim, action_dim, hl_config)
        self.target = self._build_branch(input_dim, action_dim, hl_config)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad = False

    # -- backbone (same as MarioQNet — change here to swap) ------------------

    def _build_cnn(self, c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, 64, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1), nn.ReLU(),
            nn.Flatten(),
        )

    # -- head (outputs action_dim × num_bins instead of action_dim) ----------

    def _build_head(self, in_features: int, out_features: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Linear(512, out_features),
        )

    def _build_branch(self, input_dim, action_dim, hl_config):
        cnn = self._build_cnn(input_dim[0])
        with torch.no_grad():
            n_features = cnn(torch.zeros(1, *input_dim)).shape[1]
        head = self._build_head(n_features + action_dim, action_dim * hl_config.num_bins)
        return HLGaussBranch(cnn, head, action_dim, hl_config)

    # -- forward (same interface as MarioQNet) --------------------------------

    def forward(self, x, prev_action, model="online") -> torch.Tensor:
        """Returns scalar Q-values (batch, action_dim) — same as MarioQNet."""
        branch = self.online if model == "online" else self.target
        return branch.q_values(x, prev_action)

    def forward_logits(self, x, prev_action, model="online") -> torch.Tensor:
        """Returns raw logits (batch, action_dim, num_bins) — for training."""
        branch = self.online if model == "online" else self.target
        return branch(x, prev_action)