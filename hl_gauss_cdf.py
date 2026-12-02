"""CDF-based HL-Gauss following Farebrother et al. (2024).

Uses paper-style bin edges and integrated Gaussian masses. Scalar TD targets
are clipped to the support for numerical stability (an intentional adaptation
of the paper's reference implementation). Enable via hl_gauss.use_cdf in YAML.
"""
import math

import torch
import torch.nn.functional as F
from torch.special import erf


def bin_edges_cdf(config, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    """N+1 evenly spaced bin edges."""
    return torch.linspace(config.min_value, config.max_value,
                          config.num_bins + 1, device=device, dtype=dtype)


def bin_centers_cdf(config, device: torch.device) -> torch.Tensor:
    """Midpoints of the N bins."""
    edges = bin_edges_cdf(config, device)
    return (edges[:-1] + edges[1:]) / 2


@torch.no_grad()
def gaussian_target_cdf(targets: torch.Tensor, config) -> torch.Tensor:
    """Convert scalar targets (B,) to normalized Gaussian bin masses (B,N)."""
    sigma = config.sigma  # use_cdf=True selects range / num_bins in config
    if (config.num_bins < 1 or not math.isfinite(config.min_value)
            or not math.isfinite(config.max_value)
            or config.min_value >= config.max_value
            or not math.isfinite(sigma) or sigma <= 0):
        raise ValueError("Invalid HL-Gauss support, bin count or sigma")

    # Construct edges directly in float64, not by casting float32 edges.
    # MPS does not support float64; use CPU for this small calculation there.
    device = targets.device
    work_device = torch.device('cpu') if device.type == 'mps' else device
    edges = bin_edges_cdf(config, work_device, dtype=torch.float64)
    targets = targets.to(device=work_device, dtype=torch.float64)

    # Clip scalar TD targets, not the probabilities or denominator.
    targets = targets.clamp(config.min_value, config.max_value)

    # erf is an affine transformation of the Gaussian CDF; its factor of 2
    # cancels when normalizing the bin masses.
    cdf = erf((edges - targets.unsqueeze(-1)) / (math.sqrt(2.0) * sigma))
    bin_probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    z = bin_probs.sum(dim=-1, keepdim=True)

    # For valid finite configurations and clipped finite targets, z is positive.
    # No epsilon floor: it could silently produce rows summing to less than 1.
    probs = bin_probs / z
    return probs.to(device=device, dtype=torch.float32)


def compute_hl_gauss_loss_cdf(logits: torch.Tensor, targets: torch.Tensor, config) -> torch.Tensor:
    """Mean cross-entropy between action logits and Gaussian targets."""
    target_dist = gaussian_target_cdf(targets, config)
    log_pred = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    return -(target_dist * log_pred).sum(dim=-1).mean()


def logits_to_q_values_cdf(logits: torch.Tensor, config) -> torch.Tensor:
    """Decode action logits into expected Q-values using CDF bin centers."""
    centers = bin_centers_cdf(config, logits.device)
    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    return (probs * centers).sum(dim=-1)
