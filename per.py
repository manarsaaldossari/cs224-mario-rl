"""Prioritized Experience Replay (PER), proportional variant, for the multi-level study.

Schaul, Quan, Antonoglou & Silver, "Prioritized Experience Replay", ICLR 2016: Algorithm 1 (Double DQN with
proportional prioritization), stratified minibatch sampling (App. B.2.1) and importance-sampling (IS) weights
normalized by their maximum (Sec. 3.4). Every choice is recorded in the PER implementation plan.

  * PrioritizedReplayBuffer  Member 1's ReplayBuffer plus one priority per slot. A new transition gets the running
                             maximum priority (Algorithm 1, line 6); minibatches are drawn with P(i) = p_i^alpha /
                             sum_k p_k^alpha, one draw from each of k equal ranges of the cumulative priority mass.
  * PERAgent                 Member 1's DDQNAgent whose learn() draws prioritized minibatches, weights the per-sample
                             losses with w_j = (N P(j))^-beta / max_i w_i (max over the minibatch, beta annealed
                             linearly over the environment steps) and sets the sampled slots' priorities to
                             p_j = |delta_j| + epsilon (Algorithm 1, line 12).
  * per_stats.csv            one row per evaluation step (0, every eval_every, the last step).

delta is PLR's delta (plr.py): clip(Double DQN target, v_min, v_max) - Q_online(s, a | a_prev), with Q the expectation
over the CDF bin centers for HL-Gauss, computed with the networks before the weight update.
Self-tests (P1-P8 of the plan):  python per.py
"""
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ddqn import DDQNAgent, ReplayBuffer
from mario_env import DEVICE

PER_KEYS = ("alpha", "beta0", "beta_end", "epsilon")
PER_STATS_COLUMNS = ["step", "beta", "running_max_priority", "priority_min", "priority_q50", "priority_q90",
                     "priority_q99", "priority_max", "ess_frac", "is_weight_mean", "is_weight_min"]


def validate_per_config(cfg: dict) -> dict:
    """Check the `per` section of the hyperparameter file and return it with numeric values as floats."""
    if not isinstance(cfg, dict):
        raise ValueError("the per section must be a mapping")
    missing, unknown = set(PER_KEYS) - set(cfg), set(cfg) - set(PER_KEYS)
    if missing or unknown:
        raise ValueError(f"per section: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    out = {key: float(cfg[key]) for key in PER_KEYS}
    if not 0.0 <= out["alpha"] <= 1.0:
        raise ValueError("per.alpha must be in [0, 1]")
    if not (0.0 <= out["beta0"] <= 1.0 and 0.0 <= out["beta_end"] <= 1.0):
        raise ValueError("per.beta0 and per.beta_end must be in [0, 1]")
    if not out["epsilon"] > 0.0:
        raise ValueError("per.epsilon must be > 0")
    return out


# ---------------------------------------------------------------------------
# Replay buffer with priorities (plan, step 1)
# ---------------------------------------------------------------------------

class PrioritizedReplayBuffer(ReplayBuffer):
    """Member 1's ReplayBuffer, unchanged, plus one priority per slot.

    Stored transitions occupy slots 0 .. len(self) - 1 (the parent fills slots in order and overwrites the oldest
    once full), so priorities are kept per slot. `priorities` holds p = |delta| + epsilon, `scaled` holds p^alpha.
    `max_priority` is the running maximum of every priority ever set; it never decreases and starts at 1
    (Algorithm 1, line 2). sample(), observe(), action_inputs() and get_slots() are inherited unchanged."""

    def __init__(self, capacity: int, device: str, alpha: float, epsilon: float):
        super().__init__(capacity, device)
        self.alpha, self.epsilon = float(alpha), float(epsilon)
        self.priorities = np.zeros(capacity)
        self.scaled = np.zeros(capacity)
        self.max_priority = 1.0

    def _set(self, slots, p) -> None:
        self.priorities[slots] = p
        self.scaled[slots] = np.power(p, self.alpha)

    def add(self, state, prev_action, action, reward, next_state, done) -> None:
        slot = self.cursor
        super().add(state, prev_action, action, reward, next_state, done)
        self._set(np.array([slot]), np.array([self.max_priority]))            # Algorithm 1, line 6

    def sample_prioritized(self, batch_size: int, beta: float, device: str = DEVICE):
        """((state, prev_action, action, reward, next_state, done), slots, weights).

        Stratified: [0, sum p^alpha) is split into batch_size equal ranges and one value is drawn uniformly in each;
        its slot is found on the cumulative sum. Weights: w_j = (N P(j))^-beta / max_i w_i with the max over the
        batch_size sampled transitions (plan, O1), so the largest weight in every minibatch is 1."""
        n = len(self)
        if n == 0:
            raise ValueError("cannot sample from an empty buffer")
        scaled = self.scaled[:n]
        cumulative = np.cumsum(scaled)
        total = cumulative[-1]
        width = total / batch_size
        values = (np.arange(batch_size) + np.random.rand(batch_size)) * width
        slots = np.minimum(np.searchsorted(cumulative, values, side="right"), n - 1)
        probs = scaled[slots] / total
        weights = np.power(n * probs, -beta)
        weights /= weights.max()
        batch = self.get_slots(slots, device=device)
        return batch, slots, torch.as_tensor(weights, dtype=torch.float32, device=device)

    def update_priorities(self, slots, abs_delta) -> None:
        """p_j = |delta_j| + epsilon for the sampled slots (Algorithm 1, line 12)."""
        p = np.abs(np.asarray(abs_delta, dtype=np.float64)) + self.epsilon
        self._set(np.asarray(slots), p)
        self.max_priority = max(self.max_priority, float(p.max()))

    def stats(self) -> dict:
        """Priorities of the stored transitions (in units of |delta|) and the effective sample size / N."""
        n = len(self)
        if n == 0:
            nan = float("nan")
            return dict(priority_min=nan, priority_q50=nan, priority_q90=nan, priority_q99=nan, priority_max=nan,
                        ess_frac=nan)
        p = self.priorities[:n]
        probs = self.scaled[:n] / self.scaled[:n].sum()
        q50, q90, q99 = np.quantile(p, [0.5, 0.9, 0.99])
        return dict(priority_min=float(p.min()), priority_q50=float(q50), priority_q90=float(q90),
                    priority_q99=float(q99), priority_max=float(p.max()),
                    ess_frac=float(1.0 / (n * np.square(probs).sum())))


# ---------------------------------------------------------------------------
# Agent (plan, steps 2-3)
# ---------------------------------------------------------------------------

def hl_gauss_per_sample_loss(logits: torch.Tensor, targets: torch.Tensor, config) -> torch.Tensor:
    """compute_hl_gauss_loss before its .mean(): one cross-entropy per sample, built from Member 1's own target
    functions, so that mean(1 * loss_j) is exactly the loss learn() uses."""
    if config.use_cdf:
        from hl_gauss_cdf import gaussian_target_cdf
        target_dist = gaussian_target_cdf(targets, config)
        log_pred = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    else:
        from hl_gauss import gaussian_target
        target_dist = gaussian_target(targets.clamp(config.min_value, config.max_value), config)
        log_pred = F.log_softmax(logits, dim=-1)
    return -(target_dist * log_pred).sum(dim=-1)


class PERAgent(DDQNAgent):
    """DDQNAgent with prioritized experience replay. Only learn() differs from the parent; its steps follow
    DDQNAgent.learn() in the same order (self-test P4 checks they give the same update when all weights are 1)."""

    def __init__(self, state_dim, action_dim, cfg, hl_config=None, *, per_cfg: dict, total_steps: int,
                 eval_every: int, out_dir=None):
        super().__init__(state_dim, action_dim, cfg, hl_config=hl_config)
        self.per_cfg = validate_per_config(per_cfg)
        # Replaces the parent's uniform buffer (freed here) with a prioritized one of the same capacity and device
        self.buffer = PrioritizedReplayBuffer(cfg.buffer_capacity, cfg.device, self.per_cfg["alpha"],
                                              self.per_cfg["epsilon"])
        self.total_steps, self.eval_every = int(total_steps), int(eval_every)
        if self.eval_every % cfg.learn_every or self.total_steps % cfg.learn_every:
            raise ValueError("eval_every and total_steps must be multiples of learn_every (per_stats.csv rows)")
        self.learn_calls = 0                    # learn() calls so far; environment step = learn_calls * learn_every
        self._window = dict(weight_sum=0.0, weight_count=0, weight_min=float("inf"))
        self._stats_file = self._stats_writer = None
        if out_dir is not None:
            self._stats_file = open(Path(out_dir) / "per_stats.csv", "w", newline="")
            self._stats_writer = csv.DictWriter(self._stats_file, fieldnames=PER_STATS_COLUMNS)
            self._stats_writer.writeheader()
            self._write_stats(0)

    def beta(self, env_step: int) -> float:
        """Linear from beta0 at step 0 to beta_end at the last training step (plan, O3)."""
        frac = min(1.0, max(0, env_step) / self.total_steps)
        return self.per_cfg["beta0"] + (self.per_cfg["beta_end"] - self.per_cfg["beta0"]) * frac

    def _write_stats(self, env_step: int) -> None:
        w = self._window
        row = dict(step=env_step, beta=self.beta(env_step), running_max_priority=self.buffer.max_priority,
                   **self.buffer.stats(),
                   is_weight_mean=w["weight_sum"] / w["weight_count"] if w["weight_count"] else float("nan"),
                   is_weight_min=w["weight_min"] if w["weight_count"] else float("nan"))
        self._stats_writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        self._stats_file.flush()
        self._window = dict(weight_sum=0.0, weight_count=0, weight_min=float("inf"))

    def learn(self) -> dict[str, float] | None:
        self.learn_calls += 1
        env_step = self.learn_calls * self.cfg.learn_every
        metrics = self._learn_prioritized(env_step)
        if self._stats_writer is not None and (env_step % self.eval_every == 0 or env_step == self.total_steps):
            self._write_stats(env_step)
        return metrics

    def _learn_prioritized(self, env_step: int) -> dict[str, float] | None:
        if len(self.buffer) < max(self.cfg.min_buffer_size, self.cfg.batch_size):
            return None

        (state, prev_action, action, reward, next_state, done), slots, weights = self.buffer.sample_prioritized(
            self.cfg.batch_size, self.beta(env_step), device=self.cfg.device)

        if self.cfg.use_hl_gauss:
            from hl_gauss import logits_to_q_values

            logits_all = self.net.forward_logits(state, prev_action, model="online")
            logits_chosen = logits_all[torch.arange(len(action)), action]
            td_tgt = self.td_target(reward, next_state, action, done)
            loss = (weights * hl_gauss_per_sample_loss(logits_chosen, td_tgt, self.hl_config)).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            with torch.no_grad():
                q_values = logits_to_q_values(logits_all, self.hl_config)
                q_chosen = q_values[torch.arange(len(action)), action]
            metrics = {
                "loss": loss.item(),
                "q_mean": q_chosen.mean().item(),
                "target_mean": td_tgt.mean().item(),
                "clip_low_frac": (td_tgt < self.hl_config.min_value).float().mean().item(),
                "clip_high_frac": (td_tgt > self.hl_config.max_value).float().mean().item(),
                "target_min": td_tgt.min().item(),
                "target_max": td_tgt.max().item(),
            }
            # delta with the networks before the update: the clipped target the loss used, minus the estimate
            delta = td_tgt.clamp(self.hl_config.min_value, self.hl_config.max_value) - q_chosen
        else:
            td_est = self.td_estimate(state, prev_action, action)
            td_tgt = self.td_target(reward, next_state, action, done)
            loss = (weights * F.smooth_l1_loss(td_est, td_tgt, reduction="none")).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            loss = loss.detach()
            metrics = dict(zip(("loss", "q_mean", "target_mean", "target_min", "target_max"),
                               torch.stack((loss, td_est.mean().detach(), td_tgt.mean(),
                                            td_tgt.min(), td_tgt.max())).cpu().tolist()))
            metrics["clip_low_frac"] = metrics["clip_high_frac"] = float("nan")
            delta = td_tgt - td_est.detach()

        self.buffer.update_priorities(slots, delta.abs().double().cpu().numpy())
        w = weights.double().cpu().numpy()
        self._window["weight_sum"] += float(w.sum())
        self._window["weight_count"] += len(w)
        self._window["weight_min"] = min(self._window["weight_min"], float(w.min()))

        self.num_updates += 1
        if self.num_updates % self.cfg.sync_every == 0:
            self.sync_target()

        return metrics


# ---------------------------------------------------------------------------
# Self-tests:  python per.py   (one "passed" line per test, P1-P8 of the plan)
# ---------------------------------------------------------------------------

PER_TEST_CFG = {"alpha": 0.6, "beta0": 0.4, "beta_end": 1.0, "epsilon": 1e-6}


def _transition(i: int, n_actions: int = 8):
    """Transition i, frame-stacked, with known contents: its frame k holds the value (i + k) % 256."""
    frames = [np.full((64, 84), (i + k) % 256, dtype=np.uint8) for k in range(5)]
    return (np.stack(frames[:4]), (i + 1) % n_actions, (3 * i + 2) % n_actions, float(i) + 0.5,
            np.stack(frames[1:]), i % 7 == 6)


def _test_priorities():
    buf = PrioritizedReplayBuffer(8, "cpu", alpha=0.6, epsilon=1e-6)
    for i in range(5):
        buf.add(*_transition(i))
    assert np.allclose(buf.priorities[:5], 1.0) and buf.max_priority == 1.0          # p_1 = 1
    buf.update_priorities([2], [5.0])
    assert math.isclose(buf.max_priority, 5.0 + 1e-6)
    buf.add(*_transition(5))                                                       # slot 5
    assert math.isclose(buf.priorities[5], 5.0 + 1e-6)                             # new = running max
    buf.update_priorities([2, 5], [0.1, 0.2])                                      # max drops in the buffer ...
    assert math.isclose(buf.max_priority, 5.0 + 1e-6)                              # ... but the running max does not
    assert math.isclose(buf.scaled[2], (0.1 + 1e-6) ** 0.6)
    for i in range(6, 10):                                                         # wraps: slots 6, 7, 0, 1
        buf.add(*_transition(i))
    assert buf.cursor == 2 and len(buf) == 8
    assert np.allclose(buf.priorities[[6, 7, 0, 1]], 5.0 + 1e-6)                   # overwritten slots: fresh max
    s = PrioritizedReplayBuffer(4, "cpu", 0.6, 1e-6)
    for i in range(4):
        s.add(*_transition(i))
    assert math.isclose(s.stats()["ess_frac"], 1.0) and s.stats()["priority_min"] == 1.0   # equal priorities
    print("P1 new transitions get the running max priority; it never decreases; overwritten slots reset: passed")


def _test_sampling():
    np.random.seed(0)
    capacity, n = 64, 40                                                           # buffer still filling
    buf = PrioritizedReplayBuffer(capacity, "cpu", alpha=0.6, epsilon=1e-6)
    for i in range(n):
        buf.add(*_transition(i))
    rng = np.random.default_rng(1)
    buf.update_priorities(np.arange(n), rng.exponential(3.0, n))
    probs = buf.scaled[:n] / buf.scaled[:n].sum()
    counts, batches = np.zeros(capacity), 4000
    cumulative = np.cumsum(buf.scaled[:n])
    for _ in range(batches):
        _, slots, _ = buf.sample_prioritized(32, beta=0.4, device="cpu")
        assert slots.max() < n                                                     # never an empty slot
        assert np.all(np.diff(slots) >= 0)                                         # one draw per ascending range
        lower = np.concatenate(([0.0], cumulative))[slots]
        width = cumulative[-1] / 32
        assert np.all(lower <= (np.arange(32) + 1) * width + 1e-9)                 # slot j overlaps range j
        assert np.all(cumulative[slots] >= np.arange(32) * width - 1e-9)
        np.add.at(counts, slots, 1)
    freq = counts[:n] / counts.sum()
    tol = 5 * np.sqrt(probs * (1 - probs) / counts.sum()) + 1e-4
    assert np.all(np.abs(freq - probs) <= tol), np.abs(freq - probs).max()
    print("P2 sampling frequencies match p^alpha / sum p^alpha; stratified; no empty slots: passed")


def _test_weights():
    buf = PrioritizedReplayBuffer(16, "cpu", alpha=0.6, epsilon=1e-6)
    for i in range(10):
        buf.add(*_transition(i))
    buf.update_priorities(np.arange(10), np.linspace(0.5, 20.0, 10))
    np.random.seed(3)
    _, slots, weights = buf.sample_prioritized(32, beta=0.7, device="cpu")
    probs = buf.scaled[:10] / buf.scaled[:10].sum()
    expected = (10 * probs[slots]) ** -0.7
    expected /= expected.max()                                                     # max over the minibatch
    assert np.allclose(weights.numpy(), expected, rtol=1e-6) and float(weights.max()) == 1.0
    assert float(weights[int(np.argmin(probs[slots]))]) == 1.0                    # least likely sampled one weighs 1
    # The normalizer is the minibatch's max, not the buffer's: with one near-zero priority that is (essentially)
    # never drawn, buffer-wide normalization would push every weight far below 1
    big = PrioritizedReplayBuffer(256, "cpu", alpha=0.6, epsilon=1e-6)
    for i in range(200):
        big.add(*_transition(i))
    big.update_priorities(np.arange(200), np.r_[1e-9, np.linspace(1.0, 5.0, 199)])
    np.random.seed(4)
    _, slots, weights = big.sample_prioritized(32, beta=1.0, device="cpu")
    assert 0 not in slots and float(weights.max()) == 1.0
    _, _, w0 = buf.sample_prioritized(32, beta=0.0, device="cpu")
    assert torch.equal(w0, torch.ones(32))                                         # beta = 0: no correction
    agent = _agent(True, total_steps=1000, eval_every=500)
    assert agent.beta(0) == 0.4 and agent.beta(1000) == 1.0 and math.isclose(agent.beta(500), 0.7)
    print("P3 IS weights match (N P)^-beta / its max over the minibatch; beta 0.4 -> 1.0 over the steps: passed")


def _agent(hl_gauss: bool, per_cfg=None, total_steps=1000, eval_every=500, use_cdf=True, cls=None, grad_clip=10.0):
    from ddqn import AgentConfig
    from hl_gauss import HLGaussConfig
    torch.manual_seed(0)
    cfg = AgentConfig(gamma=0.9, buffer_capacity=64, batch_size=32, min_buffer_size=32, sync_every=3,
                      device="cpu", use_hl_gauss=hl_gauss, grad_clip=grad_clip)
    hl = HLGaussConfig(num_bins=51, min_value=-70.0, max_value=620.0, sigma_ratio=1.0, use_cdf=use_cdf)
    if cls is DDQNAgent:
        return DDQNAgent((4, 64, 84), 8, cfg, hl_config=hl if hl_gauss else None)
    return PERAgent((4, 64, 84), 8, cfg, hl_config=hl if hl_gauss else None, per_cfg=per_cfg or PER_TEST_CFG,
                    total_steps=total_steps, eval_every=eval_every)


def _fill(agent, n=50, big=True):
    for i in range(n):
        s, pa, a, r, ns, d = _transition(i)
        if big and i % 9 == 4:
            r = 1000.0 if i % 2 else -500.0                                         # exercises the HL-Gauss clip
        agent.store(s, pa, a, r, ns, d)


def _test_equivalence(hl_gauss: bool, use_cdf: bool = True):
    """P4: with the same slots and all weights 1, PERAgent.learn() makes exactly DDQNAgent.learn()'s update.
    grad_clip is tiny so that gradient clipping is active in every update and part of what is compared."""
    ref = _agent(hl_gauss, use_cdf=use_cdf, cls=DDQNAgent, grad_clip=1e-3)
    per = _agent(hl_gauss, use_cdf=use_cdf, per_cfg=dict(PER_TEST_CFG, alpha=0.0, beta0=0.0, beta_end=0.0),
                 grad_clip=1e-3)
    per.net.load_state_dict(ref.net.state_dict())
    per.optimizer.load_state_dict(ref.optimizer.state_dict())
    _fill(ref)
    _fill(per)
    rng = np.random.default_rng(7)
    for _ in range(5):                                       # 5 updates, crossing a target sync (sync_every = 3)
        slots = rng.integers(0, len(ref.buffer), 32)
        ref.buffer.sample = lambda k, device, s=slots: ref.buffer.get_slots(s, device=device)
        per.buffer.sample_prioritized = (lambda k, beta, device, s=slots:
                                         (per.buffer.get_slots(s, device=device), s, torch.ones(32)))
        m_ref, m_per = ref.learn(), per.learn()
        assert m_ref.keys() == m_per.keys()
        for k in m_ref:                                      # exactly equal (NaN only where both are NaN)
            assert m_ref[k] == m_per[k] or (math.isnan(m_ref[k]) and math.isnan(m_per[k])), k
    for (name, a), b in zip(ref.net.state_dict().items(), per.net.state_dict().values()):
        assert torch.equal(a, b), name                       # bit for bit, online and target networks
    assert ref.num_updates == per.num_updates == 5
    # The real sampler with alpha = 0 and beta = 0 gives exactly these conditions: uniform P and all weights 1
    _, _, w = PrioritizedReplayBuffer.sample_prioritized(per.buffer, 32, 0.0, "cpu")   # the unpatched method
    assert torch.equal(w, torch.ones(32))
    assert np.allclose(per.buffer.scaled[:len(per.buffer)], 1.0)                   # alpha = 0: p^0 = 1 for all
    name = "SmoothL1" if not hl_gauss else ("HL-Gauss CDF" if use_cdf else "HL-Gauss PDF")
    print(f"P4 equivalence with DDQNAgent.learn() ({name}): identical metrics and parameters after 5 updates: passed")


def _test_weighted_loss(hl_gauss: bool):
    """P4b: with non-trivial weights, PERAgent.learn()'s loss and update equal mean_j(w_j * l_j), where l_j is Member
    1's own batch loss (compute_hl_gauss_loss / SmoothL1Loss) evaluated on sample j alone."""
    import copy
    from hl_gauss import compute_hl_gauss_loss
    per = _agent(hl_gauss, grad_clip=1e-3)
    _fill(per)
    ref_net, ref_opt_state = copy.deepcopy(per.net), copy.deepcopy(per.optimizer.state_dict())
    rng = np.random.default_rng(11)
    slots = rng.integers(0, len(per.buffer), 32)
    w = torch.as_tensor(rng.uniform(0.05, 1.0, 32), dtype=torch.float32)
    per.buffer.sample_prioritized = lambda k, beta, device: (per.buffer.get_slots(slots, device=device), slots, w)
    state, prev_action, action, reward, next_state, done = per.buffer.get_slots(slots, device="cpu")
    # Reference: the same networks, Member 1's loss per sample, weighted mean, same clip and Adam step
    ref = _agent(hl_gauss, grad_clip=1e-3, cls=DDQNAgent)
    ref.net.load_state_dict(ref_net.state_dict())
    ref.optimizer.load_state_dict(ref_opt_state)
    with torch.no_grad():
        target = ref.td_target(reward, next_state, action, done)
    if hl_gauss:
        logits = ref.net.forward_logits(state, prev_action, model="online")[torch.arange(32), action]
        losses = torch.stack([compute_hl_gauss_loss(logits[j:j + 1], target[j:j + 1], ref.hl_config)
                              for j in range(32)])
    else:
        est = ref.td_estimate(state, prev_action, action)
        losses = torch.stack([torch.nn.SmoothL1Loss()(est[j:j + 1], target[j:j + 1]) for j in range(32)])
    expected = (w * losses).mean()
    ref.optimizer.zero_grad()
    expected.backward()
    torch.nn.utils.clip_grad_norm_(ref.net.online.parameters(), 1e-3)
    ref.optimizer.step()
    metrics = per.learn()
    assert math.isclose(metrics["loss"], expected.item(), rel_tol=1e-5), (metrics["loss"], expected.item())
    unweighted = losses.mean().item()
    assert not math.isclose(metrics["loss"], unweighted, rel_tol=1e-3)           # the weights matter here
    for (name, a), b in zip(ref.net.online.state_dict().items(), per.net.online.state_dict().values()):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), name
    print(f"P4b weighted loss and update = mean(w_j * l_j) with Member 1's per-sample loss "
          f"({'HL-Gauss CDF' if hl_gauss else 'SmoothL1'}): passed")


def _test_priority_update():
    """P5: only the sampled slots change, to |delta| + epsilon with delta = PLR's delta before the update."""
    from plr import episode_td_errors
    for hl_gauss in (True, False):
        agent = _agent(hl_gauss)
        with torch.no_grad():                                                      # online != target
            for p in agent.net.online.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        _fill(agent)
        n = len(agent.buffer)
        agent.buffer.update_priorities(np.arange(n), np.linspace(1.0, 50.0, n))
        before = agent.buffer.priorities.copy()
        state = np.random.get_state()
        _, slots, _ = agent.buffer.sample_prioritized(32, agent.beta(1), device="cpu")
        expected_delta, _ = episode_td_errors(agent, slots)                        # PLR's delta, same networks
        np.random.set_state(state)                                                 # learn() draws the same slots
        agent.learn()
        after = agent.buffer.priorities
        assert np.allclose(after[slots], np.abs(expected_delta) + 1e-6, rtol=1e-5, atol=1e-5)
        untouched = np.setdiff1d(np.arange(len(after)), slots)
        assert np.array_equal(after[untouched], before[untouched])
        assert math.isclose(agent.buffer.max_priority, max(50.0, float(np.abs(expected_delta).max())) + 1e-6)
    print("P5 only sampled slots updated, to |delta| + eps with PLR's pre-update delta (HL-Gauss, SmoothL1): passed")


def _test_reads():
    """P6: prioritized minibatches carry exactly the stored transitions, also after wrap-around, and the parent's
    sample() returns the same tensors as get_slots() on its slots (the basis of P4)."""
    buf = PrioritizedReplayBuffer(10, "cpu", alpha=0.6, epsilon=1e-6)
    transitions = [_transition(i) for i in range(13)]                             # wraps: slots hold 3 .. 12
    for t in transitions:
        buf.add(*t)
    np.random.seed(5)
    batch, slots, _ = buf.sample_prioritized(32, beta=0.4, device="cpu")
    for j, slot in enumerate(slots):
        i = slot + 10 if slot < 3 else slot                                        # transition stored in that slot
        s, pa, a, r, ns, d = transitions[i]
        assert torch.equal(batch[0][j], torch.from_numpy(s)) and torch.equal(batch[4][j], torch.from_numpy(ns))
        assert (batch[1][j].item(), batch[2][j].item(), batch[3][j].item(), batch[5][j].item()) == \
            (pa, a, r, float(d))
    np.random.seed(9)
    direct = buf.sample(16, device="cpu")
    np.random.seed(9)
    idx = np.random.randint(len(buf), size=16)
    via_slots = buf.get_slots((idx + buf.cursor) % buf.capacity, device="cpu")
    assert all(torch.equal(u, v) for u, v in zip(direct, via_slots))
    print("P6 sampled transitions are the stored ones (after wrap-around); sample() == get_slots(): passed")


def _test_config():
    assert validate_per_config({"alpha": "0.6", "beta0": 0.4, "beta_end": 1, "epsilon": 1e-6}) == PER_TEST_CFG
    for bad in ({"alpha": 0.6, "beta0": 0.4, "beta_end": 1.0},
                dict(PER_TEST_CFG, lr=1e-4), dict(PER_TEST_CFG, alpha=1.5), dict(PER_TEST_CFG, epsilon=0.0),
                dict(PER_TEST_CFG, beta_end=2.0)):
        try:
            validate_per_config(bad)
            raise AssertionError(f"{bad} must be rejected")
        except ValueError:
            pass
    print("P7 config validation rejects missing, unknown and out-of-range values: passed")


def _test_integration():
    """P8: a tiny training run for each of the 4 combinations of PLR and PER, through ml_train.py."""
    import subprocess
    import sys
    import tempfile
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as root:
        for sampling, replay, run in ((None, None, "smoke_seed1"), ("plr", None, "smoke_plr_seed1"),
                                      (None, "per", "smoke_per_seed1"), ("plr", "per", "smoke_plr_per_seed1")):
            cmd = [sys.executable, "ml_train.py", "--experiment", "smoke", "--seed", "1", "--smoke",
                   "--steps", "800", "--out-root", root]
            cmd += ["--sampling", sampling] if sampling else []
            cmd += ["--replay", replay] if replay else []
            done = subprocess.run(cmd, cwd=here, capture_output=True, text=True)
            assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
            out = Path(root) / run
            assert (out / "DONE").exists(), run
            assert (out / "plr_levels.csv").exists() == (sampling == "plr"), run
            assert (out / "per_stats.csv").exists() == (replay == "per"), run
            if replay == "per":
                rows = list(csv.DictReader(open(out / "per_stats.csv")))
                assert [int(r["step"]) for r in rows] == [0, 800], rows
                assert float(rows[-1]["beta"]) == 1.0 and 0.0 < float(rows[-1]["is_weight_min"]) <= 1.0
    print("P8 all 4 PLR/PER combinations train end to end, each writing only its own logs: passed")


if __name__ == "__main__":
    _test_priorities()
    _test_sampling()
    _test_weights()
    for hl, cdf in ((True, True), (True, False), (False, True)):
        _test_equivalence(hl, cdf)
    _test_weighted_loss(True)
    _test_weighted_loss(False)
    _test_priority_update()
    _test_reads()
    _test_config()
    _test_integration()
    print("PER_OK")
