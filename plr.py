"""Prioritized Level Replay (PLR) for the multi-level study.

Jiang, Grefenstette & Rocktaschel, "Prioritized Level Replay", ICML 2021: Algorithm 2 and Eqs. 1-4, adapted to our
Double DQN agent (HL-Gauss or SmoothL1). Every design choice is recorded in the PLR implementation plan.

  * episode_td_errors   delta_t of a finished episode, read back from the replay buffer and computed at episode end
                        with the agent's own learning target and its current online and target networks:
                            a* = argmax_a Q_online(s', a | a_t)
                            y  = r + gamma (1 - d) Q_target(s', a* | a_t), clipped to [v_min, v_max] for HL-Gauss
                            delta = y - Q_online(s, a | a_prev)
  * score_td1 / score_gae   the level's score: mean |delta_t| (default) or mean |GAE_t|
  * LevelPrioritizer    level scores, staleness, rank prioritization and the new-vs-replay decision

ml_train.PLRLevelSampler connects these to training. Self-tests (T1-T9 of the plan):  python plr.py
"""
import math

import numpy as np

SCORES = ("td1", "gae")
PLR_KEYS = ("score", "gae_lambda", "temperature", "staleness")


def validate_plr_config(cfg: dict) -> dict:
    """Check the `plr` section of the hyperparameter file and return it with numeric values as floats."""
    if not isinstance(cfg, dict):
        raise ValueError("the plr section must be a mapping")
    missing, unknown = set(PLR_KEYS) - set(cfg), set(cfg) - set(PLR_KEYS)
    if missing or unknown:
        raise ValueError(f"plr section: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    out = {"score": cfg["score"], "gae_lambda": float(cfg["gae_lambda"]),
           "temperature": float(cfg["temperature"]), "staleness": float(cfg["staleness"])}
    if out["score"] not in SCORES:
        raise ValueError(f"plr.score must be one of {SCORES}, got {out['score']!r}")
    if not 0.0 <= out["gae_lambda"] <= 1.0:
        raise ValueError("plr.gae_lambda must be in [0, 1]")
    if not out["temperature"] > 0.0:
        raise ValueError("plr.temperature (beta) must be > 0")
    if not 0.0 <= out["staleness"] <= 1.0:
        raise ValueError("plr.staleness (rho) must be in [0, 1]")
    return out


# ---------------------------------------------------------------------------
# TD errors of a finished episode (plan, steps 2-3)
# ---------------------------------------------------------------------------

def episode_slots(start: int, length: int, capacity: int) -> np.ndarray:
    """Replay-buffer slots of an episode of `length` transitions whose first transition is in slot `start`."""
    if not 0 <= start < capacity:
        raise ValueError(f"start slot {start} is outside [0, {capacity})")
    if not 0 < length < capacity:
        raise ValueError(f"episode length {length} must be in (0, {capacity}): longer episodes are overwritten")
    return (start + np.arange(length, dtype=np.int64)) % capacity


def episode_td_errors(agent, slots, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """delta_t and done_t (float64 arrays, one entry per slot) with the agent's current networks.

    The target is the agent's own td_target (the Double DQN target it learns from), clipped to the HL-Gauss support
    exactly as the HL-Gauss loss clips it; the SmoothL1 agent learns from the unclipped target."""
    import torch
    deltas, dones = [], []
    with torch.no_grad():
        for i in range(0, len(slots), chunk):
            state, prev_action, action, reward, next_state, done = agent.buffer.get_slots(slots[i:i + chunk],
                                                                                          device=agent.cfg.device)
            target = agent.td_target(reward, next_state, action, done)
            if agent.hl_config is not None:
                target = target.clamp(agent.hl_config.min_value, agent.hl_config.max_value)
            q = agent.net(state, prev_action, model="online").gather(1, action.unsqueeze(1)).squeeze(1)
            deltas.append((target - q).double().cpu().numpy())
            dones.append(done.double().cpu().numpy())
    return np.concatenate(deltas), np.concatenate(dones)


def score_td1(delta) -> float:
    """Mean absolute 1-step TD error: the default score."""
    return float(np.mean(np.abs(delta)))


def score_gae(delta, done, gamma: float, lam: float) -> float:
    """Mean absolute GAE (paper Eq. 2): A_T = delta_T, A_t = delta_t + gamma lam (1 - d_t) A_{t+1}."""
    delta, done = np.asarray(delta, dtype=np.float64), np.asarray(done, dtype=np.float64)
    advantages, running = np.empty_like(delta), 0.0
    for t in range(len(delta) - 1, -1, -1):
        running = delta[t] + gamma * lam * (1.0 - done[t]) * running
        advantages[t] = running
    return float(np.mean(np.abs(advantages)))


def score_episode(agent, start: int, length: int, plr_cfg: dict) -> float:
    """Score of one finished episode stored in slots start, start+1, ... (mod capacity)."""
    slots = episode_slots(start, length, agent.buffer.capacity)
    delta, done = episode_td_errors(agent, slots)
    if plr_cfg["score"] == "td1":
        return score_td1(delta)
    return score_gae(delta, done, agent.cfg.gamma, plr_cfg["gae_lambda"])


# ---------------------------------------------------------------------------
# Level sampling (plan, step 4; paper Algorithm 2)
# ---------------------------------------------------------------------------

class LevelPrioritizer:
    """Scores S, timestamps C and the episode counter c of PLR over a finite list of training levels.

    sample():  c <- c + 1; replay with probability |seen| / |levels| (the paper's annealed P_D), otherwise take an
               unseen level chosen by `choose_unseen` (ml_train passes Shayan's step-balanced rule) with S = 0;
               a replay draws from P_replay = (1 - rho) P_S + rho P_C over the seen levels, with
               P_S ~ (1 / rank)^(1 / beta) (rank 1 = highest score) and P_C ~ c - C_i; finally C_l <- c.
    update():  S_l <- the new score (replaced, as in the paper).

    Tied scores share the mean rank weight of the ranks they occupy. This is exactly the probability that random
    tie-breaking gives each of them (the sum of all rank weights does not depend on the order), and it uses no
    random numbers, so logging the distribution never changes the training run."""

    def __init__(self, levels, temperature: float, staleness: float, choose_unseen):
        self.levels = list(levels)
        if not self.levels or len(set(self.levels)) != len(self.levels):
            raise ValueError("levels must be a non-empty list without repeats")
        self.index = {lvl: i for i, lvl in enumerate(self.levels)}
        self.temperature, self.staleness = float(temperature), float(staleness)
        self.choose_unseen = choose_unseen
        n = len(self.levels)
        self.scores = np.zeros(n)
        self.timestamps = np.zeros(n, dtype=np.int64)
        self.seen = np.zeros(n, dtype=bool)
        self.samples = np.zeros(n, dtype=np.int64)
        self.episode_count = 0                      # c: episodes sampled so far

    def replay_probability(self) -> float:
        """P_D(replay) = |seen| / |levels|."""
        return float(self.seen.sum()) / len(self.levels)

    def _rank_weights(self, scores: np.ndarray) -> np.ndarray:
        weight_of_rank = (1.0 / np.arange(1, len(scores) + 1)) ** (1.0 / self.temperature)
        weights = np.empty(len(scores))
        values, inverse = np.unique(-scores, return_inverse=True)       # ascending -score = descending score
        first_rank = 0
        for group in range(len(values)):
            members = np.flatnonzero(inverse == group)
            weights[members] = weight_of_rank[first_rank:first_rank + len(members)].mean()
            first_rank += len(members)
        return weights / weights.sum()

    def replay_distribution(self, c: int) -> np.ndarray:
        """P_replay over all levels (0 for unseen levels) at episode count c."""
        seen = np.flatnonzero(self.seen)
        p = np.zeros(len(self.levels))
        if len(seen) == 0:
            return p
        p_score = self._rank_weights(self.scores[seen])
        staleness = (c - self.timestamps[seen]).astype(np.float64)
        # Safety only: c is increased before every draw, so each seen level has staleness >= 1 there.
        p_stale = staleness / staleness.sum() if staleness.sum() > 0 else np.full(len(seen), 1.0 / len(seen))
        p[seen] = (1.0 - self.staleness) * p_score + self.staleness * p_stale
        return p

    def next_replay_distribution(self) -> np.ndarray:
        """The distribution the next replay draw would use (for logging; uses no random numbers)."""
        return self.replay_distribution(self.episode_count + 1)

    def sample(self):
        self.episode_count += 1
        c = self.episode_count
        unseen = [lvl for lvl, s in zip(self.levels, self.seen) if not s]
        if unseen and np.random.rand() >= self.replay_probability():
            level = self.choose_unseen(unseen)
            if level not in unseen:
                raise RuntimeError(f"choose_unseen returned {level!r}, which is not an unseen level")
            i = self.index[level]
            self.seen[i], self.scores[i] = True, 0.0
        else:
            i = int(np.random.choice(len(self.levels), p=self.replay_distribution(c)))
        self.timestamps[i] = c
        self.samples[i] += 1
        return self.levels[i]

    def update(self, level, score: float) -> None:
        i = self.index[level]
        if not self.seen[i]:
            raise ValueError(f"level {level} was never sampled")
        if not math.isfinite(score):
            raise ValueError(f"score of level {level} is not finite: {score}")
        self.scores[i] = float(score)


# ---------------------------------------------------------------------------
# Self-tests:  python plr.py   (one "passed" line per test, T1-T9 of the plan)
# ---------------------------------------------------------------------------

def _toy_episode(length: int, base: int, n_actions: int):
    """A frame-stacked episode with known contents: frame k is filled with the value base + k, so the state of step
    t holds the values base+t .. base+t+3. Actions and previous actions differ from step to step, and the reward of
    step t is t + 0.5. Only the last transition is terminal."""
    frames = [np.full((64, 84), base + k, dtype=np.uint8) for k in range(length + 4)]
    states = [np.stack(frames[t:t + 4]) for t in range(length + 1)]
    actions = [(3 * t + 1) % n_actions for t in range(length)]
    prev_actions = [0] + actions[:-1]
    rewards = [t + 0.5 for t in range(length)]
    dones = [t == length - 1 for t in range(length)]
    return [(states[t], prev_actions[t], actions[t], rewards[t], states[t + 1], dones[t]) for t in range(length)]


def _test_buffer():
    import torch
    from ddqn import ReplayBuffer

    capacity, old_len, ep_len = 10, 7, 6
    old, episode = _toy_episode(old_len, 10, 8), _toy_episode(ep_len, 100, 8)

    # T1: the episode wraps past the end of the buffer (slots 7, 8, 9, 0, 1, 2) and overwrites old transitions
    buffer = ReplayBuffer(capacity, device="cpu")
    for transition in old:
        buffer.add(*transition)
    start = buffer.cursor
    for transition in episode:
        buffer.add(*transition)
    slots = episode_slots(start, ep_len, capacity)
    assert list(slots) == [7, 8, 9, 0, 1, 2], slots
    state, prev_action, action, reward, next_state, done = buffer.get_slots(slots, device="cpu")
    assert state.dtype == next_state.dtype == torch.uint8 and state.shape == (ep_len, 4, 64, 84)
    assert prev_action.dtype == action.dtype == torch.int64 and reward.dtype == done.dtype == torch.float32
    for t, (s, pa, a, r, ns, d) in enumerate(episode):
        assert torch.equal(state[t], torch.from_numpy(s)) and torch.equal(next_state[t], torch.from_numpy(ns)), t
        assert (prev_action[t].item(), action[t].item(), reward[t].item(), done[t].item()) == (pa, a, r, float(d)), t
    try:
        ReplayBuffer(capacity, device="cpu").get_slots([0])
        raise AssertionError("an empty slot must be rejected")
    except ValueError:
        pass
    print("T1 get_slots returns the stored episode across the wrap-around: passed")

    # T2: get_slots is read-only, so sample() draws exactly the same batches with or without it
    def filled():
        b = ReplayBuffer(capacity, device="cpu")
        for transition in old + episode:
            b.add(*transition)
        return b

    plain, read = filled(), filled()
    before = (set(read.pending), read.cursor, read.count, read.refs.copy(), list(read.free))
    read.get_slots(slots, device="cpu")
    after = (set(read.pending), read.cursor, read.count, read.refs.copy(), list(read.free))
    assert before[:3] == after[:3] and np.array_equal(before[3], after[3]) and before[4] == after[4]
    for b in (plain, read):
        b.get_slots(slots[:2], device="cpu")    # a call between two samples must not change the next one either
    for _ in range(3):
        np.random.seed(123)
        x = plain.sample(16, device="cpu")
        np.random.seed(123)
        y = read.sample(16, device="cpu")
        read.get_slots(slots, device="cpu")
        assert all(torch.equal(u, v) for u, v in zip(x, y))
    print("T2 get_slots leaves the buffer and sample() unchanged: passed")


def _agent_for_test(hl_gauss: bool):
    import torch
    from ddqn import AgentConfig, DDQNAgent
    from hl_gauss import HLGaussConfig

    torch.manual_seed(0)
    cfg = AgentConfig(gamma=0.9, buffer_capacity=10, device="cpu", use_hl_gauss=hl_gauss)
    hl = HLGaussConfig(num_bins=51, min_value=-70.0, max_value=620.0, sigma_ratio=1.5, use_cdf=True)
    agent = DDQNAgent((4, 64, 84), 8, cfg, hl_config=hl if hl_gauss else None)
    with torch.no_grad():                       # online != target, so using the wrong network is detected
        for p in agent.net.online.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return agent


def _test_td_errors(hl_gauss: bool):
    """T3 (HL-Gauss, CDF targets) and T4 (SmoothL1): delta from the buffer equals delta computed by hand from the
    original arrays, following learn()'s own path for the estimate."""
    import torch
    from hl_gauss import logits_to_q_values

    agent = _agent_for_test(hl_gauss)
    old, episode = _toy_episode(7, 10, 8), _toy_episode(6, 100, 8)
    # Large rewards push some targets outside [-70, 620], so the HL-Gauss clip is exercised (and must not be
    # applied to SmoothL1).
    episode[1] = episode[1][:3] + (1000.0,) + episode[1][4:]
    episode[2] = episode[2][:3] + (-500.0,) + episode[2][4:]
    for transition in old:
        agent.store(*transition)
    start = agent.buffer.cursor
    for transition in episode:
        agent.store(*transition)

    s = torch.from_numpy(np.stack([e[0] for e in episode]))
    pa = torch.tensor([e[1] for e in episode])
    a = torch.tensor([e[2] for e in episode])
    r = torch.tensor([e[3] for e in episode], dtype=torch.float32)
    ns = torch.from_numpy(np.stack([e[4] for e in episode]))
    d = torch.tensor([float(e[5]) for e in episode])
    rows = torch.arange(len(episode))
    with torch.no_grad():
        if hl_gauss:        # learn(): logits of all actions -> expected value over the CDF bin centers
            q_all = logits_to_q_values(agent.net.forward_logits(s, pa, model="online"), agent.hl_config)
        else:               # learn(): td_estimate
            q_all = agent.net(s, pa, model="online")
        q = q_all[rows, a]
        best = agent.net(ns, a, model="online").argmax(dim=1)          # previous action of s' is a_t
        y = r + 0.9 * (1.0 - d) * agent.net(ns, a, model="target")[rows, best]
        unclipped = y.clone()
        if hl_gauss:
            y = y.clamp(-70.0, 620.0)
        expected = (y - q).double().numpy()

    slots = episode_slots(start, len(episode), agent.buffer.capacity)
    delta, done = episode_td_errors(agent, slots, chunk=4)             # chunk boundary inside the episode
    assert np.allclose(delta, expected, atol=1e-4), (delta, expected)
    assert np.array_equal(done, d.double().numpy())
    assert bool((unclipped > 620).any() and (unclipped < -70).any()), "the toy episode must exercise the clip"
    if hl_gauss:                                # the clip changed delta, so a missing clip would have failed above
        assert not np.allclose(delta, (unclipped - q).double().numpy(), atol=1e-4)
    # The whole score agrees with the hand-computed delta too
    plr_cfg = {"score": "td1", "gae_lambda": 0.95, "temperature": 0.1, "staleness": 0.1}
    assert math.isclose(score_episode(agent, start, len(episode), plr_cfg), score_td1(expected), rel_tol=1e-5)
    name = "T3 TD errors, HL-Gauss (CDF), match the hand computation" if hl_gauss else \
        "T4 TD errors, SmoothL1, match the hand computation"
    print(f"{name}: passed")


def _test_scores():
    rng = np.random.default_rng(0)
    delta = rng.normal(size=50)
    done = (rng.random(50) < 0.1).astype(float)
    assert math.isclose(score_gae(delta, done, 0.9, 0.0), score_td1(delta))
    # Hand-computed: gamma 0.9, lambda 0.5 -> gamma*lambda = 0.45
    a2 = 3.0
    a1 = -2.0 + 0.45 * a2
    a0 = 1.0 + 0.45 * a1
    assert math.isclose(score_gae([1.0, -2.0, 3.0], [0, 0, 1], 0.9, 0.5), (abs(a0) + abs(a1) + abs(a2)) / 3)
    # A done flag in the middle stops the recursion there
    a1 = -2.0
    a0 = 1.0 + 0.45 * a1
    assert math.isclose(score_gae([1.0, -2.0, 3.0], [0, 1, 0], 0.9, 0.5), (abs(a0) + abs(a1) + 3.0) / 3)
    print("T5 GAE score: lambda = 0 equals td1, hand-computed examples match: passed")


def _prioritizer(levels, temperature, staleness):
    return LevelPrioritizer(levels, temperature, staleness,
                            choose_unseen=lambda unseen: unseen[np.random.randint(len(unseen))])


def _test_distributions():
    levels = ["a", "b", "c", "d", "e"]
    for beta in (0.1, 0.5, 1.0):
        pr = _prioritizer(levels, beta, 0.0)
        pr.seen[:] = True
        pr.scores[:] = [0.3, 2.0, 0.1, 5.0, 1.0]            # ranks: d=1, b=2, e=3, a=4, c=5
        w = (1.0 / np.array([4, 2, 5, 1, 3])) ** (1.0 / beta)
        p = pr.replay_distribution(c=7)
        assert math.isclose(p.sum(), 1.0) and np.allclose(p, w / w.sum()), (beta, p)
    # Ties: b and d share ranks 1 and 2, so each gets the mean of those two rank weights
    pr = _prioritizer(levels, 0.5, 0.0)
    pr.seen[:] = True
    pr.scores[:] = [0.3, 5.0, 0.1, 5.0, 1.0]
    w = (1.0 / np.arange(1, 6)) ** 2.0
    p = pr.replay_distribution(c=7)
    assert math.isclose(p[1], p[3]) and math.isclose(p[1], (w[0] + w[1]) / 2 / w.sum())
    # Mixture with staleness, and unseen levels get no mass
    pr = _prioritizer(levels, 1.0, 0.3)
    pr.seen[:] = [True, True, True, False, True]
    pr.scores[:] = [0.3, 2.0, 0.1, 0.0, 1.0]
    pr.timestamps[:] = [1, 4, 2, 0, 6]
    c = 8
    w = 1.0 / np.array([3, 1, 4, 2])                       # a, b, c, e
    stale = c - np.array([1, 4, 2, 6], dtype=float)
    expected = 0.7 * w / w.sum() + 0.3 * stale / stale.sum()
    p = pr.replay_distribution(c)
    assert p[3] == 0.0 and np.allclose(p[[0, 1, 2, 4]], expected) and math.isclose(p.sum(), 1.0)
    print("T6 replay distribution: rank weights, ties, staleness mixture, sums to 1: passed")


def _test_replay_decision():
    levels = [f"L{i}" for i in range(15)]
    # The new-vs-replay decision: with 5 of 15 levels seen, a new level is taken with probability 1 - 5/15
    np.random.seed(0)
    trials, new = 20000, 0
    for _ in range(trials):
        pr = _prioritizer(levels, 0.1, 0.1)
        pr.seen[:5] = True
        pr.timestamps[:5] = np.arange(1, 6)
        pr.episode_count = 5
        assert math.isclose(pr.replay_probability(), 5 / 15)
        new += pr.index[pr.sample()] >= 5
    assert abs(new / trials - 10 / 15) < 0.015, new / trials
    # choose_unseen is only ever given unseen levels, and once all are seen it is never called again
    calls = []

    def chooser(unseen):
        assert not any(pr.seen[pr.index[lvl]] for lvl in unseen)
        calls.append(len(unseen))
        return unseen[np.random.randint(len(unseen))]

    pr = LevelPrioritizer(levels, 0.1, 0.1, chooser)
    for _ in range(400):
        pr.update(pr.sample(), np.random.rand())
    assert pr.seen.all() and len(calls) == 15 and pr.replay_probability() == 1.0
    print("T7 replay probability |seen|/|levels|, unseen levels only from choose_unseen: passed")


def _test_staleness():
    levels = [f"L{i}" for i in range(6)]
    np.random.seed(1)
    pr = _prioritizer(levels, 0.5, 1.0)
    for _ in range(300):
        c = pr.episode_count + 1
        seen = pr.seen.copy()
        if seen.any():
            assert (c - pr.timestamps[seen]).min() >= 1                 # every seen level is at least 1 stale
            stale = (c - pr.timestamps[seen]).astype(float)
            assert np.allclose(pr.replay_distribution(c)[seen], stale / stale.sum())   # rho = 1: pure staleness
        level = pr.sample()
        assert pr.timestamps[pr.index[level]] == pr.episode_count == c
        pr.update(level, np.random.rand())
    assert pr.samples.sum() == 300
    print("T8 staleness: timestamp = c of the last draw, every seen level at least 1 stale: passed")


def _test_update():
    pr = _prioritizer(["a", "b"], 0.1, 0.1)
    level = pr.sample()
    pr.update(level, 5.0)
    pr.update(level, 1.0)
    assert pr.scores[pr.index[level]] == 1.0
    other = "b" if level == "a" else "a"
    for bad in ((other, 1.0), (level, float("nan"))):
        try:
            pr.update(*bad)
            raise AssertionError(f"update{bad} must be rejected")
        except ValueError:
            pass
    good = validate_plr_config({"score": "gae", "gae_lambda": "0.95", "temperature": 0.1, "staleness": 0.3})
    assert good == {"score": "gae", "gae_lambda": 0.95, "temperature": 0.1, "staleness": 0.3}
    for bad in ({"score": "l2", "gae_lambda": 0.95, "temperature": 0.1, "staleness": 0.1},
                {"score": "td1", "gae_lambda": 0.95, "temperature": 0.1},
                {"score": "td1", "gae_lambda": 0.95, "temperature": 0.1, "staleness": 0.1, "alpha": 1.0}):
        try:
            validate_plr_config(bad)
            raise AssertionError(f"{bad} must be rejected")
        except ValueError:
            pass
    print("T9 update replaces the score; bad updates and configs are rejected: passed")


if __name__ == "__main__":
    _test_buffer()
    _test_td_errors(hl_gauss=True)
    _test_td_errors(hl_gauss=False)
    _test_scores()
    _test_distributions()
    _test_replay_decision()
    _test_staleness()
    _test_update()
    print("PLR_OK")
