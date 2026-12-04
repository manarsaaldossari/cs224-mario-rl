# Multi-Level Generalization Plan: HL-Gauss Double DQN on Super Mario Bros

**Owner:** Member 2 (multi-level training / generalization)
**Builds on:** Member 1's single-level baseline vs. HL-Gauss comparison
**Feeds into:** Mario-specific modifications, hyperparameter search, ablations (Members 3–4)
**Paper:** Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML 2024

This is the **full plan**: the motivation and reasoning behind every choice. The one-page version, the current status and the commands to run the code are in [README.md](README.md). The core HL-Gauss implementation (Member 1) is documented in [README_HLGAUSS.md](README_HLGAUSS.md).

> **Status:** all 33 runs done with the paper-exact CDF targets (`use_cdf: true`, branch `manar-exp-cdf`, sigma_ratio 1.0), including `gen_hl_long` (3M steps). Results: [RESULTS_MULTILEVEL.md](RESULTS_MULTILEVEL.md) and the [visual report](reports/multilevel_report.html). The first-round PDF runs are kept in `results_multilevel_pdf/` for comparison.

---

## TL;DR

1. **All models are trained from scratch.** The course-provided `pretrained.pt` is not used anywhere.
2. **One fixed split of the 32 levels is used for every phase:** 15 train / 2 validation / 12 test / 3 excluded (mazes).
   - Both the train and test sets contain **early-world (1–4)** and **late-world (5–8)** levels.
   - Models differ only in *which subset of the train levels* they see. No model ever trains on a test level.
3. **Phase 0 (no GPU):** read Member 1's code, build multi-level training and per-level evaluation, run sanity checks. *Code done: `ml_levels.py`, `ml_train.py`, `ml_eval.py`, `ml_summarize.py`, `run_multilevel.sh`, `smoke_multilevel.sh`.*
4. **Phase 1 (9 runs):** three "type specialists" (Run & Jump, Athletic, Castle), HL-Gauss, 3 seeds each.
5. **Phase 2 (mostly free):** evaluate every specialist on every group's levels (a "transfer matrix"). Optionally train one merged model.
6. **Phase 3 (6 runs):** two "era models" with the same mix of level types: **Early** (Worlds 1–3) and **Late** (Worlds 5–6). Both are tested on early and late test levels.
7. **Phase 4 (6 runs):** a generalist on all 15 train levels, **HL-Gauss vs. baseline**, 3 seeds each.
8. **Main questions:**
   - Does training on more varied levels help on unseen levels?
   - Do later worlds need later-world training data?
   - **Does HL-Gauss's advantage over regression grow as training gets more varied?** The paper says it should. This is our strongest "claims vs. reality" result.

---

## 1. Why this part matters for the project

The paper argues that replacing the regression loss (MSE or SmoothL1) with a classification loss (HL-Gauss cross-entropy) helps most when:

- **The setting is multi-task.** Section 4.2 reports 1.8–2.1× improvements in multi-task Atari. Single-game gains are consistent but smaller.
- **The tasks are diverse.** Appendix D.4: HL-Gauss gave only a constant improvement on Space Invaders (29 variants) but scaled better on Asteroids (63 variants). The authors attribute this to the amount and diversity of training data.
- **Targets are noisy and non-stationary.** Section 6 argues cross-entropy handles both better.

Training on several Mario levels is the multi-task setting. The value targets are also more varied, because each level has different hazards, lengths and reward patterns. Member 1's single-level runs give the single-task point, and our runs give the multi-task points. Together they show whether the paper's central claim holds in Mario. This feeds the report's **Results vs. baseline** and **Claims vs. reality** sections.

The course brief evaluates on "x-distance and level completion on a **held-out** level". Generalization to unseen levels is therefore the metric that counts, and this phase produces it.

---

## 2. Key ideas in plain words

| Term | Meaning here |
|---|---|
| **Train levels** | Levels the agent plays during training. |
| **Validation levels** | Never trained on. Used to make decisions (sampling scheme, buffer size, hyperparameters), never reported as the final result. |
| **Test levels** | Never trained on and **never used for any decision**. They give the final reported numbers. Tuning on them makes results optimistic and invalid. |
| **Generalization gap** | Train-level performance minus test-level performance. A big gap means the agent memorized layouts. Low train performance means it *failed to learn*, which is a different problem. |
| **Remake** | A later level that reuses an earlier layout with more or harder hazards. Pairs: 1-3→5-3, 1-4→6-4, 2-2→7-2, 2-3→7-3, 2-4→5-4. If the original is trained on and the remake is tested, we measure **robustness** (same layout, harder), not true generalization. The original must never be a test level when its remake is trained on, since that would leak the layout. |
| **Era** | Early worlds (1–4) vs. late worlds (5–8). Later worlds are generally harder: more enemies, new enemy types (Bullet Bills, Hammer Bros), longer gaps, longer fire bars. |
| **Specialist / era model / generalist** | A model trained on one level type / on one era / on all train levels. |
| **Positive transfer / interference** | Training on A helps on B / hurts on B. |

---

## 3. The level split

### 3.1 Level types

Based on the shared *levels Information* document, with two merges:

| Type | What the agent must learn | Levels |
|---|---|---|
| **Run & Jump** (overworld + underground) | Move right; time jumps over pits, pipes and walking enemies | 1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 6-2, 7-1, 8-1, 8-2, 8-3 (+ underground 1-2, 4-2) |
| **Athletic** | Precise jumps between narrow platforms; *waiting* for moving or pulley lifts | 1-3, 2-3, 3-3, 4-3, 5-3, 6-3, 7-3 |
| **Castle** | Dodge fire bars, lava bubbles and lava pits; get past Bowser | 1-4, 2-4, 3-4, 5-4, 6-4 |
| **Underwater** | Different physics: swim by tapping A | 2-2, 7-2 |
| **Maze castle** | Memorize one route or loop forever | 4-4, 7-4, 8-4 |

- **Underground is merged into Run & Jump.** It is the same skill with a darker look and a low ceiling, and there are only two underground levels.
- **Underwater has no specialist.** There is one non-remake level (2-2) and its remake (7-2). It is included in the generalist and tested via 7-2.
- **Mazes are excluded.** They test memorization, not generalization, and "furthest x" is misleading there because looping resets x.

### 3.2 The global split (fixed for all phases)

| Level | Era | Type | Notable content | **Set** | Reason |
|---|---|---|---|---|---|
| 1-1 | Early | Run & Jump | Goombas, Koopas | **TRAIN** | Simplest level, where basic skills are learned from scratch |
| 1-2 | Early | Run & Jump (underground) | Dark, low ceiling | **TRAIN** | One of only two underground levels; 4-2 is kept for test |
| 1-3 | Early | Athletic | Tree-top platforms | **TRAIN** | Original of remake 5-3 |
| 1-4 | Early | Castle | Fire bars, Bowser | **TRAIN** | Original of 6-4, which is also train (no leak) |
| 2-1 | Early | Run & Jump | Basic overworld | **TRAIN** | |
| 2-2 | Early | Underwater | Swimming, Bloopers | **TRAIN** | Only non-remake underwater level |
| 2-3 | Early | Athletic (bridges) | Flying Cheep Cheeps | **TRAIN** | Original of remake 7-3 |
| 2-4 | Early | Castle | Fire bars, Bowser | **TRAIN** | Original of remake 5-4 |
| 3-1 | Early | Run & Jump (night) | Hammer Bro | **VAL** | Early-era validation |
| 3-2 | Early | Run & Jump (night) | Plain overworld | **TRAIN** | Night visuals |
| 3-3 | Early | Athletic (night) | Pulley lifts | **TRAIN** | Teaches waiting for lifts |
| 3-4 | Early | Castle | Fire bars | **TEST: unseen** | Only non-maze castle with a fresh layout |
| 4-1 | Early | Run & Jump | **Lakitu / Spinies** | **TEST: novel enemy** | Lakitu is never trained on |
| 4-2 | Early | Run & Jump (underground) | Lifts over pits | **TEST: unseen** | |
| 4-3 | Early | Athletic | Mushroom platforms, pulley lifts | **TEST: unseen** | |
| 4-4 | — | Maze | — | **EXCLUDED** | |
| 5-1 | Late | Run & Jump | **Bullet Bills** | **TRAIN** | Late-era overworld; introduces Bullet Bills |
| 5-2 | Late | Run & Jump | **Hammer Bros** | **TRAIN** | Late-era overworld; introduces Hammer Bros |
| 5-3 | Late | Athletic | Remake of 1-3 + Bullet Bills | **TEST: remake** | |
| 5-4 | Late | Castle | Remake of 2-4, harder | **TEST: remake** | |
| 6-1 | Late | Run & Jump (night) | **Lakitu** | **TEST: novel enemy** | |
| 6-2 | Late | Run & Jump (night) | Many pipes | **TRAIN** | Late-era night overworld |
| 6-3 | Late | Athletic | Bullet Bills | **TRAIN** | Only non-remake late-era athletic level |
| 6-4 | Late | Castle | Remake of 1-4, longer fire bars | **TRAIN** | Only way to include a late-era castle (all late castles are remakes or mazes) |
| 7-1 | Late | Run & Jump | Hammer Bros + Bullet Bills | **TEST: unseen** | |
| 7-2 | Late | Underwater | Remake of 2-2 | **TEST: remake** | Only possible underwater test |
| 7-3 | Late | Athletic (bridges) | Remake of 2-3 | **TEST: remake** | |
| 7-4 | — | Maze | — | **EXCLUDED** | |
| 8-1 | Late | Run & Jump | Very long, many pits | **VAL** | Late-era validation |
| 8-2 | Late | Run & Jump | **Lakitu** + Bullet Bills | **TEST: novel enemy** | |
| 8-3 | Late | Run & Jump | Hammer Bros + Bullet Bills, castle walls | **TEST: unseen** | |
| 8-4 | — | Maze | — | **EXCLUDED** | |

**Summary**

| Set | # | Early worlds (1–4) | Late worlds (5–8) |
|---|---|---|---|
| Train | 15 | 1-1, 1-2, 1-3, 1-4, 2-1, 2-2, 2-3, 2-4, 3-2, 3-3 | 5-1, 5-2, 6-2, 6-3, 6-4 |
| Validation | 2 | 3-1 | 8-1 |
| Test: unseen layout (known enemies) | 5 | 3-4, 4-2, 4-3 | 7-1, 8-3 |
| Test: novel enemy (Lakitu) | 3 | 4-1 | 6-1, 8-2 |
| Test: remake (same layout, harder) | 4 | — | 5-3, 5-4, 7-2, 7-3 |
| Excluded (mazes) | 3 | 4-4 | 7-4, 8-4 |

The three test categories answer different questions:

- **Unseen:** can the agent play a *new layout* made of things it has seen?
- **Novel enemy:** can it handle an enemy it has *never* seen?
- **Remake:** is it robust to *harder versions* of a layout it knows?

**Why only two validation levels?** Mario has only 29 usable levels, and every level moved to validation is one fewer to train or test on. Validation is used only for decisions such as sampling scheme or buffer size, not for the reported numbers (Section 5), so one level per era is enough. The hyperparameter-search teammate can still use them.

### 3.3 Differences from the *levels Information* document's split (and why)

The document trains on Worlds 1–2 only. I kept its core logic: originals in train and remakes in test, and mazes excluded. I changed four things:

1. **Late-world levels are in train (5-1, 5-2, 6-2, 6-3, 6-4).** If every training level is early and every test level is late, a bad test score could mean "new layout" or "later worlds are harder", and we couldn't tell which. Having late levels in both train and test makes the era comparison in Phase 3 possible.
2. **Hammer Bros, Bullet Bills and night visuals appear in training** (5-2, 5-1, 3-2, 6-2). Failures on the "unseen" test levels are then about layout, not about a never-seen enemy or look.
3. **Lakitu is kept completely out of training** (4-1, 6-1 and 8-2 are all test). This gives a clean never-seen-enemy probe in both eras.
4. **3-3 (pulley lifts) is in train.** Athletic is expected to be hardest, because the agent has to stop and wait, and one example (1-3) is not enough to learn that.

> **Coordinate with the group:** ideally all four members use this split and the from-scratch setting. In particular:
> - Member 1 has rerun their baseline vs. HL-Gauss comparison **from scratch** (settled).
> - If Member 1 tested on a level that is in our train set, either adjust or note it clearly.

---

## 4. Phases

### Phase 0: Preparation (before any GPU training)

**0.1 Member 1's code and settings (done).** All multi-level hyperparameters live in [`config/multilevel/hparams.yaml`](config/multilevel/hparams.yaml). Values come from Member 1's finished sweep (`hlgauss_exp2`).

| Setting | Value | Why it matters here |
|---|---|---|
| Baseline loss | SmoothL1 (`ddqn.py`) | |
| HL-Gauss `v_min`, `v_max` | [-70, 620] (range sweep: little effect) | Member 1 traced TD targets in about [-64, 613] when playing from 1-1. Our runs log the clipped fraction (`clip_low_frac`, `clip_high_frac` in `progress.csv`) to check that it also covers castles and later levels. |
| Number of bins | 51 | Member 1 swept 21 / 51 / 101 / 201 / 401 |
| σ / bin width | **1.5** | Paper default 0.75; Member 1 swept 0.25–2.0, 1.5 best |
| Reward | Course reward (gym-super-mario-bros style) plus a 500 bonus per stage cleared during training | One-level episodes keep the same reward, so the range should carry over |
| γ, batch, buffer, sync | γ=0.9, batch 32, buffer 30k, sync 2000 | |
| lr | **1e-4** (both losses) | Swept 1e-3 / 5e-4 / 2.5e-4 / 1e-4 |
| **ε schedule** | **1.0** → 0.05, decay 0.99999 (swept 0.9999 / 0.99995) | `ml_train.py` refuses to run unless ε starts at 1.0 |
| **Init** | **None (from scratch)** | Enforced by `ml_train.py` |
| Total steps | 1M per experiment (×3 for `gen_hl_long`) | |
| Member 1's setting | Start at 1-1 and play on through the stages (`one_stage: false`), evaluated on full games from 1-1 | Their sweep is tuned for this single-start setting; see the caveat in Phase 5 |

**0.2 Multi-level training env (done: `LevelSampler` in `ml_train.py`; experiment definitions in `ml_levels.py`).**

- Build one env per training level up front: `make_env(start=lvl, one_stage=True)`. Building an env saves the start state, so don't rebuild it every episode.
- At each episode reset, pick the next level with **step-balanced sampling**: choose the level with the fewest environment steps so far, breaking ties at random.
  - *Why not uniform per episode?* Episodes on easy levels last much longer than episodes on hard levels, which end in early deaths. Uniform episode sampling would quietly spend most of the budget on easy levels.
- Log steps and episodes per level, and per-level training return (`level_stats.csv`).
- `level_sampling: step_balanced | uniform` in `hparams.yaml`; Member 1's `MultiStartEnv` in `train.py` is the uniform variant.

**0.3 Per-level evaluation script (done: `ml_eval.py`; used during training and standalone).**

- For each level, use `make_env(start=lvl, one_stage=True, shaped=False)` and play the greedy policy until death or the flag. Record `max_x`, `completed` and `steps`.
- Also run the official `verify.py` (full game from 1-1) on final models.

**0.4 Sanity checks.**

1. **Determinism.** Run the same greedy policy twice on one level. If the results are identical (likely, since the NES emulator is deterministic), one greedy episode per level is exact, and variance comes from **seeds**. Optionally also report a 5-episode average with ε=0.05.
2. **Castle completion is detected** by the evaluator (the course README mentions an axe bug fixed in v1.1).
3. **HL-Gauss support range.** Work out the largest and smallest possible return from the reward definition. With γ=0.9, |Q| is at most about max|reward| / (1−γ), plus the 500 stage-clear bonus. Check that `[v_min, v_max]` covers it. During training, log the fraction of targets that land in the edge bins; if it is non-trivial, the range is too narrow.
4. **Stall kill.** The training env (`shaped=True`) kills Mario if he stalls. Compare the stall threshold with how long Mario must wait for lifts (3-3, 4-3) or fire bars (castles). If the threshold is too short, the agent is punished for waiting. This goes to the Mario-modifications teammate.
5. **Throughput.** Time 10k steps to estimate the wall-clock time of 1M steps.
6. **Level lengths.** To compare progress across levels we need each level's end x. First check whether `nes_py` exposes it. Otherwise use the `x_pos` when `flag_get` first fires in any run. Until a level is cleared, use the best `max_x` any model reached, marked as provisional. *(Done differently in the end: the flagpole/axe x of every level is read from the course ROM, as in the group's shared evaluation script. The provisional lengths underestimated 17 levels and inflated progress.)*

**0.5 Budget check (important when training from scratch).** The course's `pretrained.pt` needed about 1M steps to clear just 1-1 and 1-2. From scratch, 1M steps spread over 5–15 levels is only about 70k–200k steps per level.

- Expect few level completions. **Normalized progress** (how far Mario gets) will be the main signal.
- Agree on one budget with the group. If compute allows, 2M for all multi-level runs is safer.
- Whatever the budget, **runs that are compared with each other must have the same budget.**

**0.6 Reference policies (cheap, no training; `python ml_eval.py --reference random|scripted`).** Evaluate these on all 29 non-maze levels:

- **Random policy:** the floor that every trained model must beat.
- **Scripted "hold right + jump"** (optional): shows how far naive running gets on each level, and therefore which levels actually need skill.

---

### Phase 1: Type specialists (parallel)

| Model | Train levels | Validation | Test (own type) |
|---|---|---|---|
| **S-Run** | 1-1, 1-2, 2-1, 3-2, 5-1, 5-2, 6-2 (7) | 3-1, 8-1 | Unseen: 4-2, 7-1, 8-3. Novel enemy: 4-1, 6-1, 8-2 |
| **S-Ath** | 1-3, 2-3, 3-3, 6-3 (4) | — | Unseen: 4-3. Remake: 5-3, 7-3 |
| **S-Castle** | 1-4, 2-4, 6-4 (3) | — | Unseen: 3-4. Remake: 5-4 |

- **Runs:** 3 specialists × 3 seeds × HL-Gauss = **9 runs**. Use the same budget and hyperparameters as Member 1, so the only change is *which levels are trained on*.
- **Recommended extra:** S-Run with the **baseline** loss × 3 seeds (+3). This gives the middle point of the "HL-Gauss gap vs. number of levels" curve (H5).

**Why this granularity?**

- Finer groups (e.g. day vs. night) would leave 1–2 training levels per group, which is single-level training again.
- Coarser groups (everything at once) come later. Starting coarse would not show *which* skill transfers.
- Three groups is enough to separate moving forward, stopping and waiting, and dodging, at a compute cost similar to Member 1's.

**Decision gates:**

| Observation | Meaning | Action |
|---|---|---|
| Train-level progress barely above the random policy | **Learning problem**, not generalization | Check the stall kill, γ, ε and budget; report to the HP / Mario-mods teammates. Still continue. |
| Train high, test low | **Generalization gap** (memorizing layouts) | Expected for small groups. More varied training (Phases 3–4) should help. |
| Test above random *and* above Member 1's single-level model on the same levels | Multi-level training helps | Continue |

"Performs well" does **not** mean clearing every level. It means beating these reference points on the *same* levels.

---

### Phase 2: Transfer and merging

**2a. Transfer matrix (evaluation only, no training).** Evaluate every Phase 1 model, plus the random policy and Member 1's model, on every validation and test level.

|  | Run & Jump val/test | Athletic test | Castle test | Underwater (7-2) |
|---|---|---|---|---|
| Random policy | | | | |
| Member 1 (single level; `m1_hl` / `m1_base`, reproduced) | | | | |
| S-Run | (in-type) | | | |
| S-Ath | | (in-type) | | |
| S-Castle | | | (in-type) | |

Questions this answers:

- Does running and jumping transfer to athletic or castle levels?
- Does anything transfer to swimming? The prediction is no.
- Which type is most isolated?

**2b. One merged model (optional, if compute allows).**

- Train **S-Run+Ath** (11 levels), 3 seeds.
- Compare it with S-Run and S-Ath on each type's own test levels:
  - Merged ≥ both specialists: merging is safe.
  - Merged clearly worse on one type: **interference**. Before Phase 4, consider a larger buffer or a longer budget.
- *Why this pair?* They share outdoor visuals but need opposite behaviors (always run vs. sometimes stop). If interference happens anywhere, it will happen here.

---

### Phase 3: Era models (early vs. late worlds)

**The question:** if a model fails on late-world levels, is that because those levels are a *new type*, or because later worlds are *harder* and need later-world experience? In the earlier version of this plan almost all training was in Worlds 1–3 and most tests were in Worlds 4–8, so the two explanations could not be told apart. Two models with the **same mix of level types** but from **different eras** separate them.

| Model | Run & Jump | Athletic | Castle | Total |
|---|---|---|---|---|
| **E-Early** | 1-1, 2-1, 3-2 (2 day, 1 night) | 1-3 | 2-4 | 5 |
| **E-Late** | 5-1, 5-2, 6-2 (2 day, 1 night) | 6-3 | 6-4 | 5 |

- **Runs:** 2 models × 3 seeds × HL-Gauss = **6 runs**, same budget as Phase 1.
- **Why these exact levels?**
  - Both models get the same number of levels and the same type mix: 3 Run & Jump (2 day, 1 night), 1 athletic and 1 castle. The only difference is the era.
  - E-Early uses castle 2-4 rather than 1-4, because E-Late's castle 6-4 is a remake of 1-4. Using 1-4 would give both models the same castle layout.
  - Neither model includes underwater. Only one era has a non-remake underwater level, so it can't be matched.
- **Independent of Phase 1.** If the cluster allows, launch Phase 3 together with Phase 1.

**Evaluation: the era matrix.** Use only test levels that are unseen layouts for *both* models:

|  | Early test (3-4, 4-1, 4-2, 4-3) | Late test (6-1, 7-1, 7-3, 8-2, 8-3) |
|---|---|---|
| **E-Early** | same era | early → late |
| **E-Late** | late → early | same era |

- 5-3 and 5-4 are reported separately. They are remakes of E-Early's 1-3 and 2-4, so they ask whether *knowing the layout* (E-Early) beats *knowing late-world difficulty* (E-Late).
- 7-2 (underwater) is left out because neither model swims.

**How to read the era matrix:**

| Result | Meaning | Implication |
|---|---|---|
| E-Late clearly beats E-Early on late tests | Later worlds need later-world training data | The generalist must include late levels (it does). Report this as an era effect. |
| Both models are poor on late tests | Late levels are simply harder; more data from the same era doesn't fix it | Problem for the HP / Mario-mods teammates (budget, γ, reward), not the split |
| E-Late is as good as or better than E-Early on early tests too | Training on harder levels transfers "downwards" | Argument for weighting late levels more in the generalist |
| No clear difference | Era doesn't matter much; level *type* is what matters | Phase 1 type grouping is the right lens |

---

### Phase 4: Generalist

| Model | Train | Loss | Seeds | Steps |
|---|---|---|---|---|
| **G-HL** | All 15 train levels | HL-Gauss | 3 | Same budget as above |
| **G-Base** | All 15 train levels | SmoothL1 (baseline) | 3 | Same budget as above |
| G-HL-long (recommended) | All 15 train levels | HL-Gauss | 1–3 | 2–3× budget |

- **Same budget** for G-HL and G-Base, so the comparison is fair. This is a course requirement.
- **Why the long run?** From scratch, 15 levels split the budget very thin. If the generalist underperforms, the long run tells whether the cause is *too little data per level* or *interference between levels*. It also connects to the paper's scaling story.
- **Evaluate on** all validation and test levels, all train levels (for the generalization gap), and `verify.py`.

---

### Phase 5: Hand-off to the rest of the group

Pass on the multi-level env and evaluation scripts, the split, all checkpoints, the filled-in tables (Section 7), and observations such as:

| Teammate task | What this work gives them |
|---|---|
| **Mario-specific modifications** | Which types and eras fail, and why. For example, if athletic or castle levels fail because of the stall kill or the short γ horizon: a longer stall timeout, rewards for surviving near hazards. Each change must follow "we changed X because we observed Y". |
| **Hyperparameter search** | *Member 1 is already running a sweep in the single-start setting (from 1-1, `one_stage: false`), and we adopt its result. Caveat: values tuned there may not be optimal for one-level episodes over many levels. If our runs look unstable (e.g. high clip fractions, collapsing Q), a small check of the top 1–2 settings on the generalist is worth it.* For any further search: do it on the **generalist** setting using **validation levels only**. Candidates: replay buffer size (30k is only about 2k transitions per level for 15 levels), γ (0.9 is a horizon of about 10 decisions, short for "wait, then go"), the ε schedule, the budget, and the HL-Gauss range, bins and σ. The paper flags σ/bin width as the key HL-Gauss hyperparameter (Fig. 11 sweeps 0.25–2.0; default 0.75). |
| **Ablations** | The paper's key component, HL-Gauss vs. regression, plus σ → 0 (close to Two-Hot, which tests whether the Gaussian smoothing matters). Run them on the generalist, where the paper predicts the largest effect. |

---

## 5. Evaluation protocol (the same for every model)

- **When:** every 50k training steps on train, validation and test levels. Test levels are used **for learning-curve plots only**.
- **Reported checkpoint: the final one** (fixed budget). This is fair across all models, including S-Ath and S-Castle, which have no validation level of their own, and it avoids selecting checkpoints on test levels.
- **Test discipline:** no setting, checkpoint or hyperparameter is chosen by looking at test numbers.
- **Per-level metrics:**
  - `completed` (0/1)
  - `max_x` (raw, the course metric)
  - normalized progress = `max_x / level_end_x`, capped at 1
- **Aggregation:** completion rate and mean normalized progress per test category (unseen / novel enemy / remake), per type and per era. Raw x isn't comparable across levels of different lengths, which is why progress is normalized.
- **Seeds:** at least 3 per configuration (course requirement). Report mean ± std, and plot individual seeds faintly behind the mean.
- **Mazes:** excluded. If shown at all, put them in an appendix with a caveat.

---

## 6. Hypotheses (write them down *before* seeing results)

| # | Hypothesis | Evidence | Report section |
|---|---|---|---|
| H1 | Type specialists beat Member 1's single-level model on unseen levels of their type | Phase 1 vs. Member 1, same levels | Results vs. baseline |
| H2 | Run & Jump transfers partly to underground (4-2), weakly to athletic and castle, and not at all to underwater | Transfer matrix | Design variations / limitations |
| H3 | Era matters: E-Early drops more going early → late than E-Late drops going late → early | Era matrix | Results / limitations |
| H4 | The generalist matches or beats specialists and era models on their own test levels (positive transfer). Athletic may suffer interference. | Phase 4 vs. Phases 1 and 3 | Results |
| **H5** | **The HL-Gauss − baseline gap grows with the number and diversity of training levels: 1 (Member 1) → 7 (S-Run) → 15 (generalist)** | Gap per setting (needs S-Run baseline) | **Claims vs. reality** (paper: 1.8–2.1× multi-task; diversity matters, App. D.4) |
| H6 | Difficulty order: remake < unseen < novel enemy. Run & Jump easiest; Athletic and Castle harder. | Test categories | Results / limitations |

For H5, compare on the **same levels** where possible (the Run & Jump test levels). Different types differ in difficulty, so comparing "3 castle levels" with "7 overworld levels" mixes level count with difficulty.

---

## 7. Result tables to fill

**Table A: main results** (test levels, final checkpoint, mean ± std over 3 seeds)

| Model | # train levels | Unseen: completion / progress | Novel enemy: completion / progress | Remake: completion / progress | Train levels: progress (gap) |
|---|---|---|---|---|---|
| Random policy | 0 | | | | |
| `m1_hl` (Member 1 HL-Gauss, reproduced) | 1 | | | | |
| S-Run / S-Ath / S-Castle | 7 / 4 / 3 | (own type only) | | | |
| S-Run+Ath (opt.) | 11 | | | | |
| E-Early / E-Late | 5 / 5 | | | | |
| G-Base | 15 | | | | |
| G-HL | 15 | | | | |
| G-HL-long | 15 | | | | |

**Table B: type-transfer matrix** (Phase 2a)

**Table C: era matrix** (Phase 3)

**Table D: HL-Gauss advantage vs. training diversity (H5)**

| Setting | # train levels | Baseline | HL-Gauss | Gap (HL − Base) |
|---|---|---|---|---|
| Single level (Member 1) | 1 | | | |
| S-Run | 7 | | | |
| Generalist | 15 | | | |

**Figures:**

- Learning curves (test progress vs. steps) for G-HL vs. G-Base
- Per-level bar chart for the final models
- Heatmaps of the type-transfer and era matrices

---

## 8. Compute plan

| Tier | Runs | Count |
|---|---|---|
| **Must** | S-Run, S-Ath, S-Castle × 3 seeds (HL-Gauss) | 9 |
| **Must** | E-Early, E-Late × 3 seeds (HL-Gauss) | 6 |
| **Must** | G-HL, G-Base × 3 seeds | 6 |
| Should | S-Run baseline × 3 seeds (middle point of H5) | 3 |
| Should | G-HL-long × 1–3 seeds | 1–3 |
| Could | S-Run+Ath × 3 seeds | 3 |

**Suggested order** (Member 1 ran 6 jobs overnight):

- **Day 0:** Phase 0 (code reading, env and evaluation scripts, sanity checks, reference policies, budget agreed)
- **Night 1:** Phase 1 (9 runs), plus Phase 3 (6 runs) if the cluster allows 15 jobs at once
- **Day 2:** transfer and era matrices, check the gates, adjust sampling or buffer if needed
- **Night 2:** Phase 3 (if not run yet) and/or Phase 4 (6 runs), plus Should/Could runs
- **Day 3:** final evaluation, tables and figures, hand-off

---

## 9. Pitfalls to watch for

- **From-scratch exploration.** ε must start at 1.0. Castles and athletic levels kill a random agent almost immediately, so learning there may be slow. Step-balanced sampling at least guarantees those levels get their share of steps.
- **Thin budget per level.** Expect partial progress rather than completions; see Phase 0.5.
- **Step imbalance across levels.** Use step-balanced sampling and log steps per level.
- **Replay buffer too small.** A 30k buffer holds about 2k transitions per level with 15 levels. Watch for *forgetting*: train-level performance dropping during training. If you see it, increasing the buffer (e.g. 100k–200k; frames are uint8 and deduplicated on the GPU) is a justified variation.
- **HL-Gauss support range.** Returns outside `[v_min, v_max]` are silently clipped and handicap HL-Gauss against the baseline (Phase 0.4).
- **Stall kill vs. waiting.** It could make athletic and castle levels unlearnable (Phase 0.4).
- **γ = 0.9 horizon.** Fine for reactive jumping, short for "wait, then go". This is for the HP search, not something to change in the main runs.
- **Some "athletic" levels are bridges.** 2-3 and 7-3 play more like overworld running with flying fish than like lift platforming.
- **Visual shift.** Observations are grayscale, and night, underground and castle levels look very different to the CNN. That is why night levels appear in training for both eras.
- **Never tune on test levels.**

---

## 10. Checklist when Member 1's code arrives

- [x] Read Member 1's code; settings table (0.1) filled in; from scratch and ε start 1.0 enforced in code
- [x] Member 1 reran baseline and HL-Gauss from scratch (pretrained-vs-scratch inconsistency settled)
- [x] Multi-level training (`ml_train.py`), per-level evaluation (`ml_eval.py`), split and experiments (`ml_levels.py`), summaries (`ml_summarize.py`), Slurm launcher and smoke test
- [x] Hyperparameters from Member 1's sweep (`hlgauss_exp2`: 51 bins, [-70, 620], σ ratio 1.5, lr 1e-4, ε decay 0.99999) in `config/multilevel/hparams.yaml`
- [x] First round: all 30 "must" runs with the PDF version of HL-Gauss, plus random and scripted reference policies
- [x] Hyperparameters for the CDF version confirmed by the team (`use_cdf: true`, sigma_ratio 1.0), `status: final`
- [x] Rerun the 21 HL-Gauss runs with CDF targets, plus `gen_hl_long` (3M steps); PDF vs CDF compared (about the same)
- [ ] Agree on the split and the budget with the whole group
- [x] Smoke test and timing (run on the Runpod pod; about 90 steps/s per run with 10 runs sharing one A100)
- [x] Sanity checks: determinism (the first 1M steps of `gen_hl_long` match `gen_hl` exactly), clip fractions 0, progress normalized by the ROM flagpole/axe positions (shared group metric)
- [x] Reference policies (random, scripted) on all 29 non-maze levels
- [x] Launch all phases (on Runpod, not Slurm)
