# SSBM Ganondorf AI — Build Log & Architecture Notes

An engineering log documenting how I built a *Super Smash Bros. Melee* Ganondorf agent from scratch on my laptop. Covering data ingestion, architecture iterations, live-inference bugs, reinforcement learning, and remaining improvements.

---

## Project Goal & Constraints

- **Target Character:** Ganondorf (originally opponent-agnostic, later expanded with `opp_char_id`, `self_char_id`, and multi-character pretraining).
- **Stage Scope:** Five tournament stages (`Battlefield`, `Final Destination`, `Yoshi's Story`, `Dream Land 64`, `Pokémon Stadium`), mapped to canonical IDs `0..4` across `.slp` external IDs (`peppi-py`) and `libmelee` internal IDs.
- **Hardware:** Windows 11 laptop, 12-core CPU, 14.9 GB RAM, no discrete GPU.
- **Disk Budget:** `< 10 GB` total. Raw `.slp` replays from `erickfm/slippi-public-dataset-v3.7` on Hugging Face are downloaded in 50-file batches, parsed into compact `float16`/`int16`/`int8` `.pt` shards, and immediately deleted along with their cache entries.
- **Evaluation Discipline:** A deterministic 10% validation split (`264` Ganondorf replays) was locked before any training began and excluded from all training and pretraining runs, paired with multi-match live Dolphin benchmarks.

---

## Chronological Build Log

### 1. v1 MLP Baseline & Streaming Ingestion Pipeline
*Commit: `3bb0cdb`*

- **Implementation:**
  - `src/manifest.py`: Listed `2,784` Ganondorf `.slp` files on Hugging Face, filtered out `143` non-whitelisted stage tags, shuffled deterministically (`seed=42`), and locked a 90/10 split (`2,377` train / `264` val).
  - `src/ingest.py`: Built a download-parse-delete pipeline with `peppi-py` enforcing 2-player singles, whitelisted stages, `>= 1,800` frames, finite values, dual-perspective extraction on dittos, and strict frame alignment (`post[t] -> pre[t + 1]`) to avoid future leakage.
  - `src/encoding.py`: Encoded 25 continuous/binary features plus embeddings for `self_action` (`Embedding(400, 32)`), `opp_action` (`Embedding(342, 16)`, clamping character-specific specials into bucket `341`), and `stage_idx` (`Embedding(5, 4)`), totaling `77` dims/frame. Action targets used a 17-class main stick (neutral + 2 rings × 8 directions), 5-class C-stick, and 5 independent binary buttons (`[A, B, Jump, Z, Shield]` with `trigger > 0.3`).
  - `src/model.py`: Structured as a modular `FrameEncoder -> Trunk -> ControllerHead` pipeline so temporal backbones could be swapped cleanly. Initial trunk was an `MLPTrunk` concatenating `K = 8` frames (`616 -> 512 -> 512 -> 256`).
- **Issues & Fixes:**
  - **Rust `PanicException` in `peppi-py`:** Corrupted `.slp` files raised PyO3 `PanicException` (`OutOfSpec`), which inherits from `BaseException` rather than `Exception` and killed the ingestion loop. Handled by catching `BaseException` while re-raising `KeyboardInterrupt` and `SystemExit`.
  - **Slippi `v2.0.1` missing velocity/invulnerability fields:** Older replays omitted explicit velocity arrays; added finite-difference fallbacks and safe field accessors.
- **Verification:** Passed a 10-replay smoke test (zero NaNs, stage filtering verified, temporary files cleaned) and a single-replay overfit check (`main_acc_non_neutral` and `button_macro_f1 > 0.85`).

---

### 2. v1 GRU Upgrade & 48-Batch Incremental Training
*Commits: `054fe85`..`0d37256`*

- Replaced `MLPTrunk` with a 2-layer `GRUTrunk(input_dim=77, hidden_dim=256)` over 64-frame replay-boundary-safe windows (`MeleeSequenceStore`).
- Ran 48 incremental ingest-and-train batches across all `2,377` training replays (`20,055,285` train frames, `2,269,824` val frames), training 300 steps per batch (`AdamW`, constant `lr=3e-4`) across accumulated shards.
- **Result:** Reached `val_loss = 1.3353` (`checkpoints/best_v1_incremental.pt`).
- **Limitations:**
  - Standard Windows Slippi Netplay Dolphin ran locked at `1.0x` speed, making per-batch live evaluation too slow.
  - Training only 300 steps per batch with a constant `3e-4` learning rate left validation loss under-converged.

---

### 3. Breaking the 1.0x Emulation Speed Cap (WSL2 ExiAI Dolphin)
*Commit: `f590f7f`*

- **Bottleneck:** Standard Windows Slippi Netplay Dolphin hard-caps emulation at `1.0x` real time even with `EmulationSpeed=0.0`, `VSync=False`, and `GFXBackend=Null` due to netplay frame-pacing overrides.
- **Solution:** Installed `vladfi1/dolphin` (`4.0.0-mainline-beta.14.1-ExiAI`, `Slippi_Netplay_Mainline_ExiAI_NoLeak-x86_64.AppImage`) inside WSL2 Ubuntu with a dedicated Python environment (`torch`, `melee 0.49.0`, `numpy`, `pyyaml`) pointing at the Melee `.ciso`.
- **`melee 0.49.0` Compatibility Fixes:**
  - `Console.stop()` deadlocked during teardown → added `_safe_stop_console()`.
  - `PlayerState.x`/`.y` moved to `position.x`/`position.y` → added `get_player_xy()`.
  - `MenuHelper` changed to an instance method → wrapped in `_call_menu_helper()`.
  - CSS `autostart` race condition launched matches at Lv.1 before CPU level incremented → added `_opp_css_ready()` gating before pressing Start.
- **Result:** Headless throughput increased from `1.0x` to `~9–14x` single-worker speed (`~10x` aggregate across 4 parallel RL workers), making multi-match evaluation and online RL viable on CPU.

---

### 4. Phase A — Live Inference Fixes & Cosine LR Baseline
*Commits: `30b3206`, `41785ff`*

Before modifying the dataset schema, I fixed live-inference edge cases and established a clean v1 baseline:
- **Countdown Gating (`frame >= 0`):** Countdown frames (`frame < 0`) were stripped at ingest, so feeding them live corrupted the GRU hidden state before gameplay began. Gated `agent.step()` on `gamestate.frame >= 0`.
- **Carried Hidden State vs. Sliding Window:** Added `--gru-window-mode` (64-frame window from `hx=None`) to test whether long-horizon hidden-state drift degraded live play.
- **Deterministic Button Thresholding:** Replaced 60 FPS `torch.bernoulli` sampling with fixed thresholds (`0.50` for A/B/Jump/Z, `0.65` for Shield) to reduce button chatter.
- **Full-Shard Cosine Training (`--full-train`):** Trained 5 full epochs over all 20M frames with 5% linear warmup and cosine decay (`3e-4 -> 3e-5`).
  - `val_loss` improved from `1.3353 -> 1.2462` (`main_acc_all=68.2%`, `main_acc_nn=59.2%`, `btn_f1=0.5490`, `checkpoints/best_v1_cosine.pt`).
- **5-Match Lv.3 Marth Benchmark (`state/phase_a_benchmark.json`):**
  - Carried hidden state: `0.0–4.0` stocks, `8.4` dmg dealt vs. `144.5` taken (`0.06x`), `0.60` SDs, `0.15` AD/min.
  - 64-frame sliding window: `0.0–4.0` stocks, `0.0` dmg dealt vs. `203.3` taken, `1.80` SDs, `0.00` AD/min.
- **Takeaway:** Deterministic `>= 0.50` thresholding suppressed attacks whenever probability mass spread across 3–4 adjacent frames (`~25–40%` per frame), producing an overly passive agent.

---

### 5. Phase B — v2 Schema Overhaul, Stateful BPTT & Neutral Fixed-Point Deadlock
*Commits: `29a102f`, `e155b6a`*

To avoid repeated re-ingestion, I bundled the major schema and training upgrades into one v2 pass:
- **Feature & Action Space (`CONT_DIM: 25 -> 28`):**
  - **Digital-only Shield (`TRIGGER_THRESHOLD: 0.3 -> 0.85`):** Filtered out light-press L-cancels so they were no longer labeled as full shields or air-dodges (shield positive rate dropped `17.20% -> 15.81%`).
  - **3 Additional Continuous Features:** `self_action_frame_fast = clip(frame, 0, 15) / 15.0` (for jumpsquat/wavedash/landing timing), `opp_jumps_left`, and `opp_offstage`.
  - **Opponent Character Embedding:** Added `opp_char` (`Embedding(28, 8)`).
  - **37 Symmetric Stick Clusters (`src/clusters.py` -> `state/stick_clusters.json`):** Fitted k-means on 186 replays (neutral + 4 vertical axis centroids + 16 right-half centroids mirrored to 16 left-half centroids) with an exact `MAIN_STICK_MIRROR_MAP`.
  - **Previous-Action Feedback (`prev_action`):** Fed quantized `pre[t]` into `FrameEncoder` with **40% contiguous span dropout** (4–16 frame masked spans during training) to prevent naive input copying.
- **Architecture & Training:**
  - **Autoregressive `ControllerHead`:** Predicts buttons first (`h -> 5`), then concatenates buttons with `h` before predicting `main_stick` (`37`) and `c_stick` (`5`). Teacher-forced during training; conditioned on predicted buttons at inference so stick angles match button presses.
  - **50% On-the-Fly Horizontal Mirroring:** Doubled effective training views (`40M+` frame views) by mirroring X positions/velocities, facing flags, C-stick L/R, and main stick clusters.
  - **Stateful Truncated BPTT (`StatefulSequenceLoader`):** Streamed `B=64` concurrent replays chronologically in 128-frame chunks, detaching `hx` across chunks, zeroing only finished slots, and masking loss on the first `burn_in_frames = 16` frames after resets.
- **Re-Ingest & Training:**
  - Re-ingested all `2,641` replays in `6m 52s` (`20.06M` train + `2.28M` val frames, `1.58 GB` on disk).
  - Trained 6 cosine epochs (`1h 55m`, `checkpoints/best_v2_stateful.pt`): `val_loss` dropped to **`0.6089`**, `main_acc_all=87.3%` (37 classes), `main_acc_nn=82.1%`, `btn_f1=0.8631`.
- **Neutral Fixed-Point Discovery:**
  - Running live eval with Phase A's `temp=0.6` and `btn_thresh=0.50` resulted in **`0.0` damage** (`0.0%` button presses, `0.1%` non-neutral stick). Because `prev_action` looped back into the input, outputting neutral reinforced neutral on the next frame—creating an absorbing fixed point.
  - Switching to unbiased stochastic autoregressive sampling (`sample_buttons=True`, `sample_cstick=True`, `temp=1.0`) broke the deadlock: damage rose `0.0 -> 42.4` (`49.8` and `0.2` stocks with `--mask-prev-action`), though the agent still averaged `2.6–3.0` SDs/match (`8.67` AD/min with `mask_prev`).

---

### 6. Phase C (Part 1) — Multi-Character Pretraining (26 Characters)
*Commits: `b3dc807`, `a23dcb2`*

To build stronger Melee fundamentals (spacing, DI, recovery geometry, edgeguarding) within the disk and RAM constraints:
- Added `self_char_emb = nn.Embedding(28, 8)` to `FrameEncoder` (`output_dim=113`).
- Built `state/pretrain_manifest.json` across all 25 Hugging Face character folders (capped at `200` replays/folder, handling `ICE_CLIMBERS` leader-only and `ZELDA_SHEIK` combined, while excluding all `264` locked Ganondorf validation files): `4,871` files.
- Ingested 98 roster-balanced round-robin 50-file shards in `14m 51s`: `4,279` parsed replays, `4,449` trajectories, **`46,173,936` frames** covering all **26/26** playable characters (`3.31 GB` pretrain + `1.58 GB` Ganondorf = `4.89 GB` total).
- **RAM Mitigation:** Loading all 98 shards at once exceeded 14.9 GB RAM. Implemented shard-group streaming (`max_shards_in_ram=33`), rotating 3 groups per epoch with explicit garbage collection between groups.
- **Result (`checkpoints/pretrain_best.pt`, 3 epochs, `2h 24m`):** Reached `val_loss=0.6280`, `main_acc_all=87.2%`, `main_acc_nn=81.9%`, and **`btn_f1=0.8695`** zero-shot on the Ganondorf validation set—surpassing Phase B's Ganondorf-only `btn_f1` (`0.8631`).

---

### 7. Repository Cleanup & Offline Training Dashboard
*Commits: `23987b4`, `a303f58`, `b4cf63d`, `ec3a099`, `0b9448e`, `554c7c3`*

- Removed legacy pre-`3bb0cdb` files and added `visualize.py` -> `dashboard.html` to track BC validation metrics, CPU benchmarks, and RL league progression offline using minimal SVG charts.

---

### 8. Live-vs-Ingest Parity Audit (Critical Bug Fixes)
*Commit: `f525710`*

Despite `87.3%` stick accuracy and `0.87` button F1 offline, live gameplay still averaged `~42–50` damage and `~3` SDs/match. To isolate train/inference drift, I logged the exact `cont` tensors and sent controller inputs during a live Dolphin match, saved its `.slp` replay, ran `ingest.py` on that replay, and diffed every feature frame-by-frame. Two bugs surfaced immediately:

1. **Double-Flush EXI Input Queue Backlog:**
   - Both Windows `melee 0.40.1` and WSL2 `melee 0.49.0` automatically flush registered controllers inside `console.step()`.
   - Calling `controller.flush()` manually in `eval_live.py` wrote **2 `FLUSH` packets per frame** into Dolphin's EXI FIFO pipe, accumulating seconds of input lag where only **39.8%** of sent frames aligned with `.slp pre[f+1]`.
   - **Fix:** Removed manual `controller.flush()` calls during gameplay and enabled `blocking_input=True`. Exact controller parity (`sent[f] == slp pre[f+1]` and `prev_action[f] == slp pre[f]`) rose from `39.8%` to **`100.00%` across all 9,507 frames**.
2. **`action_frame` Off-By-One:**
   - `libmelee` reported `action_frame` 1-indexed while `peppi-py` `state_age` was 0-indexed (all other continuous and categorical features matched to `0.0000`).
   - **Fix:** Subtracted `1.0` (`max(0.0, action_frame - 1.0)`) in `encode_libmelee_frame` (later refined to exact per-action parity in v3).

**Immediate Impact (no retraining on `best_v2_stateful.pt`):** Damage ratio doubled (`0.71x -> 1.42x`, `51.4 / 36.3`) and air-dodges/min halved (`1.46 -> 0.71`), though offstage SDs (`2.6`/match) persisted. Replay inspection traced remaining SDs to missed offstage Up-B angles, ledge drops, and stray midair air-dodges from independent binary Bernoulli flips.

---

### 9. Phase C (Part 2) — Ganondorf Fine-Tuning
*Commits: `b8d1eee`, `9c65e8f`*

Before fine-tuning `pretrain_best.pt` on Ganondorf shards, I added 4 zero-re-ingest improvements (reusing 23/25 pretrained weight tensors):
1. **11-Class Categorical Button-Combo Head:** Replaced 5 independent binary BCE outputs with a softmax over the 11 valid button combinations (`NONE, A, B, Jump, Z, Shield, Jump+Shield, A+Shield, A+Jump, B+Shield, Jump+Z`, covering `99.87%` of Ganondorf frames), eliminating invalid combinations and independent Shield coin-flips.
2. **Critical-Frame Loss Weighting:** Upweighted loss by `4x` when `self_offstage == 1` and `2x` on button-onset frames (capped at `6x`) so recovery and attack timing weren't drowned out by center-stage frames.
3. **Anti-SD Gaussian Input Noise:** Added `std = 0.015` Gaussian noise to continuous positions and velocities (`[0, 1, 6, 7, 8, 14, 15, 20, 21]`) during training to improve robustness to slight state drift.
4. **Human SD Loss Masking:** Masked loss on the 120 frames preceding low-percent (`< 45%`), no-recent-damage stock drops so the policy stopped imitating human self-destructs.

- **Training (`checkpoints/best_phase_c_ft.pt`, 4 epochs, `lr=1e-4 -> 1e-5`):** `val_loss=0.8823` (11-class CE scale), `main_acc_all=87.3%`, `main_acc_nn=82.0%`, `btn_f1=0.8588`.
- **Live Benchmarks (`state/phase_c_benchmark.json`, 5 matches each):**
  - **vs. Lv.3 Marth:** **`40%` win rate** (`4–2` and `4–1` wins, including a 0-SD win on Final Destination), `2.80–3.00` stocks, `373.5 / 144.1` damage (`2.59x`, peak `612`), `2.20` SDs, `8.71` AD/min.
  - **vs. Lv.7 Marth:** `0%` win rate, `0.60–4.00` stocks (took stocks in 3/5 matches), `119.4 / 230.0` damage (peak `209`), `2.60` SDs, `6.35` AD/min.

---

### 10. Phase 1 RL — Recurrent PPO Curriculum (100 Updates)
*Commit: `a25a820`*

With a functional BC prior that still suffered from covariate shift (`~2.2` SDs/match), I moved to online **Recurrent PPO** initialized from `checkpoints/best_phase_c_ft.pt`:
- **Architecture (`src/rl_model.py`):**
  - Wrapped `MeleeBCModel` in `MeleeActorCritic` with a zero-initialized `ValueHead` MLP so initial critic predictions started near zero without destabilizing the trunk.
  - Computed exact joint autoregressive log-prob/entropy (`log P(btn) + log P(main | btn) + log P(cstick | btn)`) and exact analytical KL divergence against a frozen copy of the BC checkpoint (`kl_coef = 0.04`) to preserve human Melee fundamentals.
- **Rollout Environment & Reward Shaping (`src/rl_env.py`):**
  - 4 parallel WSL2 ExiAI Dolphin workers (`torch.set_num_threads(1)` per worker, `~2.6x` each, `~10x` aggregate, ~4 minutes per 8-match update).
  - Dense reward: `+1.0` stock taken, `-1.0` stock lost, `-1.5` extra SD penalty (stock lost with no damage taken in the prior 180 frames, `-2.5` total), `+0.008` / `-0.006` per % damage dealt/taken, `+0.5` / `-0.25` win/loss, `-0.0002`/frame anti-stall penalty after 300 damage-free frames.
  - GAE (`gamma = 0.997`, `lambda = 0.95`), chunked into 128-frame sequences storing both `hx_init` and `ref_hx_init` for exact recurrent replay.
- **Stability Measures (`src/rl_train.py`):**
  - Kept `ac.actor.eval()` during PPO updates (with `requires_grad=True`) so span dropout and trunk dropout would not corrupt importance-sampling ratios (`max|new_logp - old_logp| = 6.39e-5`, `bc_kl_init = 0.0`).
  - Ran a 2-update critic-only warmup (`value_only=True`) before unfreezing actor gradients.
  - Auto-curriculum stepped CPU level `Lv.3 -> 5 -> 7 -> 9` once rolling win rate reached `>= 65%` with `<= 1.0` avg SDs.
- **Progression (`state/rl_metrics.csv`, 100 updates, `10.09M` frames, `800` matches):**
  - Update 1 (VF Warmup, Lv.3): `rew=-2.75`, `win=0%`, `st=1.50–3.88`, `dmg=254/105`, `sd=2.75`, `ad/m=8.8`.
  - Update 31 (Graduated Lv.3 → Lv.5): `rew=+5.12`, `win=87.5%`, `st=3.75–1.88`, `dmg=522/156`, `sd=0.62`, `ad/m=0.4`.
  - Updates 91–92 (Graduated Lv.5 → Lv.7): Back-to-back `75.0%` win rates (`3.75–2.38` and `3.50–2.88`, `0.62–0.75` SDs, `0.0` AD/min).
  - Updates 93–100 (Lv.7): Reached `62.5%` twice (`Upd 95–96`: `3.62–2.50`, `538/452` dmg, `0.88` SDs) and `50.0%` across four other updates (`bc_kl=0.084`).
- **5-Match Benchmarks of `checkpoints/rl_best.pt` (`state/rl_benchmark.json`):**
  - **vs. Lv.3 Marth:** **`100%` (5–0)**, `4.00–0.80` stocks (three 4-stocks), `545.9 / 89.3` dmg (`6.11x`), `0.40` SDs, `0.00` AD/min.
  - **vs. Lv.7 Marth:** **`80%` (4–1)**, `3.80–3.00` stocks, `552.2 / 378.3` dmg (`1.46x`), `1.80` SDs, `0.00` AD/min.
  - **vs. Lv.9 Marth:** **`100%` (5–0)**, `4.00–2.80` stocks, `595.2 / 437.5` dmg (`1.36x`, peak `656`), `1.20` SDs, `0.00` AD/min.

---

### 11. Early League RL Attempts & Reward-Hacking Post-Mortem
*Commits: `34a402e`, `2a406bf`*

- **Attempt 1 (aborted at Update 97):** Added `altf4/SmashBot` Fox (shimmed in `src/smashbot_adapter.py` for `melee 0.49.0`), PFSP self-play, rotated Lv.9 CPUs, and a `+0.20` hit-induced offstage recovery bonus (`--kl-coef 0.025`). Live video review exposed four issues:
  1. **Recovery-Bonus Reward Hacking:** Taking a 10% tap near ledge cost `-0.06`, while dipping offstage and grabbing ledge paid `+0.20` (`+0.14` net profit). Recoveries doubled (`4.7 -> 10.6`/match), damage dealt collapsed (`595 -> 230`), and the bot repeatedly *Wizard's Foot*-ed off the ledge to farm recoveries and exploit SmashBot's scripted edgeguarding while losing to Lv.9 CPUs.
  2. **Windows `online_delay=2` Mismatch:** Windows `libmelee` defaulted to 2 frames of netplay delay vs. `0f` in WSL2 training; fixed in `2a406bf` (`online_delay=0`).
  3. **Wavedash Suppression:** Driving all air-dodges to `0.0`/min also eliminated onstage wavedashing and wavelanding (`EscapeAir`).
  4. **Unflagged Low-% SDs:** Bottom-blastzone deaths at `31%–60%` after minor stray hits bypassed the 180-frame no-damage SD timer.
- **Attempts 2 & 3 (abandoned at Update 87):** Starting cold from `best_phase_c_ft.pt` against all 4 strong opponents caused entropy collapse (`0.82 -> 0.27`) and passive self-play timeouts. Warm-starting from `rl_best.pt` with higher entropy (`0.008`) and stronger anti-stall restored active play (`50–100%` SP, `50%` SmashBot, `50%` Lv.9 CPU) but plateaued for ~50 updates (`rew ~ -5`, `sd ~ 1.8–2.5`, `0%` vs. `slippi-ai`). This motivated the v3 observation, capacity, and staged-curriculum overhaul.

---

### 12. v3 Architecture, Exact `action_frame` Parity & Staged 4-Way League RL
*Commits: `ec37765`, `f5b1520`, `cc4dd26`, `17d59bf`, `bfccbef`*

- **Observation & Capacity Upgrade (`CONT_DIM: 28 -> 38`, `proj_dim = 10`, `hidden_dim: 256 -> 384`, `1.66M` params):**
  - Added 10 zero-NaN features available across all `.slp` v2.0.1/v3.x replays: `self_ledge_dx/dy`, `opp_ledge_dx/dy`, `self_bottom_bz_margin`, `dist_to_opp`, masked `self_hitstun` / `opp_hitstun` (`misc_as` on states `75..91` and `181`), and `self_on_plat` / `opp_on_plat` (`on_ground & y > 3.0`).
  - Added a **zero-initialized residual projectile encoder** (`Linear(10, 32) -> LayerNorm -> GELU -> Linear(32, D)`) tracking the 2 nearest active non-self projectiles live (`encode_libmelee_projectiles`), preserving exact `0.0` initial KL shift at BC-to-RL handoff while letting PPO learn projectile responses online.
- **Exact `action_frame` Parity Fix (`src/encoding.py`):**
  - Parity diffing against an 8,108-frame Falco match showed `libmelee`'s `__fixframeindexing()` adds `+1` only to actions flagged `zeroindex == True` in `melee/actiondata.csv`, not globally. Inverting `zero_indices` per `(character, action)` and applying `floor(state_age)` reduced max error across all 38 features to **`0.000974`** (`float16` precision limit) with **`0 / 8,108`** categorical mismatches.
- **v3 Re-Ingest & Behavioral Cloning (`5.58 GB` total shards):**
  - Re-ingested `20.06M` Ganondorf train + `2.28M` locked val + `35.17M` multi-character pretrain frames (150 replays/folder across 25 folders).
  - **v3 Pretrain (`checkpoints/v3_pretrain_best.pt`, 2 epochs):** `val_loss=0.9440`, `main_acc_all=87.00%`, `main_acc_nn=81.67%`, `btn_f1=86.47%`.
  - **v3 Ganondorf FT (`checkpoints/v3_bc_best.pt`, 4 epochs):** **`val_loss=0.8619`** (`-0.0204` vs. Phase C), `main_acc_all=87.23%`, `main_acc_nn=81.94%`, **`btn_f1=86.82%`** (`+0.94%` vs. Phase C).
  - **Pure-BC 5-Match Benchmarks (`state/v3_bc_benchmark.json`):**
    - **vs. Lv.3 Marth:** `20%` win (including `4–2`, `557` dmg, `0` SDs on FD), `2.20–3.60` stocks, `325.1 / 100.4` dmg (`3.24x`), `2.20` SDs.
    - **vs. Lv.7 Marth:** `1.20–4.00` stocks (up from `0.60`, peak `3` stocks on FD), `172.7 / 304.8` dmg (up from `119.4`), `1.60` SDs (down from `2.60`).
- **Staged 4-Way League RL (`src/rl_train.py --staged-league`, 559 Updates, `41.42M` frames, `4,472` matches, `0` errors):**
  - Initialized from `checkpoints/v3_bc_best.pt` with Phase 1 `rl_best.pt` seeded into PFSP (`kl_coef=0.04`, `ent_coef=0.006`, `offstage_ad_penalty=0.25`, `stall_penalty=0.0008@180f`, `recovery_bonus=0.0`):
    1. **Stage 1 — Stabilize (`Upd 1–42`):** `4 SP + 2 SmashBot (diff 2) + 2 CPU (Lv.7)` → `rew -6.15 -> -5.23`, `sd 2.70 -> 1.49`.
    2. **Stage 2 — Imitation (`Upd 43–92`):** `2 SP + 2 Slippi-AI (Marth/Falco/Fox) + 2 SmashBot (diff 3) + 2 CPU (Lv.9)` → `rew -3.15`, `sd 1.20`, `SB 40% (2.85st)`, `CPU 40%`, first win vs. Slippi-AI at Update 46.
    3. **Stage 3 — Full League (`Upd 93–150`, `13.12M` frames):** `2 SP + 2 Slippi-AI (Ganon/Fox/Marth/Falco) + 2 SmashBot (diff 4) + 2 CPU (Lv.9)` → Upd 141–150 avg: `rew=-1.80`, `win=43.8%`, `st=2.88–3.20`, `sd=1.05`, `SP 65%`, `SAI 10% (1.65st)`, `SB diff-4 45% (3.10st)`, `Lv.9 CPU 55%`.
    4. **Throughput & Hyperparameter Tuning (`Upd 151–309`, `25.07M` frames):**
       - Vectorized the post-match BC reference pass (`f5b1520`), increasing per-worker speed `1.5x -> 2.3x` (~28–40% faster).
       - Tested a `1/4/2/1` mix with `kl_coef=0.025` (Upd 151–209), which stalled against Slippi-AI (`1.34st`) under ~75% loss rates; restored balanced `2/2/2/2` (`Marth/Falco/Fox` Slippi-AI), `kl_coef=0.04`, `ent_coef=0.004`, and `lr=1.5e-5 / 7.5e-5` (`cc4dd26`).
       - **Upd 290–309 Avg (160 matches):** `win=56.2%` (peak `87.5%`), `st=3.20–2.88`, `dmg=329.5 / 388.7`, `sd=0.96`, `Lv.9 CPU 98% (3.98st)`, `SmashBot diff-4 80% (3.70st)`, `Slippi-AI 8% (1.93st)`, `Self-Play 40%`.
    5. **Re-Anchored Stepping Stone (`Upd 310–409`, `32.06M` frames):**
       - Re-anchored KL reference to `checkpoints/rl_anchor_upd309.pt` (`kl_coef=0.02`, lifting the 90-update `bc_kl=0.085` ceiling), shifted mix to `2 SP / 3 Slippi-AI / 2 SmashBot / 1 Lv.9 CPU`, ran Slippi-AI at temperature `1.15` (`17d59bf`), and flattened project files to repository root (`bfccbef`).
       - **Upd 390–409 Avg (160 matches):** `win=69.4%` (including an 8–0 sweep on Upd 392 and positive avg rewards `+0.66` / `+0.09`), `st=3.53–2.64`, `sd=0.94`, `Lv.9 CPU 100% (4.00st)`, `SmashBot diff-4 98% (3.98st)`, `Slippi-AI @ 1.15: 53% (3.30st)`, `Self-Play 62%`.
       - **Full-Strength `1.0` Slippi-AI Spot Check (Upd 409, Battlefield):** Beat `Marth` (`4–3`, `357` dmg, `0` SD), took `Fox` to last stock (`3–4`, `396` dmg), took 2 stocks off `Falco` (`2–4`, `263` dmg, `0` SD), lost `0–4` to RL Phillip `Ganondorf` (`ganon_d18_ditto.onnx`).
    6. **Full-Strength `1.0` Slippi-AI Run (`Upd 410–559`, `41.42M` frames, `4,472` matches):**
       - Re-anchored to `checkpoints/rl_anchor_upd409.pt` (`kl_coef=0.02`, `ent_coef=0.003`), tightened Slippi-AI (`Marth/Falco/Fox`) from `1.15 -> 1.0` full strength, maintaining `2/3/2/1` mix and `90f` anti-idle penalty.
       - **Upd 540–559 Avg (160 matches):** `win=58.8%` (150-update avg `59.2%`), `rew=-1.29`, `st=3.28–2.52`, `dmg=289 / 348`, `sd=0.62` (all-time low: `0.30` vs. Lv.9 CPU, `0.38` vs. SmashBot, `0.75` vs. Slippi-AI), `0.00` offstage AD/min, `Lv.9 CPU 100%` (**142-win streak**), `SmashBot diff-4 100%` (**68-win streak**; `98%` over all 150 updates), `Full-Strength 1.0 Slippi-AI 23% (2.55st)` (up from `18% / 2.42st`), `Self-Play 50%` (`59%` over all 150 updates).
       - **Peak Update (Upd 506):** Perfect **8–0 sweep (`100%`)** including **3–0 vs. full-strength `1.0` Slippi-AI**, `4.00–1.62` avg stocks, `0.25` SDs, `+1.95` avg reward (`best_score=10.332`).
       - **Diagnostics:** Policy KL distance from Update 409 plateaued at `0.056–0.065` over the final 60 updates, and SmashBot + Lv.9 CPU (3 of 8 match slots) are effectively saturated at `100%`.
  - Saved checkpoints: `checkpoints/rl_league_latest.pt` (Upd 559), `checkpoints/rl_league_best.pt` (Upd 506), `checkpoints/rl_anchor_upd409.pt` (Upd 409 anchor).

---

## Progression Summary

### Early BC → Phase 1 RL Benchmarks (5-Match Marth Sets)

| Stage | Key Change | Win Rate | Avg Stocks | Avg Dmg (Dealt / Taken) | Ratio | Avg SDs | AD/min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase A (Lv.3)** | v1 GRU + cosine + deterministic buttons | `0%` | `0.00–4.00` | `8.4 / 144.5` | `0.06x` | `0.60` | `0.15` |
| **Phase B (Lv.3)** | v2 Stateful BPTT + stochastic sampling | `0%` | `0.00–4.00` | `42.4 / 60.0` | `0.71x` | `2.60` | `1.46` |
| **Phase B Parity Fix (Lv.3)** | Removed double-flush lag + `action_frame` fix | `0%` | `0.00–4.00` | `51.4 / 36.3` | `1.42x` | `2.60` | `0.71` |
| **Phase C FT (Lv.3)** | Multi-char pretrain + 11-combo buttons + weights/noise/SD mask | `40%` | `2.80–3.00` | `373.5 / 144.1` | `2.59x` | `2.20` | `8.71` |
| **v3 BC (Lv.3)** | 38 cont + 384 GRU + exact `action_frame` parity (pure BC) | `20%` | `2.20–3.60` | `325.1 / 100.4` | `3.24x` | `2.20` | `8.79` |
| **v3 BC (Lv.7)** | Same pure-BC checkpoint vs. Lv.7 Marth | `0%` | `1.20–4.00` | `172.7 / 304.8` | `0.57x` | `1.60` | `5.76` |
| **v2 RL (`rl_best.pt`, Lv.3)** | Phase 1 Recurrent PPO (100 updates, 10.09M frames) | `100%` | `4.00–0.80` | `545.9 / 89.3` | `6.11x` | `0.40` | `0.00` |
| **v2 RL (`rl_best.pt`, Lv.7)** | Same checkpoint vs. Lv.7 Marth | `80%` | `3.80–3.00` | `552.2 / 378.3` | `1.46x` | `1.80` | `0.00` |
| **v2 RL (`rl_best.pt`, Lv.9)** | Same checkpoint vs. Lv.9 Marth | `100%` | `4.00–2.80` | `595.2 / 437.5` | `1.36x` | `1.20` | `0.00` |

### Final v3 Staged League Performance (Upd 540–559, 160-Match Rolling Average)

| Opponent | Win Rate | Avg Stocks Taken | Notes |
| :--- | :---: | :---: | :--- |
| **Lv.9 CPUs** *(Marth, Fox, Falco, Falcon, Peach)* | **`100%`** | **`4.00`** | 142-win streak (`0.30` SDs/match) |
| **SmashBot Fox** *(max difficulty 4)* | **`100%`** | **`4.00`** | 68-win streak (`0.38` SDs/match) |
| **Slippi-AI** *(Marth, Falco, Fox @ full strength `1.0`)* | **`23%`** | **`2.55`** | Peak 3–0 sweep on Upd 506 (`0.75` SDs/match) |
| **Self-Play Pool (PFSP)** | **`50%`** | — | `59%` average over Upd 410–559 |
| **Overall League** | **`58.8%`** | **`3.28 – 2.52`** | `0.62` SDs/match, `0.00` offstage AD/min |

---

## Key Technical Lessons

1. **Run a live-vs-ingest parity diff early.** The `libmelee` double-flush bug silently degraded live play across Phases A and B while offline validation loss looked healthy. Diffing one live match's tensors against `peppi-py` isolated the bug immediately.
2. **Do not call `controller.flush()` manually alongside `console.step()`.** Both Windows and WSL2 `libmelee` auto-flush registered controllers inside `step()`.
3. **`prev_action` + deterministic thresholding creates a neutral deadlock.** Autoregressive action feedback under greedy or low-temperature decoding collapses onto neutral (`0.0%` presses). Categorical button combos sampled at temperature `1.0` resolved both passivity and stray air-dodges.
4. **Collapse independent binary buttons into valid combos.** Mapping 5 binary buttons into 11 mutually exclusive combinations prevented impossible presses, curbed midair air-dodge spam, and sharpened PPO credit assignment.
5. **Keep `actor.eval()` during Recurrent PPO updates.** Leaving span dropout or trunk dropout enabled during PPO epochs breaks `new_logp == old_logp` on epoch 1 and corrupts importance-sampling ratios.
6. **Dense recovery bonuses invite reward hacking.** Paying a positive bonus for returning from offstage caused the policy to intentionally take small hits and dip offstage to farm recoveries; surgical offstage-only air-dodge penalties worked cleanly without side effects.

---

## Remaining Improvements

- **League Rebalancing & Harder Opponents:** Lv.9 CPUs and SmashBot are now saturated at `100%` (3 of 8 rollout slots). Reallocating those slots toward `Slippi-AI` (including additional characters and RL checkpoints) plus PFSP self-play would put more gradient signal on high-level neutral and edgeguarding.
- **Value-Function Normalization (PopArt / Running Return Scaling):** Stabilizes critic gradients when opponent strength or league mixtures shift across stages.
- **Human-Like Reaction Delay (`12–15` frames):** Currently runs with `delay = 1` frame. Adding a 200–250 ms observation delay (matching human reaction time and Slippi-AI) encourages anticipation and reads rather than frame-1 reactions.
- **Richer State Features:** Add remaining combat timers (`shieldstun`, `hitlag`, numeric `invulnerability_left`), explicit `ledge_occupied` state, and stage-specific geometry (platform bounds, Randall on Yoshi's Story, Whispy's wind, Pokémon Stadium transformations).
- **Compute, Data & Action Resolution:** Training on a CUDA GPU would allow larger backbones (`hidden_dim=512` GRU or a Transformer), finer stick quantization (~65 clusters or discrete + continuous residual), and higher-Elo / winner-filtered BC replay curation.
- **Evaluation:** Add an automated Elo round-robin ladder across checkpoints and record human-vs-AI sets to identify habits that bots rarely punish.

---

## Running Live Play (1x Speed in Visible Dolphin)

Run commands from the repository root. Swap `--checkpoint` to evaluate different milestones:
- `checkpoints/rl_league_best.pt` — peak v3 Staged League RL model (Upd 506)
- `checkpoints/rl_league_latest.pt` — latest v3 Staged League RL model (Upd 559)
- `checkpoints/v3_bc_best.pt` — pure v3 Behavioral Cloning baseline
- `checkpoints/rl_best.pt` — v2 Phase 1 Curriculum RL model
- `checkpoints/best_phase_c_ft.pt` — v2 Phase C pure BC baseline

### 1. Ganondorf vs. CPU
Adjust `--opponent-char` (`MARTH`, `FOX`, `FALCO`, `CPTFALCON`, `PEACH`, `JIGGLYPUFF`, `GANONDORF`, `LUIGI`, `SAMUS`, `DR_MARIO`, `LINK`, `PIKACHU`, etc. — `SHEIK` cannot be selected as a CPU), `--cpu-level` (`1`–`9`), and `--stage` (`BATTLEFIELD`, `FINAL_DESTINATION`, `YOSHIS_STORY`, `DREAM_LAND_64`, `POKEMON_STADIUM`):

```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type cpu --opponent-char FOX --cpu-level 9 --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
