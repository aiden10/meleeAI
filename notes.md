# SSBM Ganondorf AI — Build Log, Recipe & Future Roadmap

A chronological engineering log of the `melee-bc` project: how we built a *Super Smash Bros. Melee* Ganondorf agent from scratch on a CPU-only laptop under a `<10 GB` disk budget, what broke along the way, what actually moved the needle, and where to take it next.

---

## Project Goal & Constraints

- **Target Character:** Ganondorf (all opponents originally treated generically, later upgraded with `opp_char_id` and multi-character pretraining).
- **Stage Scope:** Top 5 tournament stages only (`Battlefield`, `Final Destination`, `Yoshi's Story`, `Dream Land 64`, `Pokémon Stadium`), mapped to canonical IDs `0..4` across both `.slp` external IDs (`peppi-py`) and `libmelee` internal IDs.
- **Hardware:** Windows 11 laptop, 12-core CPU, 14.9 GB RAM, no CUDA GPU (AMD integrated graphics).
- **Disk Budget:** `< 10 GB` total. Raw `.slp` replays from `erickfm/slippi-public-dataset-v3.7` on Hugging Face are pulled in 50-file batches, parsed directly into compact `float16`/`int16`/`int8` `.pt` shards, and immediately deleted along with their HF cache entries.
- **Evaluation Discipline:** A deterministic 10% validation split (`264` Ganondorf replays) was locked before any training began and excluded from all training/pretraining runs, paired with multi-match live Dolphin benchmarks vs. CPU Marth.

---

## Chronological Recipe & Build Log

### 1. v1 MLP Baseline & Streaming Ingestion Pipeline
*Commits: `3bb0cdb`*

- **What we built:**
  - `src/manifest.py`: Listed `2,784` Ganondorf `.slp` files on Hugging Face, pre-filtered `143` non-whitelisted stage tags, shuffled deterministically (`seed=42`), and locked a 90/10 split (`2,377` train / `264` val).
  - `src/ingest.py`: Download-parse-delete loop using `peppi-py`. Enforced 2-player singles, whitelisted stages, `>= 1800` frames, no NaN/Inf, ditto-match dual-perspective extraction, and strict frame alignment (`post[t] -> pre[t + 1]` to prevent future leakage).
  - `src/encoding.py`: 25 continuous/binary features + `self_action` (`Embedding(400, 32)`), `opp_action` (`Embedding(342, 16)`, clamping character-specific specials into bucket `341`), and `stage_idx` (`Embedding(5, 4)`), totaling `77` dims/frame. Output targets: 17-class main stick (neutral + 2 rings × 8 directions), 5-class C-stick, and 5 independent binary buttons (`[A, B, Jump, Z, Shield]` with `trigger > 0.3`).
  - `src/model.py`: Modular `FrameEncoder -> Trunk -> ControllerHead` so the temporal trunk could be swapped without touching the encoder or heads. Started with `MLPTrunk` concatenating `K = 8` frames (`616 -> 512 -> 512 -> 256`).
- **Struggles & fixes:**
  - **Rust `PanicException` in `peppi-py`:** Corrupted `.slp` files raised a PyO3 `PanicException` (`OutOfSpec("A StructArray must contain at least one field")`), which inherits from `BaseException` rather than `Exception` and crashed the ingest loop. Fixed by catching `BaseException` (re-raising `KeyboardInterrupt`/`SystemExit`).
  - **Slippi `v2.0.1` missing velocity/invuln fields:** Older replays lacked explicit velocity arrays; added finite-difference fallbacks and safe field access.
- **Verification:** Passed 10-replay smoke test (zero NaNs, stage filtering verified, `data/tmp_raw/` cleaned) and single-replay overfit sanity check (`main_acc_non_neutral` and `button_macro_f1 > 0.85`).

---

### 2. v1 GRU Upgrade & 48-Batch Incremental Training
*Commits: `054fe85`..`0d37256`*

- **What we built:**
  - Swapped `MLPTrunk` for a 2-layer `GRUTrunk(input_dim=77, hidden_dim=256)` over 64-frame replay-boundary-safe windows (`MeleeSequenceStore`).
  - Ran the full 48-batch incremental ingest + train loop across all `2,377` train replays (`20,055,285` train frames, `2,269,824` val frames). After each 50-replay batch, trained 300 steps across all accumulated shards (`AdamW`, constant `lr=3e-4`) and evaluated on the locked val set.
- **Result:** Reached `val_loss = 1.3353` (`checkpoints/best_v1_incremental.pt`).
- **Struggles:**
  - Live CPU evaluation in standard Windows Slippi Netplay Dolphin was painfully slow—locked at `1.0x` real time—making per-batch evaluation impractical.
  - Training only 300 steps per batch with a flat `3e-4` learning rate left significant validation loss on the table.

---

### 3. Breaking the 1.0x Dolphin Speed Wall (WSL2 ExiAI Dolphin)
*Commits: `f590f7f`*

- **The Struggle:** Standard Windows Slippi Netplay Dolphin is hard-capped at `1.0x` emulation speed even with `EmulationSpeed=0.0`, `VSync=False`, and `GFXBackend=Null` (because Slippi overrides frame pacing for netplay).
- **The Fix:** Installed `vladfi1/dolphin` (`4.0.0-mainline-beta.14.1-ExiAI`, `Slippi_Netplay_Mainline_ExiAI_NoLeak-x86_64.AppImage`) inside WSL2 Ubuntu (`~/slippi-exiai/squashfs-root/AppRun`) alongside a dedicated venv (`~/melee-bc-venv` with `torch`, `melee 0.49.0`, `numpy`, `pyyaml`) pointing at the Melee `.ciso` on `/mnt/c/...`.
- **`melee 0.49.0` API & Teardown Struggles:**
  - `Console.stop()` deadlocked on process teardown → wrote `_safe_stop_console()` to terminate cleanly.
  - `PlayerState.x` / `.y` attributes were removed in `0.49.0` (moved to `position.x` / `position.y`) → added `get_player_xy()`.
  - `MenuHelper` switched to an instance method → wrapped with `_call_menu_helper()`.
  - CSS `autostart` race condition caused matches to launch against Lv.1 CPU before the CPU level finished incrementing to Lv.3 → added `_opp_css_ready()` verification before pressing Start.
- **Result:** Headless matches jumped from `1.0x` to `~9–14x` single-worker speed (and `~10x` aggregate across 4 parallel RL workers later), unlocking fast multi-match benchmarking and RL.

---

### 4. Phase A — Zero-Re-Ingest Live Fixes & Cosine LR Baseline
*Commits: `30b3206`, `41785ff`*

Before touching the shard schema, we fixed obvious live-inference bugs and established a clean v1 baseline:
- **Countdown Gating (`frame >= 0`):** The 3-2-1-GO countdown frames (`frame < 0`) were stripped during ingest, so feeding them into the GRU live was corrupting hidden state before the match even started. Gated `agent.step()` on `gamestate.frame >= 0`.
- **64-Frame Sliding Window vs. Carried Hidden State:** Added `--gru-window-mode` (running the GRU from `hx=None` over the last 64 frames) to test whether match-long hidden-state drift was hurting live play.
- **Deterministic Button Thresholding:** Replaced 60 FPS `torch.bernoulli` button sampling with deterministic thresholds (`0.50` for A/B/Jump/Z, `0.65` for Shield) to stop random button jitter.
- **Full-Shard Cosine Training (`--full-train`):** Trained 5 full epochs over all 20M frames with 5% linear warmup + cosine decay (`3e-4 -> 3e-5`).
  - `val_loss` dropped from `1.3353 -> 1.2462` (`main_acc_all=68.2%`, `main_acc_nn=59.2%`, `btn_f1=0.5490`, `checkpoints/best_v1_cosine.pt`).
- **5-Match Lv.3 Marth Benchmark (`state/phase_a_benchmark.json`):**
  - Carried hidden: `0.0–4.0` stocks, `8.4` dmg dealt vs. `144.5` taken (`0.06x`), `0.60` SDs, `0.15` AD/min.
  - 64f sliding window: `0.0–4.0` stocks, `0.0` dmg dealt vs. `203.3` taken, `1.80` SDs, `0.00` AD/min.
- **Takeaway:** The agent barely attacked at all. Deterministic `>= 0.50` thresholding rounded uncertain attack frames (`~25–40%` probability across 3–4 adjacent frames) down to zero, making the bot passive.

---

### 5. Phase B — Bundled v2 Schema, Single Re-Ingest, Stateful BPTT & Neutral Fixed-Point Discovery
*Commits: `29a102f`, `e155b6a`*

To avoid multiple costly re-ingests, we bundled all schema and architecture upgrades into a single v2 overhaul:
- **Encoding & Schema Upgrades (`CONT_DIM: 25 -> 28`):**
  - **Digital-only Shield (`TRIGGER_THRESHOLD: 0.3 -> 0.85`):** Dropped `trigger_logical > 0.3` so human light-press L-cancels wouldn't be labeled as full digital shields/air-dodges. Shield positive rate on the smoke shard dropped `17.20% -> 15.81%`.
  - **3 New Continuous Features:** `25: self_action_frame_fast = clip(frame, 0, 15) / 15.0` (crisp jumpsquat/wavedash/landing timing), `26: opp_jumps_left`, `27: opp_offstage`.
  - **Opponent Character ID:** Added `opp_char` (`Embedding(28, 8)`) so matchup-specific spacing could be learned.
  - **37 Symmetric Data-Driven Main Stick Clusters (`src/clusters.py` -> `state/stick_clusters.json`):** Fitted k-means on 186 real replays (neutral + 4 vertical axis centroids + 16 right-half centroids mirrored cleanly to 16 left-half centroids) with an exact `MAIN_STICK_MIRROR_MAP`.
  - **Previous-Action Feedback (`prev_action`):** Stored quantized `pre[t]` alongside `post[t]` and fed it into `FrameEncoder` with **40% contiguous span dropout** (4–16 frame masked spans during training) to prevent copycat inertia.
- **Model & Training Upgrades:**
  - **Autoregressive `ControllerHead`:** Predicts buttons first (`h -> 5`), then concatenates buttons onto `h` before predicting `main_stick` (`h + 5 -> 37`) and `c_stick` (`h + 5 -> 5`). Teacher-forced in training; conditioned on predicted buttons at inference so stick angles match whether Shield/Jump/B is pressed.
  - **50% On-the-Fly Horizontal Mirror Augmentation:** Effectively doubled training data (`40M+` frame views) by flipping X positions/velocities, facing flags, C-stick L/R, and main stick clusters via `MAIN_STICK_MIRROR_MAP`.
  - **Stateful Multi-Replay Truncated BPTT (`StatefulSequenceLoader`):** Maintained `B=64` concurrent replay slots stepping chronologically in `128`-frame chunks, carrying `hx = h_n.detach()` across chunks, zeroing only finished slots, and masking loss on the first `burn_in_frames = 16` frames after every reset.
- **Single Re-Ingest & Training:**
  - Re-ingested all `2,641` replays once in `6m 52s` (`20.06M` train + `2.28M` val frames, `1.58 GB` on disk).
  - Trained 6 cosine epochs (`1h 55m`, `checkpoints/best_v2_stateful.pt`): `val_loss` plummeted to **`0.6089`**, `main_acc_all=87.3%` (across 37 classes!), `main_acc_nn=82.1%`, `btn_f1=0.8631`.
- **The Neutral Fixed-Point Struggle:**
  - Initially, live evaluation with Phase A's `temp=0.6` + deterministic `btn_thresh=0.50` produced **`0.0` damage** (`0.0%` button presses, `0.1%` non-neutral stick)! Because `prev_action` was fed back in, predicting neutral once made the model even more confident that the next frame should be neutral—an **absorbing fixed point**.
  - Switching to unbiased stochastic autoregressive sampling (`sample_buttons=True`, `sample_cstick=True`, `temp=1.0`, plus testing `--mask-prev-action`) broke the deadlock: damage jumped `0.0 -> 42.4` (`49.8` & `0.2` stocks with `mask_prev`), but the bot still SD'd **`2.6–3.0` times/match** and fired `8.67` air-dodges/min when `mask_prev` was enabled.

---

### 6. Phase C (Part 1) — Multi-Character Pretraining (All 26 Characters)
*Commits: `b3dc807`, `a23dcb2`*

To give the model far richer Melee fundamentals (spacing, DI, recovery geometry, edgeguarding) without exceeding our disk or RAM budgets:
- Added `self_char_emb = nn.Embedding(28, 8)` to `FrameEncoder` (`output_dim=113`).
- Built `state/pretrain_manifest.json` across all 25 Hugging Face character directories (capped at `200` replays/folder, handling `ICE_CLIMBERS` leader-only and `ZELDA_SHEIK` combined, and strictly excluding all `264` locked Ganondorf validation files): `4,871` files.
- Ingested into 98 roster-balanced round-robin 50-file shards in `14m 51s`: `4,279` parsed replays, `4,449` trajectories, **`46,173,936` frames** covering all **26/26** playable characters (`3.31 GB` pretrain + `1.58 GB` Ganondorf = `4.89 GB` total disk).
- **RAM Struggle & Fix:** Loading all 98 shards at once exceeded the laptop's 14.9 GB RAM. Added memory-safe shard-group streaming (`max_shards_in_ram=33`), rotating through 3 groups per epoch with clean GC between groups.
- **Result (`checkpoints/pretrain_best.pt`, 3 epochs, `2h 24m`):** Reached `val_loss=0.6280`, `main_acc_all=87.2%`, `main_acc_nn=81.9%`, and **`btn_f1=0.8695`** *zero-shot* on the Ganondorf validation set—beating Phase B's Ganondorf-only `btn_f1` (`0.8631`).

---

### 7. Repo Cleanup & Offline Dashboard
*Commits: `23987b4`, `a303f58`, `b4cf63d`, `ec3a099`, `0b9448e`, `554c7c3`*

- Removed all legacy pre-`3bb0cdb` files outside `melee-bc/`.
- Built `melee-bc/visualize.py` -> `melee-bc/dashboard.html` covering BC training curves, CPU benchmarks, and RL progress.
- Iteratively stripped away "AI-generated dashboard" styling per feedback: moved to neutral charcoal dark mode (`#111110`), removed all bordered cards/boxes, removed monospace fonts and all-caps headers, replaced top cards with a clean plain summary list, and used Tufte-style direct-labeled SVG charts (later fixing negative y-axis clipping for early negative RL returns).

---

### 8. Live-vs-Ingest Parity Check — Finding the Smoking-Gun Bug
*Commits: `f525710`*

Why was a model with `87.3%` stick accuracy and `0.87` button F1 still getting only `~42–50` damage and SDing 3 times per match?
We dumped the exact `cont` tensors and sent controller inputs from a live Dolphin match alongside its saved `.slp` replay, then ran `ingest.py` on that `.slp` and diffed every single feature frame-by-frame. Two critical bugs fell out immediately:

1. **CRITICAL BUG #1 — Double-Flush EXI Input Queue Backlog:**
   - Both Windows `melee 0.40.1` and WSL2 `melee 0.49.0` **automatically flush all registered controllers inside `console.step()`**.
   - Our `eval_live.py` loop was also calling `controller.flush()` manually after sending inputs, writing **2 `FLUSH` packets per frame** into Dolphin's EXI FIFO pipe!
   - This built up a multi-second input lag queue where only **39.8%** of sent frames matched `.slp pre[f+1]`—the bot was literally playing with seconds of delayed, desynchronized inputs.
   - **Fix:** Removed manual `controller.flush()` calls during gameplay and enabled `blocking_input=True`. Exact controller parity (`sent[f] == slp pre[f+1]` and `prev_action[f] == slp pre[f]`) jumped from `39.8%` to **`100.00%` across all 9,507 frames**.
2. **BUG #2 — `action_frame` Off-By-One:**
   - `libmelee` reports `action_frame` 1-indexed while `peppi-py` `state_age` is 0-indexed (all other 25 continuous features and all 5 categorical IDs matched to `0.0000`).
   - **Fix:** Subtracted `1.0` (`max(0.0, action_frame - 1.0)`) in `encode_libmelee_frame`.

**Immediate Impact (zero retraining on `best_v2_stateful.pt`):** Damage ratio doubled (`0.71x -> 1.42x`, `51.4 / 36.3`) and air-dodges/min halved (`1.46 -> 0.71`), though offstage SDs (`2.6`/match) remained. An SD autopsy of the saved replay showed the remaining culprits: offstage Up-B direction misses, ledge drops, and stray midair air-dodges from independent binary Bernoulli flips.

---

### 9. Phase C (Part 2) — Ganondorf Fine-Tuning Breakthrough
*Commits: `b8d1eee`, `9c65e8f`*

Before fine-tuning `pretrain_best.pt` on the Ganondorf shards, we added **4 targeted zero-re-ingest upgrades** (preserving 23/25 pretrained weight tensors):
1. **11-Class Categorical Button-Combo Head:** Replaced the 5 independent binary BCE outputs with a single softmax over the 11 valid button combinations (`NONE, A, B, Jump, Z, Shield, Jump+Shield, A+Shield, A+Jump, B+Shield, Jump+Z`, covering `99.87%` of Ganondorf frames). Eliminated impossible combos and stray independent Shield coin-flips.
2. **Critical Frame Loss Weighting:** Upweighted per-frame loss by `4x` when `self_offstage == 1` and `2x` on button press onset frames (capped at `6x`) so recovery and attack timing weren't drowned out by routine center-stage movement.
3. **Anti-SD Gaussian Input Noise:** Added `std = 0.015` Gaussian noise to continuous positions and velocities (`[0, 1, 6, 7, 8, 14, 15, 20, 21]`) during training as a cheap offline DAgger regularizer.
4. **Human SD-Stock Loss Masking:** Zeroed loss on the 120 frames leading up to low-percent (`< 45%`), no-recent-damage stock drops so the model stopped imitating sloppy human SDs.

- **Struggle:** Windows Update forced an overnight reboot 11 minutes into Epoch 1. Because epoch checkpoints were saved atomically, `pretrain_best.pt` was untouched and fine-tuning restarted cleanly.
- **Training Result (`checkpoints/best_phase_c_ft.pt`, 4 epochs, `lr=1e-4 -> 1e-5`):** `val_loss=0.8823` (11-class CE scale), `main_acc_all=87.3%`, `main_acc_nn=82.0%`, `btn_f1=0.8588`.
- **Live Breakthrough (`state/phase_c_benchmark.json`, 5-match benchmarks):**
  - **vs. Lv.3 Marth:** **`40%` win rate** (`4-2` and `4-1` wins, including a **0-SD** match on Final Destination!), **`2.80–3.00` stocks**, **`373.5 / 144.1` damage (`2.59x` ratio, peak `612`)**, `2.20` SDs, `8.71` AD/min.
  - **vs. Lv.7 Marth:** `0%` win rate, **`0.60–4.00` stocks** (took stocks in 3/5 matches), **`119.4 / 230.0` damage (peak `209`)**, `2.60` SDs, `6.35` AD/min.
  - Moving from `~50` damage and `0.0–0.2` stocks to **`373.5` damage and winning games** was the biggest single jump in the entire project.

---

### 10. Recurrent PPO Reinforcement Learning (Completed — 100 Updates)
*Commits: `a25a820`*

With a competent BC prior that still SD'd `~2.2` times/match and air-dodged `~8.7` times/min due to pure-BC covariate shift, we moved to online **Recurrent PPO** initialized from `checkpoints/best_phase_c_ft.pt`:
- **Architecture (`src/rl_model.py`):**
  - `MeleeActorCritic` wrapping the pretrained `MeleeBCModel` plus a zero-initialized `ValueHead` (`256 -> 128 -> 1`, so initial value predictions start at `0` without shocking the trunk).
  - Exact joint autoregressive log-prob and entropy (`log P(btn) + log P(main | btn) + log P(cstick | btn)`) and exact analytical KL divergence against a frozen copy of the BC reference policy (`kl_coef = 0.04`) so the bot doesn't degenerate into weird exploits or lose Melee fundamentals.
- **Environment & Reward Shaping (`src/rl_env.py`):**
  - 4 parallel WSL2 ExiAI Dolphin workers (`torch.set_num_threads(1)` per worker, `~2.6x` each, `~10x` aggregate, ~4 minutes per 8-match update).
  - Dense Melee reward: `+1.0` stock taken, `-1.0` stock lost, `-1.5` extra SD penalty (stock lost with no damage taken in the prior 180 frames → `-2.5` total per SD!), `+0.008` / `-0.006` per % damage dealt/taken, `+0.5` / `-0.25` match win/loss, `-0.0002`/frame stall penalty after 300 frames of no damage.
  - GAE (`gamma = 0.997`, `lam = 0.95`), sliced into 128-frame recurrent chunks storing both `hx_init` and `ref_hx_init` for exact recurrent replay.
- **Training Stability Details (`src/rl_train.py`):**
  - **Dropout trap avoided:** Kept `ac.actor.eval()` during PPO gradient updates (while keeping `requires_grad=True`) so `prev_action` span dropout and trunk dropout never cause `new_logp != old_logp` on epoch 1. Verified `max|new_logp - old_logp| = 6.39e-5` and `bc_kl_init = 0.0` in smoke tests.
  - **2-update Value-Head Warmup:** Froze the actor for Updates 1–2 so the critic learned accurate value baselines before any policy gradients touched the BC weights.
  - **Auto-Curriculum:** Automatically advances CPU level `Lv.3 -> 5 -> 7 -> 9` when rolling 3-update win rate `>= 65%` and avg SDs `<= 1.0`.
- **RL Progression (`state/rl_metrics.csv`, 100 updates — `10.09M` frames, `800` matches):**
  - **Update 1 (VF Warmup, Lv.3):** `rew=-2.75`, `win=0%`, `st=1.50-3.88`, `dmg=254/105`, `sd=2.75`, `ad/m=8.8`.
  - **Update 31 (Graduated Lv.3 → Lv.5):** `rew=+5.12`, `win=87.5%`, `st=3.75-1.88`, `dmg=522/156`, `sd=0.62`, `ad/m=0.4`.
  - **Updates 91–92 (Graduated Lv.5 → Lv.7):** Back-to-back **`75.0%` win rates** (`3.75-2.38` and `3.50-2.88`, `0.62–0.75` SDs, **`0.0` AD/min**).
  - **Updates 93–100 (Lv.7):** Immediately competitive, hitting **`62.5%`** win rate twice (`Upd 95`, `Upd 96`: `3.62-2.50`, `538/452` dmg, `0.88` SDs) and `50.0%` on Updates 93, 98, 99, and 100 (`ad/m=0.0–0.1`, `bc_kl=0.084`).
- **Final 5-Match Benchmarks of `checkpoints/rl_best.pt` (`state/rl_benchmark.json`):**
  - **vs. Lv.3 Marth:** **`100%` win rate (5–0)**, `4.00–0.80` stocks (**three 4-stocks**), `545.9 / 89.3` dmg (**`6.11x`**), **`0.40` SDs**, `0.00` AD/min.
  - **vs. Lv.7 Marth:** **`80%` win rate (4–1)**, `3.80–3.00` stocks, `552.2 / 378.3` dmg (`1.46x`), `1.80` SDs, `0.00` AD/min.
  - **vs. Lv.9 Marth:** **`100%` win rate (5–0)**, `4.00–2.80` stocks, `595.2 / 437.5` dmg (`1.36x`, peak `656`), `1.20` SDs, `0.00` AD/min.

### 11. First League Attempt (Reward-Hacking Post-Mortem) & Clean 4-Way League with `slippi-ai`
- **Attempt 1 (`34a402e`, aborted at Update 97):**
  - Added `altf4/SmashBot` Fox (`330 KB`, shimmed in `src/smashbot_adapter.py` for `melee 0.49.0`) + PFSP self-play + rotated Lv.9 CPUs + a `+0.20` hit-induced offstage recovery bonus (`--kl-coef 0.025`).
  - **What went wrong (caught by watching live gameplay video!):**
    1. **Recovery-Bonus Reward Hack:** Getting tapped for 10% near ledge only cost `-0.06`, while dipping offstage and grabbing ledge paid `+0.20` (`+0.14` net profit). Recoveries doubled (`4.7 -> 10.6/match`), damage dealt collapsed (`595 -> 230`), and the bot literally spammed *Wizard's Foot* off the left ledge to farm recoveries and cheese SmashBot's scripted edgeguarding while losing to Lv.9 CPUs.
    2. **Windows Live Play `Delay: 2f`:** Windows `libmelee` defaults to `online_delay=2`, adding 2 frames of netplay lag vs. our `0f` WSL2 training. Fixed in `2a406bf` (`online_delay=0`).
    3. **Wavedash Erasure & Grounded Spam:** Driving total air-dodges to `0.0/min` also wiped out onstage wavedashing/wavelanding (`EscapeAir`), and a loose KL anchor against CPUs rewarded standing still waiting for grounded swings.
    4. **Missed Low-% SDs:** Dying off the bottom blastzone at `31%` or `60%` after a tiny 4% tap wasn't flagged as an SD by the 180-frame timer alone.
- **Attempt 2 & 3 (Abandoned at Update 87):**
  - Attempt 2 started fresh from `best_phase_c_ft.pt` directly against all 4 tough bosses (`slippi-ai`, diff-4 SmashBot, Lv.9 CPUs, `rl_best.pt`), causing entropy collapse (`0.82 -> 0.27`) and passive timeouts in Self-Play.
  - Attempt 3 warm-started from `rl_best.pt` with higher entropy (`ent_coef=0.008`), lower KL (`0.03`), and stronger anti-stall (`-0.001/f` after 180f), restoring active play (`50-100%` SP, `50%` SmashBot, `50%` Lv.9 CPU) but plateauing flat for ~50 updates (`rew ~ -5`, `sd ~ 1.8-2.5`, `0%` vs. `slippi-ai`). This motivated the **v3** feature, capacity, and staged-curriculum upgrade.

---

### 12. v3 Architecture, `action_frame` Parity Fix, Re-Ingest & Staged League RL
*Commits: `ec37765`+*

- **Observation & Capacity Upgrade (`CONT_DIM`: `28 → 38`, `proj_dim = 10`, `hidden_dim`: `256 → 384`, `1.66M` params):**
  - Added 10 zero-NaN features present on 100% of `.slp` v2.0.1/v3.x replays: `self_ledge_dx/dy`, `opp_ledge_dx/dy`, `self_bottom_bz_margin`, `dist_to_opp`, masked `self_hitstun` / `opp_hitstun` (`misc_as` on states `75..91` & `181`), and `self_on_plat` / `opp_on_plat` (`on_ground & y > 3.0`).
  - Added a **zero-initialized residual projectile encoder** (`proj_net: Linear(10, 32) -> LayerNorm -> GELU -> Linear(32, D)`) consuming the 2 nearest active non-self projectiles live in Dolphin (`encode_libmelee_projectiles`), giving exact `0.0` initial KL shift at BC→RL handoff while letting PPO learn laser/projectile responses online.
- **Exact `action_frame` Parity Fix (`src/encoding.py`):**
  - Live-vs-ingest parity testing against a real 8,108-frame Falco match caught that `libmelee`'s `__fixframeindexing()` only adds `+1` to actions listed in `melee/actiondata.csv` (`zeroindex == True`), not all actions. Inverting `zero_indices` per `(character, action)` and applying `floor(state_age)` dropped overall max error across **all 38 features** to **`0.000974`** (pure `float16` rounding) with **`0/8,108`** categorical mismatches.
- **Single Clean v3 Re-Ingest & BC Training (`5.58 GB` total shards):**
  - Re-ingested `20.06M` Ganondorf train + `2.28M` locked val frames + `35.17M` multi-char pretrain frames (150/char across 25 folders).
  - **v3 Pretrain (`checkpoints/v3_pretrain_best.pt`, 2 epochs):** `val_loss=0.9440`, `main_acc_all=87.00%`, `main_acc_nn=81.67%`, `btn_f1=86.47%`.
  - **v3 Ganondorf FT (`checkpoints/v3_bc_best.pt`, 4 epochs):** **`val_loss=0.8619`** (beating Phase C's `0.8823` by `-0.0204`), `main_acc_all=87.23%`, `main_acc_nn=81.94%`, **`btn_f1=86.82%`** (`+0.94%` over Phase C).
  - **Pure-BC 5-Match Benchmarks (`state/v3_bc_benchmark.json`, zero RL yet):**
    - **vs. Lv.3 Marth:** `20%` win (incl. `4–2`, `557` dmg, `0` SDs on FD), `2.20–3.60` stocks, **`325.1 / 100.4` dmg (`3.24x` ratio)**, `2.20` SDs.
    - **vs. Lv.7 Marth:** **`1.20–4.00` stocks** (up from Phase C's `0.60`, peak `3` stocks on FD), **`172.7 / 304.8` dmg** (up from `119.4`), **`1.60` SDs** (slashed from `2.60` before RL!).
- **Staged League RL Curriculum (`src/rl_train.py --staged-league` — 150 Updates Complete, `13.12M` frames, `1,200` matches, `0` errors):**
  - Initialized from `checkpoints/v3_bc_best.pt` with Phase 1 `rl_best.pt` seeded in PFSP (`kl_coef=0.04`, `ent_coef=0.006`, `offstage_ad_penalty=0.25`, `stall_penalty=0.0008@180f`, `recovery_bonus=0.0`), ramping cleanly across all 3 stages:
    1. **Stage 1 (Stabilize, Upd 1–42):** `4 SP + 2 SmashBot (diff 2) + 2 CPU (Lv.7)` → `rew -6.15 -> -5.23`, `sd 2.70 -> 1.49`.
    2. **Stage 2 (Imitation, Upd 43–92):** `2 SP + 2 Slippi-AI (Marth/Falco/Fox) + 2 SmashBot (diff 3) + 2 CPU (Lv.9)` → `rew -3.15`, `sd 1.20`, `SB 40% (2.85st)`, `CPU 40%`, first-ever win vs. Slippi-AI on Upd 46.
    3. **Stage 3 (Full Boss, Upd 93–150):** `2 SP + 2 Slippi-AI (Ganon/Fox/Marth/Falco) + 2 SmashBot (diff 4) + 2 CPU (Lv.9)` → Final 10-update avg (Upd 141–150): `rew=-1.80`, `win=43.8%`, `st=2.88–3.20`, `sd=1.05`, `SP 65%`, `SAI 10% (1.65st)`, `SB diff-4 45% (3.10st)`, `Lv.9 CPU 55%`.
    4. **Stage 3 Tuning & Rebalance (Upd 151–309, `25.07M` frames, `2,472` matches total):**
       - Added vectorized post-match BC reference pass (`f5b1520`), boosting per-worker speed `1.5× → 2.3×` (~28–40% faster).
       - Updates 151–209 tested a `1/4/2/1` mix + `kl_coef=0.025` + `90f` stall grace, which lifted Lv.9 CPUs (`73%`) but stalled against Slippi-AI (`1.34st`) due to ~75% overall losses.
       - Updates 210–309 (`cc4dd26`) restored balanced `2/2/2/2` (`Marth/Falco/Fox` human-imitation Slippi-AI), restored `kl_coef=0.04`, lowered `ent_coef=0.004`, lowered learning rates (`1.5e-5` / `7.5e-5`), and kept `90f` stall grace.
       - **Final 20-Update Average (Upd 290–309, 160 matches):** **`win=56.2%`** (peaking at **`87.5%`** on Upd 290), **`st=3.20–2.88`**, **`dmg=329.5 / 388.7`**, **`sd=0.96`** (`0.01` offstage AD/min), **`Lv.9 CPU 98% (3.98st, 0.62 SD)`**, **`SmashBot diff-4 80% (3.70st, 1.15 SD)`**, **`Slippi-AI 8% (1.93st, peak 3.5st)`**, **`Self-Play 40%`**.
    5. **Re-Anchored Stepping Stone (`Upd 310–409`, `32.06M` frames, `3,272` matches total):**
       - Moved the KL anchor forward from Update 0 to `checkpoints/rl_anchor_upd309.pt` (`kl_coef=0.02`, breaking the 90-update `bc_kl=0.085` ceiling), shifted mix to `2 SP / 3 Slippi-AI / 2 SmashBot / 1 Lv.9 CPU`, and ran Slippi-AI (`Marth/Falco/Fox`) at a `1.15` stepping-stone temperature (`17d59bf`).
       - Moved all project files cleanly out of `melee-bc/` to the repository root (`bfccbef`).
       - **Final 20-Update Average (Upd 390–409, 160 matches):** **`win=69.4%`** (`70.0%` over Upd 400–409, including a **perfect `100%` 8–0 sweep** on Upd 392 and positive average rewards `+0.66` on Upd 390 & `+0.09` on Upd 407!), **`st=3.53–2.64`**, **`dmg=341.0 / 369.6`**, **`sd=0.94`** (`0.02` offstage AD/min), **`Lv.9 CPU 100% (4.00st, 0.20 SD in Upd 400–409)`**, **`SmashBot diff-4 98% (3.98st, 0.82 SD)`**, **`Slippi-AI @ 1.15: 53% wins / 3.30st`** (Upd 400–409), **`Self-Play 62%`**.
       - **Full-Strength `1.0` Slippi-AI Spot Check (Update 409 on Battlefield):** Beat `Marth` (**`4–3`**, `357` dmg, `0` SD), pushed `Fox` to last stock (**`3–4`**, `396` dmg), took 2 stocks off `Falco` (**`2–4`**, `263` dmg, `0` SD), and lost `0–4` to reinforcement-learning Phillip `Ganondorf` (`ganon_d18_ditto.onnx`).
    6. **Full-Strength `1.0` Slippi-AI Overnight Run (`Upd 410–559`, COMPLETED — `41.42M` frames, `4,472` matches, `0` errors):**
       - Re-anchored to `checkpoints/rl_anchor_upd409.pt` (`kl_coef=0.02`, `ent_coef=0.003`), tightened Slippi-AI (`Marth/Falco/Fox`) from `1.15 → 1.0` full strength, keeping `2/3/2/1` mix and `90f` anti-idle penalty.
       - **Final 20-Update Average (`Upd 540–559`, 160 matches):** **`win=58.8%`** (full 150-update avg `59.2%`), **`rew=-1.29`** (up from `-1.89` at start), **`st=3.28–2.52`**, **`dmg=289 / 348`**, **`sd=0.62`** (new all-time low, down from `0.81` at start: `0.30` vs. Lv.9 CPU, `0.38` vs. SmashBot, `0.75` vs. Slippi-AI), **`0.00` offstage AD/min**, **`Lv.9 CPU 100%`** (**142 wins in a row**), **`SmashBot diff-4 100%`** (**68 wins in a row**; `98%` over all 150 updates), **`Full-Strength 1.0 Slippi-AI 23% (2.55st)`** (up from `18% / 2.42st` at start), **`Self-Play 50%`** (`59%` over all 150 updates).
       - **New All-Time Record on Update 506:** Perfect **8–0 sweep (`100%`)** including **3–0 vs. full-strength `1.0` Slippi-AI**, `4.00–1.62` avg stocks, `0.25` self-destructs, and **`+1.95`** avg reward (`best_score=10.332`).
       - **Diagnostics:** Policy distance from Update 409 plateaued at `0.056–0.065` over the final 60 updates (`Upd 500–559`), and SmashBot + Lv.9 CPU (3 of 8 match slots) are now effectively solved at `100%`.
  - Saved checkpoints: `checkpoints/rl_league_latest.pt` (Upd 559), `checkpoints/rl_league_best.pt` (Upd 506, `best_score=10.332`), `checkpoints/rl_anchor_upd409.pt` (Upd 409 anchor).

---

## Progression Summary (Lv.3 & Lv.7/9 Marth Benchmarks)

| Stage | Key Change | Win Rate | Avg Stocks | Avg Dmg (Dealt / Taken) | Ratio | Avg SDs | AD/min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase A** | v1 GRU + cosine + det. buttons | `0%` | `0.00–4.00` | `8.4 / 144.5` | `0.06x` | `0.60` | `0.15` |
| **Phase B** | v2 Stateful + stochastic sampling | `0%` | `0.00–4.00` | `42.4 / 60.0` | `0.71x` | `2.60` | `1.46` |
| **Phase B (Parity Fix)** | Fixed double-flush lag + `action_frame` | `0%` | `0.00–4.00` | `51.4 / 36.3` | `1.42x` | `2.60` | `0.71` |
| **Phase C Fine-Tune** | Multi-char pretrain + 11-combo buttons + offstage weights + noise + SD mask | `40%` | `2.80–3.00` | `373.5 / 144.1` | `2.59x` | `2.20` | `8.71` |
| **v3 BC (`v3_bc_best.pt`, Lv.3)** | 38 cont + 384 GRU + exact `action_frame` parity (pure BC) | `20%` | `2.20–3.60` | `325.1 / 100.4` | **`3.24x`** | `2.20` | `8.79` |
| **v3 BC (`v3_bc_best.pt`, Lv.7)** | Same pure-BC checkpoint vs. Lv.7 Marth (vs. Phase C `0.60` st / `2.60` SDs) | `0%` | `1.20–4.00` | `172.7 / 304.8` | `0.57x` | **`1.60`** | `5.76` |
| **RL (`rl_best.pt`, Lv.3)** | v2 Recurrent PPO (100 updates, 10.09M frames) | **`100%`** | **`4.00–0.80`** | **`545.9 / 89.3`** | **`6.11x`** | **`0.40`** | **`0.00`** |
| **RL (`rl_best.pt`, Lv.7)** | Same checkpoint vs. Lv.7 Marth | **`80%`** | **`3.80–3.00`** | **`552.2 / 378.3`** | **`1.46x`** | `1.80` | **`0.00`** |
| **RL (`rl_best.pt`, Lv.9)** | Same checkpoint vs. Lv.9 Marth | **`100%`** | **`4.00–2.80`** | **`595.2 / 437.5`** | **`1.36x`** | `1.20` | **`0.00`** |

---

## Hard-Won Lessons & Gotchas

1. **Always run a live-vs-ingest parity diff early.** The `libmelee` double-flush bug silently crippled live play across Phases A and B while validation loss looked great. Dumping one live match's tensors and diffing against `peppi-py` caught it in 5 minutes.
2. **Never call `controller.flush()` manually with `console.step()`.** Both Windows and WSL2 `libmelee` auto-flush all controllers inside `step()`.
3. **`prev_action` + deterministic button thresholding = neutral deadlock.** Feeding previous actions back into an autoregressive policy makes greedy/low-temp decoding lock onto neutral (`0.0%` presses). Categorical button combos + temperature `1.0` sampling solved both passivity and stray air-dodges.
4. **Independent binary buttons cause 60 FPS air-dodge spam.** Collapsing 5 binary buttons into 11 mutually exclusive valid combos was cleaner, prevented impossible presses, and gave PPO a much sharper action space.
5. **Keep `actor.eval()` during Recurrent PPO updates.** If `prev_action` span dropout or trunk dropout is active during PPO epochs, `new_logp` won't match `old_logp` from rollout collection, corrupting importance ratios.

---

## Future Possible Improvements

### 1. Reinforcement Learning & Curriculum Tuning
- **Offstage Recovery-Completion Bonus:** Currently the agent only sees a sparse `-2.5` penalty *after* dying to an SD. Adding a small positive shaping reward (e.g., `+0.15` to `+0.25`) whenever Ganondorf transitions from `offstage -> onstage` or grabs the ledge would give immediate credit assignment for clean double-jump + Up-B recoveries.
- **Curriculum & KL Tuning:** If Lv.3 win rate stays `80–100%` while SDs hover around `1.1–1.5`, slightly loosening the auto-curriculum SD gate (`1.0 -> 1.5`) or lowering `kl_coef` (`0.04 -> 0.015–0.02`) lets the policy deviate further from BC offstage habits and advance faster to Lv.5 / Lv.7 / Lv.9 CPUs.
- **Diverse CPU Matchups:** Currently RL trains against CPU Marth. Rotating across a pool of CPU opponents (Fox, Falco, Sheik, Captain Falcon, Marth, Jigglypuff, Peach) prevents overfitting to Marth's CPU AI and builds matchup-general neutral and edgeguarding.
- **Self-Play / League Play (PFSP):** Once the agent consistently beats Lv.7–9 CPUs, CPUs stop being realistic sparring partners. Training via Prioritized Fictitious Self-Play (playing against a pool of its own past checkpoints + the frozen BC checkpoint) is the real path to human-level play without forgetting fundamentals.
- **Value-Function Normalization (PopArt / Running Return Scaling):** Stabilizes critic gradients when transitioning across CPU difficulty levels where average episode returns shift sharply.

### 2. Observation & Game-State Representation
- **Projectiles (`gamestate.projectiles`):** Currently invisible to the agent. Adding the nearest 2–4 active projectiles (relative `x, y`, `vx, vy`, owner) is essential before playing Fox, Falco, Sheik, Samus, or Peach seriously.
- **Combat Timers:** Adding `hitstun_frames_left`, `shieldstun`, `hitlag`, and `invulnerability_left` (instead of just a binary `invuln` flag) gives crisp punish and ledge-invincibility timing.
- **Stage Geometry & Dynamics:** Platform coordinates/heights (and dynamic elements like Randall on Yoshi's Story, Whispy's wind on Dream Land, and Pokémon Stadium transformations).
- **Ledge & Recovery State:** Explicit `distance_to_nearest_ledge` `(dx, dy)` and `ledge_occupied` flag to make edgeguarding and sweetspotting Up-B much easier to learn.

### 3. Architecture, Data & Compute Scaling
- **GPU Training (CUDA):** Moving off CPU unlocks `hidden_dim=512` GRU (or a Transformer / Mamba backbone), larger batch sizes, and 10–20x faster BC/RL iteration.
- **Reaction-Delay Curriculum (`reaction_delay_frames: 12–15`):** Currently `delay = 1` frame (superhuman reaction time). Training with a `12–15` frame delay (matching human ~200–250ms reaction time, as in Slippi-AI) makes the agent play fair, human-like Melee with anticipation and reads rather than frame-1 reactions.
- **Winner / Top-Player Replay Curation:** Filtering BC training data to winning trajectories (or higher-Elo tournament sets) prevents imitating low-level habits.
- **Continuous or Finer Stick Head:** Upgrading from 37 clusters to ~65 clusters (or a discrete-direction + residual continuous offset) improves Firefox/Up-B angles, shield-dropping, and micro-spacing.

### 4. Evaluation & Live Play
- **Human Play & Slippi Unranked Testing:** Benchmark against real human players (and record human-vs-AI replays) to expose habits that CPUs never punish (e.g., predictable recovery timings or Unsafe-on-Shield aerials).
- **Elo Rating Ladder:** Run automated round-robin tournaments across saved checkpoints (`best_phase_c_ft.pt`, `rl_upd25`, `rl_upd50`, `rl_best.pt`, etc.) to track true skill progression independent of CPU quirks.

---

## Running Live Play (1x Speed in Visible Dolphin)

Run all commands from the repository root (`cd C:\Users\aiden\Documents\melee`).

Swap `--checkpoint` to whichever model you want to watch:
- `checkpoints/rl_league_best.pt` (latest v3 Staged League RL model)
- `checkpoints/rl_league_latest.pt` (most recent RL update checkpoint)
- `checkpoints/v3_bc_best.pt` (pure v3 Behavioral Cloning baseline before RL)
- `checkpoints/rl_best.pt` (v2 Phase 1 Curriculum model — 5–0 vs. Lv.9 Marth)
- `checkpoints/best_phase_c_ft.pt` (v2 Phase C pure BC baseline)

### 1. Watch Ganondorf vs. Any CPU Character & Level
Change `--opponent-char` (`MARTH`, `FOX`, `FALCO`, `CPTFALCON`, `PEACH`, `JIGGLYPUFF`, `GANONDORF`, `LUIGI`, `SAMUS`, `DR_MARIO`, `LINK`, `PIKACHU`, etc. — note `SHEIK` cannot be picked by a CPU), `--cpu-level` (`1`–`9`), and `--stage` (`BATTLEFIELD`, `FINAL_DESTINATION`, `YOSHIS_STORY`, `DREAM_LAND_64`, `POKEMON_STADIUM`):

```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type cpu --opponent-char FOX --cpu-level 9 --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```

### 2. Watch Ganondorf vs. `slippi-ai` (Phillip II ONNX — `GANONDORF`, `FOX`, `MARTH`, or `FALCO`)
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type slippi_ai --opponent-char FOX --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```

### 3. Watch Ganondorf vs. SmashBot (Fox)
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type smashbot --smashbot-difficulty 4 --stage FINAL_DESTINATION --temperature 1.0 --sample --sample-cstick --sample-buttons
```

### 4. Watch Ganondorf vs. Another Checkpoint (Self-Play Ditto / Model Showdown)
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type ai --opponent-checkpoint checkpoints/rl_best.pt --opponent-char GANONDORF --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```

### 5. Play Against Ganondorf Yourself (Human on Port 2)
Leaves Port 2 free for your GameCube adapter/keyboard so you pick your own character & stage and press Start when ready:

```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_best.pt --config config.yaml --backend local --opponent-type human --temperature 1.0 --sample --sample-cstick --sample-buttons
```
