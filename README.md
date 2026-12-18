# Melee Ganondorf AI

A *Super Smash Bros. Melee* Ganondorf agent trained entirely on a CPU-only laptop using Behavioral Cloning from Slippi tournament replays followed by Recurrent PPO Reinforcement Learning in headless Dolphin.

## How It Works
- **Model:** 2-layer recurrent GRU (`hidden_dim=384`, ~1.66M parameters) with an autoregressive controller head (11 categorical button combos, 37 symmetric main-stick clusters, 5 C-stick directions) and a residual live projectile encoder.
- **Training Pipeline:**
  1. **Multi-character pretraining** across 25 characters (`35.2M` frames), then **Ganondorf fine-tuning** (`20.1M` frames) on 5 tournament stages (`Battlefield`, `Final Destination`, `Yoshi's Story`, `Dream Land 64`, `Pokémon Stadium`).
  2. **Staged League Reinforcement Learning** (`30M+` frames, `3,000+` matches) against a rotating mix of Self-Play, [Slippi-AI](https://github.com/vladfi1/slippi-ai) (ONNX), [SmashBot](https://github.com/altf4/SmashBot), and rotated Level 9 CPUs.

## Current Best Performance (Update 380, Last 10-Update Average)
| Opponent | Win Rate | Avg Stocks Taken | Notes |
| :--- | :---: | :---: | :--- |
| **Level 9 CPUs** *(Marth, Fox, Falco, Falcon, Peach)* | **100%** | **4.00** | Undefeated over recent 20+ matches |
| **SmashBot Fox** *(max difficulty 4)* | **100%** | **4.00** | 20–0 across Updates 371–380 |
| **Slippi-AI** *(Marth, Falco, Fox imitation @ temp 1.15)* | **50%** | **3.03** | Swept 3–0 on Update 380 |
| **Self-Play** *(12-checkpoint historical pool)* | **55%** | — | 40% vs. latest, 60% prioritized pool |
| **Overall** | **70.0%** | **3.50 – 2.66** | `0.88` self-destructs/match, `0.0` offstage air-dodges/min |

Checkpoints are saved in `checkpoints/rl_league_latest.pt` and `checkpoints/rl_league_best.pt`. See `notes.md` for the full chronological engineering log and `dashboard.html` (`python visualize.py`) for training curves.

## Watch It Play Live
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_latest.pt --config config.yaml --backend local --opponent-type cpu --opponent-char MARTH --cpu-level 9 --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```
Swap `--opponent-type` to `slippi_ai`, `smashbot`, `ai`, or `human` (to play against it on Port 2).
