# Melee Ganondorf AI

A *Super Smash Bros. Melee* Ganondorf agent trained entirely on a CPU-only laptop using Behavioral Cloning from Slippi tournament replays followed by Recurrent PPO Reinforcement Learning in headless Dolphin.

## How It Works
- **Model:** 2-layer recurrent GRU (`hidden_dim=384`, ~1.66M parameters) with an autoregressive controller head (11 categorical button combos, 37 symmetric main-stick clusters, 5 C-stick directions) and a residual live projectile encoder.
- **Training Pipeline:**
  1. **Multi-character pretraining** across 25 characters (`35.2M` frames), then **Ganondorf fine-tuning** (`20.1M` frames) on 5 tournament stages (`Battlefield`, `Final Destination`, `Yoshi's Story`, `Dream Land 64`, `Pokémon Stadium`).
  2. **Staged League Reinforcement Learning** (`30M+` frames, `3,000+` matches) against a rotating mix of Self-Play, [Slippi-AI](https://github.com/vladfi1/slippi-ai) (ONNX), [SmashBot](https://github.com/altf4/SmashBot), and rotated Level 9 CPUs.

## Current Best Performance (Update 516, Last 20-Update Average)
| Opponent | Win Rate | Avg Stocks Taken | Notes |
| :--- | :---: | :---: | :--- |
| **Level 9 CPUs** *(Marth, Fox, Falco, Falcon, Peach)* | **100%** | **4.00** | 99 wins in a row (`0.60` self-destructs) |
| **SmashBot Fox** *(max difficulty 4)* | **100%** | **4.00** | 154 wins in a row (`0.75` self-destructs) |
| **Slippi-AI** *(Marth, Falco, Fox imitation @ full strength `1.0`)* | **28%** | **2.63** | Climbed from 18% → 28%; 3–0 sweep on Upd 506 |
| **Self-Play** *(12-checkpoint historical pool)* | **62%** | **3.50** | 40% vs. latest, 60% prioritized pool |
| **Overall** | **63.7%** | **3.36 – 2.61** | Record 8–0 sweep (`+1.95` rew, `0.25` SD) on Upd 506; `0.02` offstage AD/min |

Checkpoints are saved in `checkpoints/rl_league_latest.pt` and `checkpoints/rl_league_best.pt`. See `notes.md` for the full chronological engineering log and `dashboard.html` (`python visualize.py`) for training curves.

## Watch It Play Live
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_latest.pt --config config.yaml --backend local --opponent-type cpu --opponent-char MARTH --cpu-level 9 --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```
Swap `--opponent-type` to `slippi_ai`, `smashbot`, `ai`, or `human` (to play against it on Port 2).
