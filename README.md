# Melee AI

A Super Smash Bros. Melee Ganondorf agent trained using Behavioral Cloning from Slippi tournament replays followed by Recurrent PPO Reinforcement Learning in headless parallel game instances emulated with Dolphin. It ended up spamming a lot of Dairs and Fairs

https://github.com/user-attachments/assets/d885890f-d25c-4976-91e3-662032066be5

*playing against Level 9 Fox CPU*

## About
- **Model:** 2-layer recurrent GRU (`hidden_dim=384`, ~1.66M parameters) with an autoregressive controller head (11 categorical button combos, 37 symmetric main-stick clusters, 5 C-stick directions) and a projectile encoder.
- **Training Pipeline:**
  1. **Multi-character pretraining** across 25 characters (`35.2M` frames), then **Ganondorf fine-tuning** (`20.1M` frames) on 5 tournament stages (`Battlefield`, `Final Destination`, `Yoshi's Story`, `Dream Land 64`, `Pokémon Stadium`).
  2. **Reinforcement Learning** (`41M+` frames, `4,400+` matches) against a rotating mix of Self-Play, [Slippi-AI](https://github.com/vladfi1/slippi-ai) (ONNX), [SmashBot](https://github.com/altf4/SmashBot), and rotated Level 9 CPUs.

## Best Performance (Update 559, Last 20-Update Average)
| Opponent | Win Rate | Avg Stocks Taken | Notes |
| :--- | :---: | :---: | :--- |
| **Level 9 CPUs** *(Marth, Fox, Falco, Falcon, Peach)* | **100%** | **4.00** | 142 wins in a row (`0.30` self-destructs) |
| **SmashBot Fox** *(max difficulty 4)* | **100%** | **4.00** | 68 wins in a row (`0.38` self-destructs) |
| **Slippi-AI** *(Marth, Falco, Fox imitation @ full strength `1.0`)* | **23%** | **2.55** | Increased from 18% -> 23%; 3–0 sweep on Update 506 |
| **Overall** | **58.8%** | **3.28 – 2.52** | `0.62` self-destructs/match; recorded 8–0 sweep on Update 506 |

Checkpoints are saved in `checkpoints/rl_league_latest.pt` and `checkpoints/rl_league_best.pt`. See `notes.md` for the full log and `dashboard.html` (`python visualize.py`) for training curves.

## Running it
```powershell
python -m src.eval_live --checkpoint checkpoints/rl_league_latest.pt --config config.yaml --backend local --opponent-type cpu --opponent-char MARTH --cpu-level 9 --stage BATTLEFIELD --temperature 1.0 --sample --sample-cstick --sample-buttons
```
Swap `--opponent-type` to `slippi_ai`, `smashbot`, `ai`, or `human` (to play against it on Port 2).
