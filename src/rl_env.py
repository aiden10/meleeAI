"""Fast-forward WSL2 ExiAI Dolphin rollout worker for Recurrent PPO (CPU, Self-Play, SmashBot, Slippi-AI)."""

from __future__ import annotations

import inspect
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import melee
import numpy as np
import torch

from src.constants import (
    BUTTON_NAMES,
    CHARACTER_INFO,
    CONT_DIM_V1,
    CSTICK_CENTROIDS,
    MAIN_STICK_CENTROIDS_V1,
    OPP_CHAR_UNKNOWN,
    PROJ_FEAT_PER_ITEM,
    build_stage_maps,
)
from src.encoding import (
    decode_controller,
    encode_libmelee_frame,
    encode_libmelee_projectiles,
    get_player_char_id,
    get_player_xy,
)
from src.eval_live import (
    AIRDODGE_ACTION_ID,
    SD_DAMAGE_WINDOW_FRAMES,
    LiveBCAgent,
    _call_menu_helper,
    _get_action_id,
    _menu_helper_is_instance_method,
    _opp_css_ready,
    _resolve_enum_by_name,
    _safe_stop_console,
    apply_action_to_controller,
)
from src.model import build_model
from src.rl_model import MeleeActorCritic

LEDGE_ACTION_IDS = tuple(
    int(getattr(melee.Action, name).value)
    for name in ("EDGE_CATCHING", "EDGE_HANGING")
    if hasattr(melee.Action, name)
)


@torch.no_grad()
def compute_ref_hx_starts(
    ref_model: torch.nn.Module,
    episode: Dict[str, Any],
    chunk_len: int,
    use_opp_char: bool,
    use_self_char: bool,
    use_prev_action: bool,
    ref_proj_dim: int,
) -> Dict[int, np.ndarray]:
    """Compute exact chunk-start hidden states for frozen BC reference via vectorized post-match GRU passes."""
    n_frames = len(episode["cont"])
    ref_hx_starts: Dict[int, np.ndarray] = {}
    ref_hidden: Optional[torch.Tensor] = None
    num_layers = int(ref_model.trunk.num_layers)  # type: ignore[union-attr]
    hidden_dim = int(ref_model.trunk.hidden_dim)  # type: ignore[union-attr]

    for s in range(0, n_frames, int(chunk_len)):
        if ref_hidden is None:
            ref_hx_starts[s] = np.zeros((num_layers, hidden_dim), dtype=np.float32)
        else:
            ref_hx_starts[s] = ref_hidden[:, 0, :].cpu().numpy().copy()

        e = min(n_frames, s + int(chunk_len))
        if e >= n_frames:
            # Last chunk: no subsequent chunk needs the post-chunk hidden state
            break

        cont_t = torch.from_numpy(episode["cont"][s:e]).unsqueeze(0).to(dtype=torch.float32)
        sa_t = torch.from_numpy(episode["self_action"][s:e]).unsqueeze(0).to(dtype=torch.long)
        oa_t = torch.from_numpy(episode["opp_action"][s:e]).unsqueeze(0).to(dtype=torch.long)
        st_t = torch.from_numpy(episode["stage_idx"][s:e]).unsqueeze(0).to(dtype=torch.long)
        oc_t = torch.from_numpy(episode["opp_char"][s:e]).unsqueeze(0).to(dtype=torch.long) if use_opp_char else None
        sc_t = torch.from_numpy(episode["self_char"][s:e]).unsqueeze(0).to(dtype=torch.long) if use_self_char else None
        pm_t = torch.from_numpy(episode["prev_main"][s:e]).unsqueeze(0).to(dtype=torch.long) if use_prev_action else None
        pc_t = torch.from_numpy(episode["prev_cstick"][s:e]).unsqueeze(0).to(dtype=torch.long) if use_prev_action else None
        pb_t = (
            torch.from_numpy(episode["prev_buttons"][s:e]).unsqueeze(0).to(dtype=torch.float32)
            if use_prev_action
            else None
        )
        proj_t = (
            torch.from_numpy(episode["proj"][s:e]).unsqueeze(0).to(dtype=torch.float32)
            if (ref_proj_dim > 0 and "proj" in episode)
            else None
        )
        _, ref_hidden = ref_model.encode_and_trunk(  # type: ignore[operator]
            cont_t,
            sa_t,
            oa_t,
            st_t,
            opp_char=oc_t,
            self_char=sc_t,
            prev_main=pm_t,
            prev_cstick=pc_t,
            prev_buttons=pb_t,
            proj=proj_t,
            hx=ref_hidden,
            return_hidden=True,
            return_seq=False,
        )
    return ref_hx_starts


def compute_gae_and_chunk(
    episode: Dict[str, Any],
    chunk_len: int = 128,
    gamma: float = 0.997,
    gae_lambda: float = 0.95,
) -> List[Dict[str, np.ndarray]]:
    """Compute Generalized Advantage Estimation on one finished episode and slice into recurrent chunks."""
    rewards = episode["rewards"]  # (T,) float32
    values = episode["values"]  # (T,) float32
    T = len(rewards)
    if T < 4:
        return []

    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = 0.0 if t == T - 1 else float(values[t + 1])
        next_non_term = 0.0 if t == T - 1 else 1.0
        delta = float(rewards[t]) + gamma * next_val * next_non_term - float(values[t])
        last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
        advantages[t] = last_gae
    returns = advantages + values

    chunks: List[Dict[str, np.ndarray]] = []
    hx_all = episode["hx_starts"]  # dict: start_t -> (num_layers, hidden_dim) float32

    for s in range(0, T, int(chunk_len)):
        e = min(T, s + int(chunk_len))
        L = e - s
        if L < 8:
            continue
        pad = int(chunk_len) - L

        def _pad(arr: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
            if pad == 0:
                return arr[s:e]
            shape = (int(chunk_len),) + arr.shape[1:]
            out = np.full(shape, pad_val, dtype=arr.dtype)
            out[:L] = arr[s:e]
            return out

        valid_mask = np.zeros(int(chunk_len), dtype=np.bool_)
        valid_mask[:L] = True

        chunk: Dict[str, np.ndarray] = {
            "cont": _pad(episode["cont"]).astype(np.float16),
            "self_action": _pad(episode["self_action"]),
            "opp_action": _pad(episode["opp_action"]),
            "stage_idx": _pad(episode["stage_idx"]),
            "opp_char": _pad(episode["opp_char"], OPP_CHAR_UNKNOWN),
            "self_char": _pad(episode["self_char"], OPP_CHAR_UNKNOWN),
            "prev_main": _pad(episode["prev_main"]),
            "prev_cstick": _pad(episode["prev_cstick"]),
            "prev_buttons": _pad(episode["prev_buttons"]),
            "act_btn_combo": _pad(episode["act_btn_combo"]),
            "act_btn_vec": _pad(episode["act_btn_vec"]),
            "act_main": _pad(episode["act_main"]),
            "act_cstick": _pad(episode["act_cstick"]),
            "old_logp": _pad(episode["logp"]),
            "old_values": _pad(values),
            "advantages": _pad(advantages),
            "returns": _pad(returns),
            "valid_mask": valid_mask,
            "hx_init": hx_all[s],
            "ref_hx_init": episode["ref_hx_starts"][s],
        }
        if "proj" in episode:
            chunk["proj"] = _pad(episode["proj"]).astype(np.float16)
        chunks.append(chunk)
    return chunks


def collect_episode_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one full ExiAI Dolphin match (vs CPU, Self-Play, SmashBot, or Slippi-AI) and return GAE chunks + telemetry."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"melee\.framedata")

    weights_path = Path(task["weights_path"])
    ref_weights_path = Path(task["ref_weights_path"])
    iso_path = str(task["iso_path"])
    dolphin_path = str(Path(task["dolphin_path"]).expanduser())
    stage = str(task["stage"])
    opponent_type = str(task.get("opponent_type", "cpu")).lower()
    opponent_char = str(task["opponent_char"])
    cpu_level = int(task.get("cpu_level", 9))
    slippi_port = int(task["slippi_port"])
    temperature = float(task.get("temperature", 1.0))
    opp_temperature = float(task.get("opponent_temperature", 1.0))
    chunk_len = int(task.get("chunk_len", 128))
    gamma = float(task.get("gamma", 0.997))
    gae_lambda = float(task.get("gae_lambda", 0.95))
    recovery_bonus = float(task.get("recovery_bonus", 0.0))
    offstage_ad_penalty = float(task.get("offstage_ad_penalty", 0.25))
    low_pct_sd_threshold = float(task.get("low_pct_sd_threshold", 65.0))
    stall_grace_frames = int(task.get("stall_grace_frames", 180))
    stall_penalty = float(task.get("stall_penalty", 0.001))
    max_match_frames = int(task.get("max_match_frames", 18000))
    menu_timeout_sec = float(task.get("menu_timeout_sec", 90.0))
    match_timeout_sec = float(task.get("match_timeout_sec", 220.0))
    opponent_pool_id = task.get("opponent_pool_id")

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    actor = build_model(config)
    actor.load_state_dict(ckpt["model_state_dict"])
    ac = MeleeActorCritic(actor)
    if "value_head_state_dict" in ckpt:
        ac.value_head.load_state_dict(ckpt["value_head_state_dict"])
    ac.eval()

    mcfg = config["model"]
    target_char = config["target_character"].upper()
    char_info = CHARACTER_INFO[target_char]
    max_jumps = int(char_info["max_jumps"])  # type: ignore[arg-type]
    stage_maps = build_stage_maps(config["stages"])
    cont_dim = int(mcfg.get("cont_dim", CONT_DIM_V1))
    proj_dim = int(mcfg.get("proj_dim", 0))
    max_projs = max(0, proj_dim // PROJ_FEAT_PER_ITEM)
    use_opp_char = int(mcfg.get("opp_char_vocab", 0)) > 0
    use_self_char = int(mcfg.get("self_char_vocab", 0)) > 0
    use_prev_action = bool(mcfg.get("use_prev_action", False))
    num_main = int(mcfg.get("num_main_classes", len(MAIN_STICK_CENTROIDS_V1)))
    stick_centroids = (
        np.asarray(mcfg["stick_centroids"], dtype=np.float32)
        if mcfg.get("stick_centroids") is not None
        else MAIN_STICK_CENTROIDS_V1.copy()
    )

    if opponent_type == "smashbot":
        opponent_char = "FOX"
        css_cpu_level = 0
    elif opponent_type in ("selfplay", "slippi_ai"):
        css_cpu_level = 0
    else:
        opponent_type = "cpu"
        css_cpu_level = cpu_level

    self_char_enum = getattr(melee.Character, str(char_info["libmelee_name"]))
    opp_char_enum = _resolve_enum_by_name(melee.Character, opponent_char)
    stage_enum = _resolve_enum_by_name(melee.Stage, stage)

    opp_bc_agent: Optional[LiveBCAgent] = None
    if opponent_type == "selfplay":
        opp_ckpt_path = Path(task["opponent_checkpoint"])
        opp_bc_agent = LiveBCAgent(
            checkpoint_path=opp_ckpt_path,
            sample=True,
            sample_cstick=True,
            sample_buttons=True,
            temperature=opp_temperature,
            gru_window_mode=False,
            device=torch.device("cpu"),
        )

    init_params = inspect.signature(melee.Console.__init__).parameters
    console_kwargs: Dict[str, Any] = {
        "path": dolphin_path,
        "slippi_port": slippi_port,
        "fullscreen": False,
        "disable_audio": True,
        "save_replays": False,
        "gfx_backend": "Null",
        "blocking_input": True,
        "tmp_home_directory": True,
    }
    if "use_exi_inputs" in init_params:
        console_kwargs["copy_home_directory"] = False
        console_kwargs["use_exi_inputs"] = True
    if "enable_ffw" in init_params:
        console_kwargs["enable_ffw"] = True
    if "emulation_speed" in init_params:
        console_kwargs["emulation_speed"] = 0.0

    console = melee.Console(**console_kwargs)
    controller_self = melee.Controller(console=console, port=1)
    controller_opp = melee.Controller(console=console, port=2)
    use_inst_mh = _menu_helper_is_instance_method()
    mh_self = melee.MenuHelper() if use_inst_mh else None
    mh_opp = melee.MenuHelper() if use_inst_mh else None

    smashbot_opp = None
    if opponent_type == "smashbot":
        from src.smashbot_adapter import SmashBotOpponent

        smashbot_dir = Path(task["smashbot_dir"])
        smashbot_diff = int(task.get("smashbot_difficulty", 4))
        smashbot_opp = SmashBotOpponent(
            console=console,
            controller=controller_opp,
            smashbot_dir=smashbot_dir,
            port=2,
            opponent_port=1,
            difficulty=smashbot_diff,
        )

    slippi_ai_opp = None
    if opponent_type == "slippi_ai":
        from src.slippi_ai_adapter import SlippiAIOpponent

        slippi_ai_temp = float(task.get("slippi_ai_temperature", opp_temperature))
        slippi_ai_opp = SlippiAIOpponent(
            controller=controller_opp,
            model_path=Path(task["slippi_ai_model"]),
            port=2,
            opponent_port=1,
            console_delay=0,
            temperature=slippi_ai_temp,
            num_threads=1,
            slippi_ai_repo=Path(task["slippi_ai_repo"]) if task.get("slippi_ai_repo") else None,
        )

    # Trajectory buffers
    buf_cont: List[np.ndarray] = []
    buf_proj: List[np.ndarray] = []
    buf_sa: List[int] = []
    buf_oa: List[int] = []
    buf_st: List[int] = []
    buf_oc: List[int] = []
    buf_sc: List[int] = []
    buf_pm: List[int] = []
    buf_pc: List[int] = []
    buf_pb: List[np.ndarray] = []
    buf_act_combo: List[int] = []
    buf_act_vec: List[np.ndarray] = []
    buf_act_main: List[int] = []
    buf_act_cstick: List[int] = []
    buf_logp: List[float] = []
    buf_val: List[float] = []
    buf_rew: List[float] = []
    hx_starts: Dict[int, np.ndarray] = {}

    hidden: Optional[torch.Tensor] = None
    prev_self_pos: Optional[Tuple[float, float]] = None
    prev_opp_pos: Optional[Tuple[float, float]] = None
    prev_main = num_main
    prev_cstick = len(CSTICK_CENTROIDS)
    prev_buttons = np.zeros(len(BUTTON_NAMES), dtype=np.float32)

    active_started = False
    last_self_stocks = 4
    last_opp_stocks = 4
    prev_self_pct = 0.0
    prev_opp_pct = 0.0
    prev_self_y = 0.0
    prev_self_action = -1
    damage_dealt = 0.0
    damage_taken = 0.0
    self_destructs = 0
    air_dodge_entries = 0
    offstage_air_dodge_entries = 0
    recoveries = 0
    was_hit_offstage = False
    last_self_damaged_frame: Optional[int] = None
    frames_since_any_damage = 0
    menu_start = time.monotonic()
    match_start: Optional[float] = None
    status = "ok"

    try:
        run_params = inspect.signature(console.run).parameters
        run_kwargs: Dict[str, Any] = {"iso_path": iso_path}
        if "platform" in run_params:
            run_kwargs["platform"] = "headless"
        console.run(**run_kwargs)

        if not console.connect() or not controller_self.connect() or not controller_opp.connect():
            return {"status": "connect_error", "chunks": [], "stats": {}}

        while True:
            now = time.monotonic()
            if not active_started and (now - menu_start) > menu_timeout_sec:
                status = "menu_timeout"
                break
            if active_started and match_start is not None and (now - match_start) > match_timeout_sec:
                status = "wall_timeout"
                break

            gamestate = console.step()
            if gamestate is None:
                continue

            if gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                cur_frame = int(getattr(gamestate, "frame", -123))
                if cur_frame < 0 or 1 not in gamestate.players or 2 not in gamestate.players:
                    hidden = None
                    prev_self_pos = None
                    prev_opp_pos = None
                    prev_main = num_main
                    prev_cstick = len(CSTICK_CENTROIDS)
                    prev_buttons = np.zeros(len(BUTTON_NAMES), dtype=np.float32)
                    controller_self.release_all()
                    if slippi_ai_opp is not None:
                        # Slippi-AI must step from frame -123 so its parser & reaction-delay queue initialize properly
                        slippi_ai_opp.act(gamestate)
                    elif opp_bc_agent is not None:
                        opp_bc_agent.reset()
                        controller_opp.release_all()
                    elif smashbot_opp is not None:
                        controller_opp.release_all()
                    continue

                me = gamestate.players[1]
                opp = gamestate.players[2]
                cs, co = int(me.stock), int(opp.stock)
                csp, cop = float(me.percent), float(opp.percent)
                csa = _get_action_id(me)
                sx, sy = get_player_xy(me)
                raw_stage = getattr(gamestate, "stage", None)
                stage_val = int(raw_stage.value) if hasattr(raw_stage, "value") else int(raw_stage or 0)
                cur_stage_idx = int(stage_maps["libmelee_to_idx"].get(stage_val, 0))
                stage_edge_x = float(stage_maps["idx_to_edge_x"][cur_stage_idx])
                is_offstage = abs(sx) > stage_edge_x

                step_rew = 0.0
                if not active_started:
                    active_started = True
                    match_start = time.monotonic()
                    last_self_stocks, last_opp_stocks = cs, co
                    prev_self_pct, prev_opp_pct = csp, cop
                    prev_self_y = sy
                    prev_self_action = csa
                    last_self_damaged_frame = None
                    was_hit_offstage = False
                    frames_since_any_damage = 0
                else:
                    any_dmg = False
                    if co == last_opp_stocks and cop > prev_opp_pct:
                        d_dealt = cop - prev_opp_pct
                        damage_dealt += d_dealt
                        step_rew += 0.010 * d_dealt
                        any_dmg = True
                    if cs == last_self_stocks and csp > prev_self_pct:
                        d_taken = csp - prev_self_pct
                        damage_taken += d_taken
                        step_rew -= 0.006 * d_taken
                        if d_taken > 0.01:
                            last_self_damaged_frame = cur_frame
                            any_dmg = True
                    if co < last_opp_stocks:
                        step_rew += 1.00 * (last_opp_stocks - co)
                        any_dmg = True
                    if cs < last_self_stocks:
                        dropped = last_self_stocks - cs
                        unforced_sd = (
                            last_self_damaged_frame is None
                            or (cur_frame - last_self_damaged_frame) > SD_DAMAGE_WINDOW_FRAMES
                        )
                        low_pct_bottom_fall = (prev_self_pct < low_pct_sd_threshold) and (prev_self_y < -35.0)
                        is_sd = unforced_sd or low_pct_bottom_fall
                        if is_sd:
                            self_destructs += dropped
                            step_rew -= 1.50 * dropped
                        else:
                            step_rew -= 1.00 * dropped
                        last_self_damaged_frame = None
                        was_hit_offstage = False
                        any_dmg = True
                    else:
                        recently_hit = (
                            last_self_damaged_frame is not None
                            and (cur_frame - last_self_damaged_frame) <= SD_DAMAGE_WINDOW_FRAMES
                        )
                        if is_offstage and recently_hit:
                            was_hit_offstage = True
                        elif was_hit_offstage:
                            landed_onstage = bool(getattr(me, "on_ground", False)) and not is_offstage
                            grabbed_ledge = csa in LEDGE_ACTION_IDS
                            if landed_onstage or grabbed_ledge:
                                if recovery_bonus > 0.0:
                                    step_rew += recovery_bonus
                                recoveries += 1
                                was_hit_offstage = False

                    # Surgical offstage-only air-dodge penalty: suppresses offstage panic ADs without killing wavedashing!
                    if csa == AIRDODGE_ACTION_ID and prev_self_action != AIRDODGE_ACTION_ID:
                        air_dodge_entries += 1
                        if is_offstage:
                            offstage_air_dodge_entries += 1
                            if offstage_ad_penalty > 0.0:
                                step_rew -= offstage_ad_penalty

                    if any_dmg:
                        frames_since_any_damage = 0
                    else:
                        frames_since_any_damage += 1
                        if frames_since_any_damage > stall_grace_frames:
                            step_rew -= stall_penalty

                    if buf_rew:
                        buf_rew[-1] += step_rew

                    last_self_stocks, last_opp_stocks = cs, co
                    prev_self_pct, prev_opp_pct = csp, cop
                    prev_self_y = sy
                    prev_self_action = csa

                if last_self_stocks <= 0 or last_opp_stocks <= 0 or len(buf_cont) >= max_match_frames:
                    if buf_rew:
                        if last_opp_stocks <= 0 and last_self_stocks > 0:
                            buf_rew[-1] += 0.50
                        elif last_self_stocks <= 0:
                            buf_rew[-1] -= 0.25
                        else:
                            # Timeout: discourage stalling even when ahead on stocks
                            if last_self_stocks > last_opp_stocks:
                                buf_rew[-1] += 0.10
                            else:
                                buf_rew[-1] -= 0.50
                    break

                # Encode Port 1 BEFORE Port-2 opponent acts
                encoded = encode_libmelee_frame(
                    gamestate=gamestate,
                    self_port=1,
                    opp_port=2,
                    stage_maps=stage_maps,
                    max_jumps=max_jumps,
                    fallback_stage_idx=0,
                    prev_self_pos=prev_self_pos,
                    prev_opp_pos=prev_opp_pos,
                    cont_dim=cont_dim,
                    return_opp_char=use_opp_char,
                )
                prev_self_pos = get_player_xy(me)
                prev_opp_pos = get_player_xy(opp)

                if use_opp_char:
                    cont_f, sa_f, oa_f, st_f, oc_f = encoded  # type: ignore[misc]
                else:
                    cont_f, sa_f, oa_f, st_f = encoded  # type: ignore[misc]
                    oc_f = OPP_CHAR_UNKNOWN
                sc_f = get_player_char_id(me) if use_self_char else OPP_CHAR_UNKNOWN

                step_idx = len(buf_cont)
                if step_idx % chunk_len == 0:
                    if hidden is None:
                        hx_starts[step_idx] = np.zeros((ac.actor.trunk.num_layers, ac.actor.trunk.hidden_dim), dtype=np.float32)
                    else:
                        hx_starts[step_idx] = hidden[:, 0, :].cpu().numpy().copy()

                cont_t = torch.from_numpy(cont_f).view(1, 1, -1)
                sa_t = torch.tensor([[sa_f]], dtype=torch.long)
                oa_t = torch.tensor([[oa_f]], dtype=torch.long)
                st_t = torch.tensor([[st_f]], dtype=torch.long)
                oc_t = torch.tensor([[oc_f]], dtype=torch.long) if use_opp_char else None
                sc_t = torch.tensor([[sc_f]], dtype=torch.long) if use_self_char else None
                pm_t = torch.tensor([[prev_main]], dtype=torch.long) if use_prev_action else None
                pc_t = torch.tensor([[prev_cstick]], dtype=torch.long) if use_prev_action else None
                pb_t = torch.from_numpy(prev_buttons).view(1, 1, -1) if use_prev_action else None
                proj_f = (
                    encode_libmelee_projectiles(gamestate, self_port=1, max_projectiles=max_projs)
                    if proj_dim > 0
                    else None
                )
                proj_t = torch.from_numpy(proj_f).view(1, 1, -1) if proj_f is not None else None

                btn_idx, btn_cond_t, main_cls, cstick_cls, logp, val, hidden = ac.act_step(
                    cont_t,
                    sa_t,
                    oa_t,
                    st_t,
                    opp_char=oc_t,
                    self_char=sc_t,
                    prev_main=pm_t,
                    prev_cstick=pc_t,
                    prev_buttons=pb_t,
                    proj=proj_t,
                    hx=hidden,
                    temperature=temperature,
                )

                btn_vec_np = btn_cond_t.numpy().astype(np.float32)
                buf_cont.append(cont_f)
                if proj_f is not None:
                    buf_proj.append(proj_f)
                buf_sa.append(int(sa_f))
                buf_oa.append(int(oa_f))
                buf_st.append(int(st_f))
                buf_oc.append(int(oc_f))
                buf_sc.append(int(sc_f))
                buf_pm.append(int(prev_main))
                buf_pc.append(int(prev_cstick))
                buf_pb.append(prev_buttons.copy())
                buf_act_combo.append(int(btn_idx))
                buf_act_vec.append(btn_vec_np)
                buf_act_main.append(int(main_cls))
                buf_act_cstick.append(int(cstick_cls))
                buf_logp.append(float(logp))
                buf_val.append(float(val))
                buf_rew.append(0.0)

                prev_main = int(main_cls)
                prev_cstick = int(cstick_cls)
                prev_buttons = btn_vec_np

                decoded = decode_controller(main_cls, cstick_cls, btn_vec_np > 0.5, main_centroids=stick_centroids)
                apply_action_to_controller(controller_self, decoded, flush=False)

                if opp_bc_agent is not None:
                    opp_decoded = opp_bc_agent.step(gamestate, self_port=2, opp_port=1)
                    apply_action_to_controller(controller_opp, opp_decoded, flush=False)
                elif smashbot_opp is not None:
                    smashbot_opp.act(gamestate)
                elif slippi_ai_opp is not None:
                    slippi_ai_opp.act(gamestate)
            else:
                if active_started:
                    break
                if slippi_ai_opp is not None:
                    slippi_ai_opp.reset_for_new_match()
                opp_ready = _opp_css_ready(gamestate, 2, opp_char_enum, css_cpu_level)
                _call_menu_helper(mh_self, gamestate, controller_self, self_char_enum, stage_enum, 0, 0, autostart=opp_ready)
                _call_menu_helper(mh_opp, gamestate, controller_opp, opp_char_enum, stage_enum, css_cpu_level, 1, autostart=False)
    finally:
        _safe_stop_console(console)

    n_frames = len(buf_cont)
    elapsed = round(time.monotonic() - match_start, 2) if match_start is not None else 0.0
    speed_x = round((n_frames / 60.0) / max(elapsed, 1e-6), 2) if n_frames > 0 else 0.0
    if n_frames < 30:
        return {"status": status if status != "ok" else "too_short", "chunks": [], "stats": {}}

    episode = {
        "cont": np.stack(buf_cont, axis=0).astype(np.float32),
        "self_action": np.array(buf_sa, dtype=np.int16),
        "opp_action": np.array(buf_oa, dtype=np.int16),
        "stage_idx": np.array(buf_st, dtype=np.int8),
        "opp_char": np.array(buf_oc, dtype=np.int8),
        "self_char": np.array(buf_sc, dtype=np.int8),
        "prev_main": np.array(buf_pm, dtype=np.int8),
        "prev_cstick": np.array(buf_pc, dtype=np.int8),
        "prev_buttons": np.stack(buf_pb, axis=0).astype(np.uint8),
        "act_btn_combo": np.array(buf_act_combo, dtype=np.int8),
        "act_btn_vec": np.stack(buf_act_vec, axis=0).astype(np.uint8),
        "act_main": np.array(buf_act_main, dtype=np.int8),
        "act_cstick": np.array(buf_act_cstick, dtype=np.int8),
        "logp": np.array(buf_logp, dtype=np.float32),
        "values": np.array(buf_val, dtype=np.float32),
        "rewards": np.array(buf_rew, dtype=np.float32),
        "hx_starts": hx_starts,
    }
    if proj_dim > 0:
        episode["proj"] = np.stack(buf_proj, axis=0).astype(np.float32)

    # Vectorized post-match pass for frozen BC reference hidden states (removes 1 full GRU call per live frame!)
    ref_ckpt = torch.load(ref_weights_path, map_location="cpu", weights_only=False)
    ref_model = build_model(ref_ckpt["config"])
    ref_model.load_state_dict(ref_ckpt["model_state_dict"])
    ref_model.eval()
    ref_proj_dim = int(ref_ckpt["config"]["model"].get("proj_dim", 0))
    episode["ref_hx_starts"] = compute_ref_hx_starts(
        ref_model=ref_model,
        episode=episode,
        chunk_len=chunk_len,
        use_opp_char=use_opp_char,
        use_self_char=use_self_char,
        use_prev_action=use_prev_action,
        ref_proj_dim=ref_proj_dim,
    )
    chunks = compute_gae_and_chunk(episode, chunk_len=chunk_len, gamma=gamma, gae_lambda=gae_lambda)
    mins = max(n_frames / 3600.0, 1e-6)
    won_ko = last_opp_stocks <= 0 and last_self_stocks > 0
    won_timeout = (
        len(buf_cont) >= max_match_frames
        and last_self_stocks > 0
        and last_opp_stocks > 0
        and (
            last_self_stocks > last_opp_stocks
            or (last_self_stocks == last_opp_stocks and prev_self_pct < prev_opp_pct)
        )
    )
    stats = {
        "stage": stage,
        "opponent_type": opponent_type,
        "opponent_char": opponent_char,
        "opponent_pool_id": opponent_pool_id,
        "cpu_level": cpu_level if opponent_type == "cpu" else 0,
        "stocks_taken": max(0, 4 - last_opp_stocks),
        "stocks_lost": max(0, 4 - last_self_stocks),
        "win": int(won_ko or won_timeout),
        "damage_dealt": round(damage_dealt, 1),
        "damage_taken": round(damage_taken, 1),
        "self_destructs": int(self_destructs),
        "recoveries": int(recoveries),
        "air_dodges_per_min": round(air_dodge_entries / mins, 2),
        "offstage_ad_per_min": round(offstage_air_dodge_entries / mins, 2),
        "frames": n_frames,
        "total_reward": round(float(episode["rewards"].sum()), 4),
        "elapsed_sec": elapsed,
        "effective_speed_x": speed_x,
        "smashbot_errors": int(smashbot_opp.error_count) if smashbot_opp is not None else 0,
        "slippi_ai_errors": int(slippi_ai_opp.error_count) if slippi_ai_opp is not None else 0,
        "status": status,
    }
    return {"status": status, "chunks": chunks, "stats": stats}
