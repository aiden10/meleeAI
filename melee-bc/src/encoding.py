"""Shared v2 feature normalization (28 cont + opp_char) and controller quantization/decoding."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from src.constants import (
    BTN_A,
    BTN_B,
    BTN_L,
    BTN_R,
    BTN_X,
    BTN_Y,
    BTN_Z,
    BUTTON_NAMES,
    CONT_DIM,
    CONT_DIM_V1,
    CSTICK_CENTROIDS,
    MAIN_STICK_CENTROIDS_V1,
    NEUTRAL_STICK_RADIUS,
    OPP_ACTION_MAX,
    OPP_CHAR_MAX_VALID,
    OPP_CHAR_UNKNOWN,
    SELF_ACTION_MAX,
    TRIGGER_THRESHOLD,
)

MAX_STEP_POS_DELTA = 20.0
VEL_CLIP = 15.0


def compute_finite_diff_velocities(
    x: np.ndarray,
    y: np.ndarray,
    on_ground: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute finite-difference velocities uniformly for both .slp and live libmelee."""
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    dx = np.zeros_like(xf, dtype=np.float32)
    dy = np.zeros_like(yf, dtype=np.float32)
    if xf.shape[0] > 1:
        dx[1:] = xf[1:] - xf[:-1]
        dy[1:] = yf[1:] - yf[:-1]

    dx = np.where(np.abs(dx) > MAX_STEP_POS_DELTA, np.float32(0.0), dx)
    dy = np.where(np.abs(dy) > MAX_STEP_POS_DELTA, np.float32(0.0), dy)
    dx = np.clip(dx, -VEL_CLIP, VEL_CLIP)
    dy = np.clip(dy, -VEL_CLIP, VEL_CLIP)

    grounded = np.asarray(on_ground, dtype=np.float32) > 0.5
    speed_ground_x = np.where(grounded, dx, np.float32(0.0))
    speed_air_x = np.where(~grounded, dx, np.float32(0.0))
    return speed_air_x, speed_ground_x, dy


def _single_step_velocity(
    cur_x: float,
    cur_y: float,
    prev_pos: Optional[Tuple[float, float]],
    on_ground: bool,
) -> Tuple[float, float, float]:
    if prev_pos is None:
        return 0.0, 0.0, 0.0
    dx = float(cur_x) - float(prev_pos[0])
    dy = float(cur_y) - float(prev_pos[1])
    if abs(dx) > MAX_STEP_POS_DELTA:
        dx = 0.0
    else:
        dx = float(np.clip(dx, -VEL_CLIP, VEL_CLIP))
    if abs(dy) > MAX_STEP_POS_DELTA:
        dy = 0.0
    else:
        dy = float(np.clip(dy, -VEL_CLIP, VEL_CLIP))
    if on_ground:
        return 0.0, dx, dy
    return dx, 0.0, dy


def clamp_opp_char_ids(raw_ids: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_ids, dtype=np.int64)
    valid = (arr >= 0) & (arr <= OPP_CHAR_MAX_VALID)
    return np.where(valid, arr, OPP_CHAR_UNKNOWN).astype(np.int8)


def encode_frame_arrays(
    self_x: np.ndarray,
    self_y: np.ndarray,
    self_percent: np.ndarray,
    self_stocks: np.ndarray,
    self_shield: np.ndarray,
    self_action_frame: np.ndarray,
    self_speed_air_x: np.ndarray,
    self_speed_ground_x: np.ndarray,
    self_speed_y: np.ndarray,
    self_jumps_left: np.ndarray,
    self_facing: np.ndarray,
    self_on_ground: np.ndarray,
    self_invuln: np.ndarray,
    self_state: np.ndarray,
    opp_x: np.ndarray,
    opp_y: np.ndarray,
    opp_percent: np.ndarray,
    opp_stocks: np.ndarray,
    opp_shield: np.ndarray,
    opp_action_frame: np.ndarray,
    opp_speed_air_x: np.ndarray,
    opp_speed_ground_x: np.ndarray,
    opp_speed_y: np.ndarray,
    opp_facing: np.ndarray,
    opp_on_ground: np.ndarray,
    opp_invuln: np.ndarray,
    opp_state: np.ndarray,
    stage_idx: int,
    stage_edge_x: float,
    max_jumps: int = 2,
    opp_jumps_left: Optional[np.ndarray] = None,
    cont_dim: int = CONT_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode aligned per-frame arrays into normalized model inputs.

    Returns:
        cont: (N, cont_dim) float32 (28 for v2, 25 for legacy v1)
        self_action: (N,) int16 clamped to [0, 399]
        opp_action: (N,) int16 clamped to [0, 341]
        stage_idx_arr: (N,) int8
    """
    n = len(self_x)
    cont = np.empty((n, cont_dim), dtype=np.float32)

    sx = np.asarray(self_x, dtype=np.float32)
    sy = np.asarray(self_y, dtype=np.float32)
    ox = np.asarray(opp_x, dtype=np.float32)
    oy = np.asarray(opp_y, dtype=np.float32)
    s_af = np.asarray(self_action_frame, dtype=np.float32)

    cont[:, 0] = sx / 100.0
    cont[:, 1] = sy / 100.0
    cont[:, 2] = np.asarray(self_percent, dtype=np.float32) / 100.0
    cont[:, 3] = np.asarray(self_stocks, dtype=np.float32) / 4.0
    cont[:, 4] = np.asarray(self_shield, dtype=np.float32) / 60.0
    cont[:, 5] = np.clip(s_af, 0.0, 120.0) / 60.0
    cont[:, 6] = np.asarray(self_speed_air_x, dtype=np.float32) / 5.0
    cont[:, 7] = np.asarray(self_speed_ground_x, dtype=np.float32) / 5.0
    cont[:, 8] = np.asarray(self_speed_y, dtype=np.float32) / 5.0
    cont[:, 9] = np.clip(np.asarray(self_jumps_left, dtype=np.float32), 0.0, float(max_jumps)) / float(max_jumps)
    cont[:, 10] = np.asarray(self_facing, dtype=np.float32)
    cont[:, 11] = np.asarray(self_on_ground, dtype=np.float32)
    cont[:, 12] = np.asarray(self_invuln, dtype=np.float32)
    cont[:, 13] = (np.abs(sx) > float(stage_edge_x)).astype(np.float32)

    cont[:, 14] = (ox - sx) / 100.0
    cont[:, 15] = (oy - sy) / 100.0
    cont[:, 16] = np.asarray(opp_percent, dtype=np.float32) / 100.0
    cont[:, 17] = np.asarray(opp_stocks, dtype=np.float32) / 4.0
    cont[:, 18] = np.asarray(opp_shield, dtype=np.float32) / 60.0
    cont[:, 19] = np.clip(np.asarray(opp_action_frame, dtype=np.float32), 0.0, 120.0) / 60.0
    cont[:, 20] = (
        np.asarray(opp_speed_air_x, dtype=np.float32)
        + np.asarray(opp_speed_ground_x, dtype=np.float32)
    ) / 5.0
    cont[:, 21] = np.asarray(opp_speed_y, dtype=np.float32) / 5.0
    cont[:, 22] = np.asarray(opp_facing, dtype=np.float32)
    cont[:, 23] = np.asarray(opp_on_ground, dtype=np.float32)
    cont[:, 24] = np.asarray(opp_invuln, dtype=np.float32)

    if cont_dim >= CONT_DIM:
        o_jumps = (
            np.asarray(opp_jumps_left, dtype=np.float32)
            if opp_jumps_left is not None
            else np.zeros(n, dtype=np.float32)
        )
        cont[:, 25] = np.clip(s_af, 0.0, 15.0) / 15.0
        cont[:, 26] = np.clip(o_jumps, 0.0, 6.0) / 6.0
        cont[:, 27] = (np.abs(ox) > float(stage_edge_x)).astype(np.float32)

    self_action = np.clip(np.asarray(self_state, dtype=np.int64), 0, SELF_ACTION_MAX).astype(np.int16)
    opp_action = np.clip(np.asarray(opp_state, dtype=np.int64), 0, OPP_ACTION_MAX).astype(np.int16)
    stage_idx_arr = np.full((n,), stage_idx, dtype=np.int8)
    return cont, self_action, opp_action, stage_idx_arr


def _get_action_value(player_state: object) -> int:
    action = getattr(player_state, "action", 0)
    return int(getattr(action, "value", action))


def get_player_char_id(player_state: object) -> int:
    """Read internal character ID [0..26] (27 fallback) from a libmelee PlayerState."""
    ch = getattr(player_state, "character", OPP_CHAR_UNKNOWN)
    val = int(getattr(ch, "value", ch))
    return val if 0 <= val <= OPP_CHAR_MAX_VALID else OPP_CHAR_UNKNOWN


def _get_char_value(player_state: object) -> int:
    return get_player_char_id(player_state)


def get_player_xy(player_state: object) -> Tuple[float, float]:
    """Read (x, y) across both libmelee <=0.40 (.x/.y) and >=0.45 (.position.x/.position.y)."""
    pos = getattr(player_state, "position", None)
    if pos is not None:
        return float(pos.x), float(pos.y)
    return float(getattr(player_state, "x")), float(getattr(player_state, "y"))


def encode_libmelee_frame(
    gamestate: object,
    self_port: int,
    opp_port: int,
    stage_maps: Dict[str, object],
    max_jumps: int = 2,
    fallback_stage_idx: int = 0,
    prev_self_pos: Optional[Tuple[float, float]] = None,
    prev_opp_pos: Optional[Tuple[float, float]] = None,
    cont_dim: int = CONT_DIM_V1,
    return_opp_char: bool = False,
) -> Union[Tuple[np.ndarray, int, int, int], Tuple[np.ndarray, int, int, int, int]]:
    """Encode a single live libmelee GameState using exact finite-diff velocity parity."""
    me = gamestate.players[self_port]
    opp = gamestate.players[opp_port]
    me_x, me_y = get_player_xy(me)
    opp_x, opp_y = get_player_xy(opp)

    stage_obj = getattr(gamestate, "stage", None)
    stage_val = int(getattr(stage_obj, "value", stage_obj)) if stage_obj is not None else -1
    libmelee_to_idx: Dict[int, int] = stage_maps["libmelee_to_idx"]  # type: ignore[assignment]
    idx_to_edge_x: Dict[int, float] = stage_maps["idx_to_edge_x"]  # type: ignore[assignment]
    stage_idx = libmelee_to_idx.get(stage_val, fallback_stage_idx)
    edge_x = idx_to_edge_x[stage_idx]

    me_invuln = 1.0 if (getattr(me, "invulnerable", False) or getattr(me, "invulnerability_left", 0) > 0) else 0.0
    opp_invuln = 1.0 if (getattr(opp, "invulnerable", False) or getattr(opp, "invulnerability_left", 0) > 0) else 0.0

    me_air_vx, me_gnd_vx, me_vy = _single_step_velocity(me_x, me_y, prev_self_pos, bool(me.on_ground))
    opp_air_vx, opp_gnd_vx, opp_vy = _single_step_velocity(opp_x, opp_y, prev_opp_pos, bool(opp.on_ground))

    cont, self_act, opp_act, stage_arr = encode_frame_arrays(
        self_x=np.array([me_x], dtype=np.float32),
        self_y=np.array([me_y], dtype=np.float32),
        self_percent=np.array([me.percent], dtype=np.float32),
        self_stocks=np.array([me.stock], dtype=np.float32),
        self_shield=np.array([me.shield_strength], dtype=np.float32),
        self_action_frame=np.array([max(0.0, float(me.action_frame) - 1.0)], dtype=np.float32),
        self_speed_air_x=np.array([me_air_vx], dtype=np.float32),
        self_speed_ground_x=np.array([me_gnd_vx], dtype=np.float32),
        self_speed_y=np.array([me_vy], dtype=np.float32),
        self_jumps_left=np.array([me.jumps_left], dtype=np.float32),
        self_facing=np.array([1.0 if me.facing else 0.0], dtype=np.float32),
        self_on_ground=np.array([1.0 if me.on_ground else 0.0], dtype=np.float32),
        self_invuln=np.array([me_invuln], dtype=np.float32),
        self_state=np.array([_get_action_value(me)], dtype=np.int64),
        opp_x=np.array([opp_x], dtype=np.float32),
        opp_y=np.array([opp_y], dtype=np.float32),
        opp_percent=np.array([opp.percent], dtype=np.float32),
        opp_stocks=np.array([opp.stock], dtype=np.float32),
        opp_shield=np.array([opp.shield_strength], dtype=np.float32),
        opp_action_frame=np.array([max(0.0, float(opp.action_frame) - 1.0)], dtype=np.float32),
        opp_speed_air_x=np.array([opp_air_vx], dtype=np.float32),
        opp_speed_ground_x=np.array([opp_gnd_vx], dtype=np.float32),
        opp_speed_y=np.array([opp_vy], dtype=np.float32),
        opp_facing=np.array([1.0 if opp.facing else 0.0], dtype=np.float32),
        opp_on_ground=np.array([1.0 if opp.on_ground else 0.0], dtype=np.float32),
        opp_invuln=np.array([opp_invuln], dtype=np.float32),
        opp_state=np.array([_get_action_value(opp)], dtype=np.int64),
        stage_idx=stage_idx,
        stage_edge_x=edge_x,
        max_jumps=max_jumps,
        opp_jumps_left=np.array([opp.jumps_left], dtype=np.float32),
        cont_dim=cont_dim,
    )
    if return_opp_char:
        return cont[0], int(self_act[0]), int(opp_act[0]), int(stage_arr[0]), _get_char_value(opp)
    return cont[0], int(self_act[0]), int(opp_act[0]), int(stage_arr[0])


def quantize_main_stick(
    x: np.ndarray,
    y: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    neutral_radius: float = NEUTRAL_STICK_RADIUS,
) -> np.ndarray:
    """Quantize analog stick coordinates in [-1, 1] by neutral deadzone + nearest Euclidean centroid."""
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    orig_shape = xf.shape
    xf_flat = xf.reshape(-1)
    yf_flat = yf.reshape(-1)

    c_table = np.asarray(centroids if centroids is not None else MAIN_STICK_CENTROIDS_V1, dtype=np.float32)
    non_neutral_c = c_table[1:]  # (K-1, 2)

    out = np.zeros(xf_flat.shape[0], dtype=np.int8)
    r = np.hypot(xf_flat, yf_flat)
    active_idx = np.flatnonzero(r >= neutral_radius)
    if active_idx.size > 0:
        cx = non_neutral_c[:, 0][None, :]
        cy = non_neutral_c[:, 1][None, :]
        chunk = 50_000
        for s in range(0, active_idx.size, chunk):
            sub = active_idx[s : s + chunk]
            dx = xf_flat[sub, None] - cx
            dy = yf_flat[sub, None] - cy
            nearest = np.argmin(dx * dx + dy * dy, axis=1).astype(np.int8) + 1
            out[sub] = nearest
    return out.reshape(orig_shape)


def quantize_cstick(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Quantize C-stick coordinates in [-1, 1] into 5 discrete classes."""
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    r = np.hypot(xf, yf)
    angles_deg = np.degrees(np.arctan2(yf, xf))
    quadrant = (np.floor(((angles_deg + 45.0) % 360.0) / 90.0).astype(np.int8)) % 4

    out = np.zeros(xf.shape, dtype=np.int8)
    active = r >= 0.5
    out[active] = (1 + quadrant[active]).astype(np.int8)
    return out


def encode_buttons(
    buttons_physical: np.ndarray,
    trigger_l: np.ndarray,
    trigger_r: np.ndarray,
    trigger_threshold: float = TRIGGER_THRESHOLD,
) -> np.ndarray:
    """Encode Slippi pre-frame buttons + physical triggers into (N, 5) uint8 [A, B, Jump, Z, Shield].

    Digital-only Shield rule (v2): L/R digital clicks or physical analog trigger > 0.85,
    filtering out light-press L-cancels.
    """
    phys = np.asarray(buttons_physical, dtype=np.uint32)
    tl = np.asarray(trigger_l, dtype=np.float32)
    tr = np.asarray(trigger_r, dtype=np.float32)

    a = (phys & BTN_A) != 0
    b = (phys & BTN_B) != 0
    jump = (phys & (BTN_X | BTN_Y)) != 0
    z = (phys & BTN_Z) != 0
    shield = ((phys & (BTN_L | BTN_R)) != 0) | (tl > trigger_threshold) | (tr > trigger_threshold)

    return np.stack([a, b, jump, z, shield], axis=-1).astype(np.uint8)


def decode_controller(
    main_cls: int,
    cstick_cls: int,
    buttons: Union[Sequence[int], Sequence[bool], np.ndarray],
    main_centroids: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Decode discrete controller predictions back to stick coordinates and button flags."""
    c_table = main_centroids if main_centroids is not None else MAIN_STICK_CENTROIDS_V1
    mx, my = c_table[int(main_cls)]
    cx, cy = CSTICK_CENTROIDS[int(cstick_cls)]
    btn_flags = {name: bool(buttons[i]) for i, name in enumerate(BUTTON_NAMES)}
    return {
        "main_stick": (float(mx), float(my)),
        "c_stick": (float(cx), float(cy)),
        "buttons": btn_flags,
    }
