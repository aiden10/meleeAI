"""Live Dolphin / libmelee inference bridge, WSL2 ExiAI fast-forward CPU evaluator, and multi-match benchmark."""

from __future__ import annotations

import argparse
import configparser
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import melee
import numpy as np
import torch
import yaml

from src.constants import (
    BUTTON_NAMES,
    CHARACTER_INFO,
    CONT_DIM_V1,
    CSTICK_CENTROIDS,
    MAIN_STICK_CENTROIDS_V1,
    OPP_CHAR_UNKNOWN,
    PROJ_FEAT_PER_ITEM,
    STAGE_INFO,
    build_stage_maps,
)
from src.encoding import (
    decode_controller,
    encode_libmelee_frame,
    encode_libmelee_projectiles,
    get_player_char_id,
    get_player_xy,
)
from src.model import build_model

AIRDODGE_ACTION_ID = 236
SD_DAMAGE_WINDOW_FRAMES = 180


def _win_to_wsl_path(path_str: str) -> str:
    """Convert a Windows path (e.g. C:\\foo\\bar) to a WSL mount path (/mnt/c/foo/bar)."""
    s = str(path_str).strip()
    if s.startswith("/") or s.startswith("~"):
        return s
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return s.replace("\\", "/")


def _menu_helper_is_instance_method() -> bool:
    params = list(inspect.signature(melee.MenuHelper.menu_helper_simple).parameters.keys())
    return bool(params) and params[0] == "self"


def _call_menu_helper(
    helper: Any,
    gamestate: Any,
    controller: Any,
    character_selected: Any,
    stage_selected: Any,
    cpu_level: int = 0,
    costume: int = 0,
    autostart: bool = False,
) -> None:
    kwargs = dict(
        gamestate=gamestate,
        controller=controller,
        character_selected=character_selected,
        stage_selected=stage_selected,
        connect_code="" if helper is None else None,
        cpu_level=cpu_level,
        costume=costume,
        autostart=autostart,
        swag=False,
    )
    if helper is not None:
        helper.menu_helper_simple(**kwargs)
    else:
        melee.MenuHelper.menu_helper_simple(**kwargs)


def _get_action_id(player_state: Any) -> int:
    action = getattr(player_state, "action", 0)
    return int(getattr(action, "value", action))


class LiveBCAgent:
    """Maintains K-frame context (MLP), 64-frame sliding window (v1 GRU), or carried hidden state (v2 GRU)."""

    def __init__(
        self,
        checkpoint_path: Path,
        sample: bool = True,
        sample_cstick: bool = False,
        sample_buttons: Optional[bool] = None,
        mask_prev_action: bool = False,
        temperature: float = 0.6,
        button_threshold: float = 0.50,
        shield_threshold: float = 0.65,
        gru_window_mode: Optional[bool] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config: Dict[str, Any] = ckpt["config"]

        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        target_char = self.config["target_character"].upper()
        self.char_info = CHARACTER_INFO[target_char]
        self.max_jumps = int(self.char_info["max_jumps"])  # type: ignore[arg-type]
        self.stage_maps = build_stage_maps(self.config["stages"])

        mcfg = self.config["model"]
        self.context_frames = int(mcfg["context_frames"])
        self.seq_len = int(mcfg.get("seq_len", 64))
        self.is_gru = str(mcfg.get("trunk", "mlp")).lower() == "gru"
        self.cont_dim = int(mcfg.get("cont_dim", CONT_DIM_V1))
        self.proj_dim = int(mcfg.get("proj_dim", 0))
        self.max_projectiles = max(0, self.proj_dim // PROJ_FEAT_PER_ITEM)
        self.use_opp_char = int(mcfg.get("opp_char_vocab", 0)) > 0
        self.use_self_char = int(mcfg.get("self_char_vocab", 0)) > 0
        self.use_prev_action = bool(mcfg.get("use_prev_action", False))
        self.num_main_classes = int(mcfg.get("num_main_classes", len(MAIN_STICK_CENTROIDS_V1)))
        self.prev_main_mask_id = self.num_main_classes
        self.prev_cstick_mask_id = len(CSTICK_CENTROIDS)

        if mcfg.get("stick_centroids") is not None:
            self.stick_centroids = np.asarray(mcfg["stick_centroids"], dtype=np.float32)
        else:
            self.stick_centroids = MAIN_STICK_CENTROIDS_V1.copy()
        if len(self.stick_centroids) != self.num_main_classes:
            raise ValueError(
                f"Checkpoint stick_centroids count ({len(self.stick_centroids)}) "
                f"!= num_main_classes ({self.num_main_classes})"
            )

        if gru_window_mode is None:
            # Default to sliding window for stateless v1 GRU checkpoints; carried hidden for stateful_bptt v2
            self.gru_window_mode = bool(self.is_gru and not mcfg.get("stateful_bptt", False))
        else:
            self.gru_window_mode = bool(gru_window_mode)

        self.sample = bool(sample)
        self.sample_cstick = bool(sample_cstick)
        self.mask_prev_action = bool(mask_prev_action)
        if sample_buttons is None:
            # v2 prev_action models need stochastic button onset sampling to avoid neutral fixed-point inertia
            self.sample_buttons = bool(self.sample and self.use_prev_action)
        else:
            self.sample_buttons = bool(sample_buttons)
        self.temperature = max(float(temperature), 1e-4)
        self.button_threshold = float(button_threshold)
        self.shield_threshold = float(shield_threshold)

        buf_len = self.seq_len if (self.is_gru and self.gru_window_mode) else self.context_frames
        self.frame_buffer: Deque[Dict[str, Any]] = deque(maxlen=buf_len)
        self.hidden: Optional[torch.Tensor] = None
        self.prev_self_pos: Optional[Tuple[float, float]] = None
        self.prev_opp_pos: Optional[Tuple[float, float]] = None
        self.prev_main: int = self.prev_main_mask_id
        self.prev_cstick: int = self.prev_cstick_mask_id
        self.prev_buttons: np.ndarray = np.zeros(len(BUTTON_NAMES), dtype=np.float32)

    def reset(self) -> None:
        self.frame_buffer.clear()
        self.hidden = None
        self.prev_self_pos = None
        self.prev_opp_pos = None
        self.prev_main = self.prev_main_mask_id
        self.prev_cstick = self.prev_cstick_mask_id
        self.prev_buttons = np.zeros(len(BUTTON_NAMES), dtype=np.float32)

    @torch.no_grad()
    def step(self, gamestate: Any, self_port: int, opp_port: int) -> Dict[str, object]:
        me = gamestate.players[self_port]
        opp = gamestate.players[opp_port]

        encoded_frame = encode_libmelee_frame(
            gamestate=gamestate,
            self_port=self_port,
            opp_port=opp_port,
            stage_maps=self.stage_maps,
            max_jumps=self.max_jumps,
            fallback_stage_idx=0,
            prev_self_pos=self.prev_self_pos,
            prev_opp_pos=self.prev_opp_pos,
            cont_dim=self.cont_dim,
            return_opp_char=self.use_opp_char,
        )
        self.prev_self_pos = get_player_xy(me)
        self.prev_opp_pos = get_player_xy(opp)

        if self.use_opp_char:
            cont_f, self_act_f, opp_act_f, stage_f, opp_char_f = encoded_frame  # type: ignore[misc]
        else:
            cont_f, self_act_f, opp_act_f, stage_f = encoded_frame  # type: ignore[misc]
            opp_char_f = OPP_CHAR_UNKNOWN

        in_prev_main = self.prev_main_mask_id if self.mask_prev_action else int(self.prev_main)
        in_prev_cstick = self.prev_cstick_mask_id if self.mask_prev_action else int(self.prev_cstick)
        in_prev_buttons = (
            np.zeros(len(BUTTON_NAMES), dtype=np.float32) if self.mask_prev_action else self.prev_buttons.copy()
        )
        proj_f = (
            encode_libmelee_projectiles(gamestate, self_port=self_port, max_projectiles=self.max_projectiles)
            if self.proj_dim > 0
            else None
        )

        frame_entry: Dict[str, Any] = {
            "cont": cont_f,
            "self_action": int(self_act_f),
            "opp_action": int(opp_act_f),
            "stage_idx": int(stage_f),
            "self_char": int(get_player_char_id(me)) if self.use_self_char else OPP_CHAR_UNKNOWN,
            "opp_char": int(opp_char_f),
            "prev_main": in_prev_main,
            "prev_cstick": in_prev_cstick,
            "prev_buttons": in_prev_buttons,
            "proj": proj_f,
        }

        if self.is_gru and not self.gru_window_mode:
            cont_t = torch.from_numpy(frame_entry["cont"]).view(1, 1, -1).to(self.device)
            self_act_t = torch.tensor([[frame_entry["self_action"]]], dtype=torch.long, device=self.device)
            opp_act_t = torch.tensor([[frame_entry["opp_action"]]], dtype=torch.long, device=self.device)
            stage_t = torch.tensor([[frame_entry["stage_idx"]]], dtype=torch.long, device=self.device)
            self_char_t = (
                torch.tensor([[frame_entry["self_char"]]], dtype=torch.long, device=self.device)
                if self.use_self_char
                else None
            )
            opp_char_t = (
                torch.tensor([[frame_entry["opp_char"]]], dtype=torch.long, device=self.device)
                if self.use_opp_char
                else None
            )
            prev_main_t = (
                torch.tensor([[frame_entry["prev_main"]]], dtype=torch.long, device=self.device)
                if self.use_prev_action
                else None
            )
            prev_cstick_t = (
                torch.tensor([[frame_entry["prev_cstick"]]], dtype=torch.long, device=self.device)
                if self.use_prev_action
                else None
            )
            prev_btn_t = (
                torch.from_numpy(frame_entry["prev_buttons"]).view(1, 1, -1).to(self.device)
                if self.use_prev_action
                else None
            )
            proj_t = (
                torch.from_numpy(frame_entry["proj"]).view(1, 1, -1).to(self.device)
                if self.proj_dim > 0
                else None
            )
            feat, self.hidden = self.model.encode_and_trunk(
                cont_t,
                self_act_t,
                opp_act_t,
                stage_t,
                opp_char=opp_char_t,
                self_char=self_char_t,
                prev_main=prev_main_t,
                prev_cstick=prev_cstick_t,
                prev_buttons=prev_btn_t,
                proj=proj_t,
                hx=self.hidden,
                return_hidden=True,
                return_seq=False,
            )
        else:
            self.frame_buffer.append(frame_entry)
            frames_list = list(self.frame_buffer)
            if not self.is_gru:
                while len(frames_list) < self.context_frames:
                    frames_list.insert(0, frames_list[0])

            cont_t = torch.from_numpy(np.stack([f["cont"] for f in frames_list], axis=0)).unsqueeze(0).to(self.device)
            self_act_t = torch.tensor([[f["self_action"] for f in frames_list]], dtype=torch.long, device=self.device)
            opp_act_t = torch.tensor([[f["opp_action"] for f in frames_list]], dtype=torch.long, device=self.device)
            stage_t = torch.tensor([[f["stage_idx"] for f in frames_list]], dtype=torch.long, device=self.device)
            self_char_t = (
                torch.tensor([[f["self_char"] for f in frames_list]], dtype=torch.long, device=self.device)
                if self.use_self_char
                else None
            )
            opp_char_t = (
                torch.tensor([[f["opp_char"] for f in frames_list]], dtype=torch.long, device=self.device)
                if self.use_opp_char
                else None
            )
            prev_main_t = (
                torch.tensor([[f["prev_main"] for f in frames_list]], dtype=torch.long, device=self.device)
                if self.use_prev_action
                else None
            )
            prev_cstick_t = (
                torch.tensor([[f["prev_cstick"] for f in frames_list]], dtype=torch.long, device=self.device)
                if self.use_prev_action
                else None
            )
            prev_btn_t = (
                torch.from_numpy(np.stack([f["prev_buttons"] for f in frames_list], axis=0)).unsqueeze(0).to(self.device)
                if self.use_prev_action
                else None
            )
            proj_t = (
                torch.from_numpy(np.stack([f["proj"] for f in frames_list], axis=0)).unsqueeze(0).to(self.device)
                if self.proj_dim > 0
                else None
            )
            feat = self.model.encode_and_trunk(
                cont_t,
                self_act_t,
                opp_act_t,
                stage_t,
                opp_char=opp_char_t,
                self_char=self_char_t,
                prev_main=prev_main_t,
                prev_cstick=prev_cstick_t,
                prev_buttons=prev_btn_t,
                proj=proj_t,
                hx=None,
                return_hidden=False,
                return_seq=False,
            )

        # Autoregressive step 1: predict buttons (categorical 11-combo softmax, stochastic Bernoulli, or thresholded)
        button_logits = self.model.head.predict_buttons(feat)[0]
        if getattr(self.model.head, "categorical_buttons", False):
            if self.sample:
                combo_probs = torch.softmax(button_logits / self.temperature, dim=-1)
                combo_idx = int(torch.multinomial(combo_probs, num_samples=1).item())
            else:
                combo_idx = int(button_logits.argmax(dim=-1).item())
            btn_cond = self.model.head.combo_table[combo_idx].to(device=feat.device, dtype=feat.dtype)
        elif self.sample and self.sample_buttons:
            btn_probs = torch.sigmoid(button_logits / self.temperature)
            btn_cond = torch.bernoulli(btn_probs).to(dtype=feat.dtype)
        else:
            btn_probs = torch.sigmoid(button_logits)
            thresholds = torch.tensor(
                [
                    self.button_threshold,
                    self.button_threshold,
                    self.button_threshold,
                    self.button_threshold,
                    self.shield_threshold,
                ],
                device=btn_probs.device,
                dtype=btn_probs.dtype,
            )
            btn_cond = (btn_probs >= thresholds).to(dtype=feat.dtype)
        btn_vec = btn_cond.to(torch.int64).cpu().numpy()

        # Autoregressive step 2: condition stick heads on chosen buttons
        main_logits_b, cstick_logits_b = self.model.head.predict_sticks(feat, btn_cond=btn_cond.unsqueeze(0))
        main_logits = main_logits_b[0]
        cstick_logits = cstick_logits_b[0]

        if self.sample:
            main_probs = torch.softmax(main_logits / self.temperature, dim=-1)
            main_cls = int(torch.multinomial(main_probs, num_samples=1).item())
            if self.sample_cstick:
                cstick_probs = torch.softmax(cstick_logits / self.temperature, dim=-1)
                cstick_cls = int(torch.multinomial(cstick_probs, num_samples=1).item())
            else:
                cstick_cls = int(cstick_logits.argmax(dim=-1).item())
        else:
            main_cls = int(main_logits.argmax(dim=-1).item())
            cstick_cls = int(cstick_logits.argmax(dim=-1).item())

        self.prev_main = main_cls
        self.prev_cstick = cstick_cls
        self.prev_buttons = btn_vec.astype(np.float32)

        return decode_controller(main_cls, cstick_cls, btn_vec, main_centroids=self.stick_centroids)


def apply_action_to_controller(controller: Any, decoded: Dict[str, object], flush: bool = False) -> None:
    """Queue decoded stick centroids and buttons onto a libmelee Controller.

    NOTE: libmelee's Console.step() flushes all attached controllers once per frame automatically.
    Leave flush=False during live Dolphin loops to prevent double-flushing the EXI input queue.
    """
    controller.release_all()
    mx, my = decoded["main_stick"]  # type: ignore[misc]
    cx, cy = decoded["c_stick"]  # type: ignore[misc]
    buttons: Dict[str, bool] = decoded["buttons"]  # type: ignore[assignment]

    controller.tilt_analog_unit(melee.Button.BUTTON_MAIN, float(mx), float(my))
    controller.tilt_analog_unit(melee.Button.BUTTON_C, float(cx), float(cy))

    if buttons["A"]:
        controller.press_button(melee.Button.BUTTON_A)
    if buttons["B"]:
        controller.press_button(melee.Button.BUTTON_B)
    if buttons["Jump"]:
        controller.press_button(melee.Button.BUTTON_Y)
    if buttons["Z"]:
        controller.press_button(melee.Button.BUTTON_Z)
    if buttons["Shield"]:
        controller.press_button(melee.Button.BUTTON_L)
        controller.press_shoulder(melee.Button.BUTTON_L, 1.0)

    if flush:
        controller.flush()


class _MockController:
    def __init__(self) -> None:
        self.main_history: List[Tuple[float, float]] = []
        self.c_history: List[Tuple[float, float]] = []
        self.buttons_history: List[List[str]] = []
        self._pressed: List[str] = []
        self.flushes = 0

    def release_all(self) -> None:
        self._pressed = []

    def tilt_analog_unit(self, button: melee.Button, x: float, y: float) -> None:
        assert -1.0001 <= x <= 1.0001 and -1.0001 <= y <= 1.0001, f"Stick out of range: {(x, y)}"
        if button == melee.Button.BUTTON_MAIN:
            self.main_history.append((x, y))
        else:
            self.c_history.append((x, y))

    def press_button(self, button: melee.Button) -> None:
        self._pressed.append(button.name)

    def press_shoulder(self, button: melee.Button, position: float) -> None:
        self._pressed.append(f"{button.name}_SHOULDER({position:.1f})")

    def flush(self) -> None:
        self.buttons_history.append(list(self._pressed))
        self.flushes += 1


def run_dry_run(
    checkpoint_path: Path,
    sample: bool = True,
    sample_cstick: bool = False,
    sample_buttons: Optional[bool] = None,
    mask_prev_action: bool = False,
    temperature: float = 0.6,
    button_threshold: float = 0.50,
    shield_threshold: float = 0.65,
    gru_window_mode: Optional[bool] = None,
) -> None:
    agent = LiveBCAgent(
        checkpoint_path=checkpoint_path,
        sample=sample,
        sample_cstick=sample_cstick,
        sample_buttons=sample_buttons,
        mask_prev_action=mask_prev_action,
        temperature=temperature,
        button_threshold=button_threshold,
        shield_threshold=shield_threshold,
        gru_window_mode=gru_window_mode,
    )
    ctrl = _MockController()

    for frame_idx in range(30):
        me_player = SimpleNamespace(
            character=melee.Character.GANONDORF,
            position=SimpleNamespace(
                x=float(-20.0 + frame_idx * 1.2),
                y=float(0.0 if frame_idx < 15 else (frame_idx - 15) * 1.5),
            ),
            percent=25.0 + frame_idx * 0.5,
            stock=4,
            shield_strength=60.0,
            action_frame=float(frame_idx % 20),
            speed_air_x_self=0.0,
            speed_ground_x_self=0.0,
            speed_y_self=0.0,
            jumps_left=2 if frame_idx < 15 else 1,
            facing=True,
            on_ground=(frame_idx < 15),
            invulnerable=False,
            invulnerability_left=0,
            hitstun_frames_left=0,
            action=SimpleNamespace(value=14 if frame_idx < 15 else 25),
        )
        opp_player = SimpleNamespace(
            character=melee.Character.MARTH,
            position=SimpleNamespace(x=float(30.0 - frame_idx * 0.8), y=0.0),
            percent=40.0,
            stock=4,
            shield_strength=60.0,
            action_frame=5.0,
            speed_air_x_self=0.0,
            speed_ground_x_self=0.0,
            speed_y_self=0.0,
            jumps_left=2,
            facing=False,
            on_ground=True,
            invulnerable=False,
            invulnerability_left=0,
            hitstun_frames_left=0,
            action=SimpleNamespace(value=14),
        )
        mock_proj = (
            [
                SimpleNamespace(
                    owner=2,
                    position=SimpleNamespace(x=float(10.0 - frame_idx * 0.5), y=8.0),
                    speed=SimpleNamespace(x=-2.5, y=0.0),
                )
            ]
            if frame_idx >= 10
            else []
        )
        gs = SimpleNamespace(
            frame=frame_idx,
            stage=melee.Stage.BATTLEFIELD,
            players={1: me_player, 2: opp_player},
            projectiles=mock_proj,
        )
        decoded = agent.step(gs, self_port=1, opp_port=2)
        apply_action_to_controller(ctrl, decoded, flush=True)

    assert ctrl.flushes == 30
    assert len(ctrl.main_history) == 30 and len(ctrl.c_history) == 30
    print(
        f"Dry-run PASSED (30 frames, cont_dim={agent.cont_dim}, proj_dim={agent.proj_dim}, "
        f"main_classes={agent.num_main_classes}, "
        f"self_char={agent.use_self_char}, prev_action={agent.use_prev_action}, ar_head={agent.model.head.autoregressive}, "
        f"gru_window_mode={agent.gru_window_mode}): "
        f"sample_main={ctrl.main_history[0]}, last_main={ctrl.main_history[-1]}, "
        f"last_c={ctrl.c_history[-1]}, last_buttons={ctrl.buttons_history[-1]}"
    )


def _resolve_enum_by_name(enum_cls: Any, name: str) -> Any:
    key = name.upper()
    if key in CHARACTER_INFO:
        key = str(CHARACTER_INFO[key]["libmelee_name"])
    elif key in STAGE_INFO:
        key = str(STAGE_INFO[key][3])
    return getattr(enum_cls, key)


def _patch_dolphin_speed_configs(dolphin_config_dir: Path, emulation_speed: float) -> None:
    """Configure Dolphin.ini EmulationSpeed and GFX.ini VSync for legacy Dolphin builds."""
    dolphin_config_dir.mkdir(parents=True, exist_ok=True)

    dolphin_ini = dolphin_config_dir / "Dolphin.ini"
    cp = configparser.ConfigParser()
    if dolphin_ini.is_file():
        cp.read(dolphin_ini)
    if not cp.has_section("Core"):
        cp.add_section("Core")
    cp.set("Core", "EmulationSpeed", f"{float(emulation_speed):.8f}")
    with open(dolphin_ini, "w", encoding="utf-8") as f:
        cp.write(f)

    gfx_ini = dolphin_config_dir / "GFX.ini"
    gfx_cp = configparser.ConfigParser()
    if gfx_ini.is_file():
        gfx_cp.read(gfx_ini)
    if not gfx_cp.has_section("Hardware"):
        gfx_cp.add_section("Hardware")
    gfx_cp.set("Hardware", "VSync", "False")
    with open(gfx_ini, "w", encoding="utf-8") as f:
        gfx_cp.write(f)


def _safe_stop_console(console: Any) -> None:
    """Kill Dolphin BEFORE slippstream shutdown so worker.join() never deadlocks on a full queue."""
    proc = getattr(console, "_process", None)
    if proc is not None:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        console._process = None

    ss = getattr(console, "_slippstream", None)
    if ss is not None:
        worker = getattr(ss, "_worker", None)
        if worker is not None:
            try:
                if hasattr(ss, "_shutdown"):
                    ss._shutdown.set()
                worker.join(timeout=2.0)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=2.0)
            except Exception:
                pass
            ss._worker = None
        buf = getattr(ss, "_buffer", None)
        if buf is not None:
            try:
                buf.close()
            except Exception:
                pass
        ss.running = False
    else:
        try:
            console.stop()
        except Exception:
            pass

    temp_dir = getattr(console, "temp_dir", None)
    if temp_dir:
        shutil.rmtree(temp_dir, ignore_errors=True)
        console.temp_dir = None


def _opp_css_ready(gamestate: Any, opponent_port: int, opp_char: Any, cpu_level: int) -> bool:
    """Ensure opponent port finishes picking character and CPU/human mode before port 1 presses START."""
    if gamestate.menu_state not in (melee.Menu.CHARACTER_SELECT, melee.Menu.SLIPPI_ONLINE_CSS):
        return True
    opp_state = gamestate.players.get(opponent_port)
    if opp_state is None:
        return False
    if getattr(opp_state, "character", None) != opp_char:
        return False
    if cpu_level > 0:
        if int(getattr(opp_state, "cpu_level", 0)) != int(cpu_level):
            return False
        if bool(getattr(opp_state, "is_holding_cpu_slider", False)):
            return False
    else:
        char_sel = getattr(opp_state, "character_selected", opp_char)
        if char_sel != opp_char:
            return False
        ctrl_status = getattr(opp_state, "controller_status", melee.ControllerStatus.CONTROLLER_HUMAN)
        if ctrl_status != melee.ControllerStatus.CONTROLLER_HUMAN:
            return False
    return True


def _empty_match_result(status: str, stage: str = "", elapsed_sec: float = 0.0) -> Dict[str, Any]:
    return {
        "stage": stage,
        "cpu_stocks_taken": 0,
        "cpu_stocks_lost": 0,
        "cpu_match_won": 0,
        "cpu_match_frames": 0,
        "cpu_damage_dealt": 0.0,
        "cpu_damage_taken": 0.0,
        "cpu_self_destructs": 0,
        "cpu_air_dodges_per_min": 0.0,
        "cpu_eval_status": status,
        "elapsed_sec": round(elapsed_sec, 2),
        "effective_speed_x": 0.0,
    }


def _build_wsl_common_args(
    checkpoint_path: Path,
    iso_path: str,
    wsl_dolphin_path: str,
    port: int,
    opponent_port: int,
    cpu_level: int,
    opponent_char: str,
    stage: str,
    sample: bool,
    sample_cstick: bool,
    sample_buttons: Optional[bool],
    mask_prev_action: bool,
    temperature: float,
    button_threshold: float,
    shield_threshold: float,
    gru_window_mode: Optional[bool],
    max_match_frames: int,
    menu_timeout_sec: float,
    emulation_speed: float,
    use_exi_inputs: bool,
    enable_ffw: bool,
    slippi_port: int = 51441,
) -> List[str]:
    ckpt_wsl = _win_to_wsl_path(str(checkpoint_path.resolve()))
    iso_wsl = _win_to_wsl_path(iso_path)
    py_args = [
        "-u",
        "-m",
        "src.eval_live",
        "--backend",
        "local",
        "--checkpoint",
        ckpt_wsl,
        "--iso-path",
        iso_wsl,
        "--dolphin-path",
        wsl_dolphin_path,
        "--port",
        str(port),
        "--opponent-port",
        str(opponent_port),
        "--cpu-level",
        str(cpu_level),
        "--opponent-char",
        opponent_char,
        "--stage",
        stage,
        "--temperature",
        str(temperature),
        "--button-threshold",
        str(button_threshold),
        "--shield-threshold",
        str(shield_threshold),
        "--max-match-frames",
        str(max_match_frames),
        "--menu-timeout-sec",
        str(menu_timeout_sec),
        "--gfx-backend",
        "Null",
        "--emulation-speed",
        str(emulation_speed),
        "--slippi-port",
        str(slippi_port),
        "--sample" if sample else "--no-sample",
        "--sample-cstick" if sample_cstick else "--no-sample-cstick",
    ]
    if sample_buttons is True:
        py_args.append("--sample-buttons")
    elif sample_buttons is False:
        py_args.append("--no-sample-buttons")
    if mask_prev_action:
        py_args.append("--mask-prev-action")
    if gru_window_mode is True:
        py_args.append("--gru-window-mode")
    elif gru_window_mode is False:
        py_args.append("--no-gru-window-mode")
    if use_exi_inputs:
        py_args.append("--use-exi-inputs")
    if enable_ffw:
        py_args.append("--enable-ffw")
    return py_args


def _evaluate_vs_cpu_via_wsl(
    checkpoint_path: Path,
    iso_path: str,
    wsl_distro: str,
    wsl_python: str,
    wsl_dolphin_path: str,
    port: int,
    opponent_port: int,
    cpu_level: int,
    opponent_char: str,
    stage: str,
    sample: bool,
    sample_cstick: bool,
    sample_buttons: Optional[bool],
    mask_prev_action: bool,
    temperature: float,
    button_threshold: float,
    shield_threshold: float,
    gru_window_mode: Optional[bool],
    max_match_frames: int,
    menu_timeout_sec: float,
    emulation_speed: float,
    use_exi_inputs: bool,
    enable_ffw: bool,
    slippi_port: int = 51441,
) -> Dict[str, Any]:
    """Dispatch single-match CPU evaluation to WSL2 running vladfi1 ExiAI Dolphin."""
    project_root_wsl = _win_to_wsl_path(str(Path(__file__).resolve().parent.parent))
    py_args = _build_wsl_common_args(
        checkpoint_path=checkpoint_path,
        iso_path=iso_path,
        wsl_dolphin_path=wsl_dolphin_path,
        port=port,
        opponent_port=opponent_port,
        cpu_level=cpu_level,
        opponent_char=opponent_char,
        stage=stage,
        sample=sample,
        sample_cstick=sample_cstick,
        sample_buttons=sample_buttons,
        mask_prev_action=mask_prev_action,
        temperature=temperature,
        button_threshold=button_threshold,
        shield_threshold=shield_threshold,
        gru_window_mode=gru_window_mode,
        max_match_frames=max_match_frames,
        menu_timeout_sec=menu_timeout_sec,
        emulation_speed=emulation_speed,
        use_exi_inputs=use_exi_inputs,
        enable_ffw=enable_ffw,
        slippi_port=slippi_port,
    )
    py_args.append("--single-match")

    quoted_args = " ".join(shlex.quote(a) for a in py_args)
    bash_cmd = f"cd {shlex.quote(project_root_wsl)} && {wsl_python} {quoted_args}"
    try:
        proc = subprocess.run(
            ["wsl", "-d", wsl_distro, "--", "bash", "-lc", bash_cmd],
            capture_output=True,
            text=True,
            timeout=150,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["wsl", "-d", wsl_distro, "--", "bash", "-lc", "pkill -f AppRun.wrapped || true"],
            capture_output=True,
        )
        return _empty_match_result("wsl_timeout", stage=stage)

    for line in reversed(proc.stdout.splitlines()):
        marker = "Single match result:"
        if marker in line:
            payload = line.split(marker, 1)[1].strip()
            return json.loads(payload)

    err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
    print(f"WSL ExiAI eval error (rc={proc.returncode}): {' | '.join(err_tail)}")
    return _empty_match_result(f"wsl_error_rc{proc.returncode}", stage=stage)


def evaluate_vs_cpu(
    checkpoint_path: Path,
    iso_path: str,
    dolphin_path: str = r"C:\Users\aiden\AppData\Roaming\Slippi Launcher\netplay",
    port: int = 1,
    opponent_port: int = 2,
    cpu_level: int = 3,
    opponent_char: str = "MARTH",
    stage: str = "BATTLEFIELD",
    sample: bool = True,
    sample_cstick: bool = False,
    sample_buttons: Optional[bool] = None,
    mask_prev_action: bool = False,
    temperature: float = 0.6,
    button_threshold: float = 0.50,
    shield_threshold: float = 0.65,
    gru_window_mode: Optional[bool] = None,
    max_match_frames: int = 29400,
    menu_timeout_sec: float = 120.0,
    gfx_backend: str = "Null",
    emulation_speed: float = 0.0,
    blocking_input: bool = False,
    use_exi_inputs: bool = False,
    enable_ffw: bool = False,
    backend: str = "local",
    wsl_distro: str = "Ubuntu",
    wsl_python: str = "~/melee-bc-venv/bin/python",
    wsl_dolphin_path: str = "~/slippi-exiai/squashfs-root/AppRun",
    slippi_port: int = 51441,
    agent: Optional[LiveBCAgent] = None,
) -> Dict[str, Any]:
    """Launch Dolphin (locally or via WSL2 ExiAI), play one 4-stock match vs CPU, and return detailed stats."""
    if os.name == "nt" and backend == "wsl_exiai":
        return _evaluate_vs_cpu_via_wsl(
            checkpoint_path=checkpoint_path,
            iso_path=iso_path,
            wsl_distro=wsl_distro,
            wsl_python=wsl_python,
            wsl_dolphin_path=wsl_dolphin_path,
            port=port,
            opponent_port=opponent_port,
            cpu_level=cpu_level,
            opponent_char=opponent_char,
            stage=stage,
            sample=sample,
            sample_cstick=sample_cstick,
            sample_buttons=sample_buttons,
            mask_prev_action=mask_prev_action,
            temperature=temperature,
            button_threshold=button_threshold,
            shield_threshold=shield_threshold,
            gru_window_mode=gru_window_mode,
            max_match_frames=max_match_frames,
            menu_timeout_sec=menu_timeout_sec,
            emulation_speed=emulation_speed,
            use_exi_inputs=use_exi_inputs,
            enable_ffw=enable_ffw,
            slippi_port=slippi_port,
        )

    if agent is None:
        agent = LiveBCAgent(
            checkpoint_path=checkpoint_path,
            sample=sample,
            sample_cstick=sample_cstick,
            sample_buttons=sample_buttons,
            mask_prev_action=mask_prev_action,
            temperature=temperature,
            button_threshold=button_threshold,
            shield_threshold=shield_threshold,
            gru_window_mode=gru_window_mode,
        )
    else:
        agent.reset()

    self_char = getattr(melee.Character, str(agent.char_info["libmelee_name"]))
    opp_char = _resolve_enum_by_name(melee.Character, opponent_char)
    stage_enum = _resolve_enum_by_name(melee.Stage, stage)

    resolved_dolphin = str(Path(dolphin_path).expanduser())
    init_params = inspect.signature(melee.Console.__init__).parameters
    console_kwargs: Dict[str, Any] = {
        "path": resolved_dolphin,
        "slippi_port": int(slippi_port),
        "fullscreen": False,
        "disable_audio": True,
        "save_replays": False,
        "gfx_backend": gfx_backend,
        "blocking_input": blocking_input,
        "tmp_home_directory": True,
    }
    using_exi = bool(use_exi_inputs and "use_exi_inputs" in init_params)
    if using_exi:
        console_kwargs["gfx_backend"] = "Null"
        console_kwargs["copy_home_directory"] = False
        console_kwargs["use_exi_inputs"] = True
        console_kwargs["blocking_input"] = True
        if "enable_ffw" in init_params:
            console_kwargs["enable_ffw"] = bool(enable_ffw)
        if "emulation_speed" in init_params:
            console_kwargs["emulation_speed"] = float(emulation_speed)
    elif "emulation_speed" in init_params:
        console_kwargs["emulation_speed"] = float(emulation_speed)

    console = melee.Console(**console_kwargs)
    if not using_exi:
        _patch_dolphin_speed_configs(Path(console._get_dolphin_config_path()), emulation_speed)

    controller_self = melee.Controller(console=console, port=port)
    controller_opp = melee.Controller(console=console, port=opponent_port)

    use_instance_mh = _menu_helper_is_instance_method()
    mh_self = melee.MenuHelper() if use_instance_mh else None
    mh_opp = melee.MenuHelper() if use_instance_mh else None

    seen_in_game = False
    active_started = False
    last_self_stocks = 4
    last_opp_stocks = 4
    prev_self_pct = 0.0
    prev_opp_pct = 0.0
    prev_self_action = -1
    damage_dealt = 0.0
    damage_taken = 0.0
    self_destructs = 0
    air_dodge_entries = 0
    last_self_damaged_frame: Optional[int] = None
    match_frames = 0
    menu_start_time = time.monotonic()
    match_start_wall: Optional[float] = None

    try:
        run_params = inspect.signature(console.run).parameters
        run_kwargs: Dict[str, Any] = {"iso_path": str(iso_path)}
        if "platform" in run_params and console_kwargs.get("gfx_backend") == "Null":
            run_kwargs["platform"] = "headless"
        console.run(**run_kwargs)

        if not console.connect():
            return _empty_match_result("connect_error", stage=stage)
        if not controller_self.connect() or not controller_opp.connect():
            return _empty_match_result("controller_error", stage=stage)

        while True:
            gamestate = console.step()
            if gamestate is None:
                if not seen_in_game and (time.monotonic() - menu_start_time) > menu_timeout_sec:
                    return _empty_match_result("menu_timeout", stage=stage, elapsed_sec=time.monotonic() - menu_start_time)
                continue

            if gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                seen_in_game = True
                cur_frame = int(getattr(gamestate, "frame", -123))

                # Gate inference on frame >= 0 (skip 3-2-1-GO countdown frames stripped during ingest)
                if cur_frame < 0 or port not in gamestate.players or opponent_port not in gamestate.players:
                    agent.reset()
                    controller_self.release_all()
                    continue

                me = gamestate.players[port]
                opp = gamestate.players[opponent_port]
                cur_self_stocks = int(me.stock)
                cur_opp_stocks = int(opp.stock)
                cur_self_pct = float(me.percent)
                cur_opp_pct = float(opp.percent)
                cur_self_action = _get_action_id(me)

                if not active_started:
                    agent.reset()
                    active_started = True
                    match_start_wall = time.monotonic()
                    last_self_stocks = cur_self_stocks
                    last_opp_stocks = cur_opp_stocks
                    prev_self_pct = cur_self_pct
                    prev_opp_pct = cur_opp_pct
                    prev_self_action = cur_self_action
                    last_self_damaged_frame = None
                else:
                    if cur_opp_stocks == last_opp_stocks and cur_opp_pct > prev_opp_pct:
                        damage_dealt += cur_opp_pct - prev_opp_pct
                    if cur_self_stocks == last_self_stocks and cur_self_pct > prev_self_pct:
                        delta = cur_self_pct - prev_self_pct
                        damage_taken += delta
                        if delta > 0.01:
                            last_self_damaged_frame = cur_frame
                    if cur_self_stocks < last_self_stocks:
                        dropped = last_self_stocks - cur_self_stocks
                        if last_self_damaged_frame is None or (cur_frame - last_self_damaged_frame) > SD_DAMAGE_WINDOW_FRAMES:
                            self_destructs += dropped
                        last_self_damaged_frame = None
                    if cur_self_action == AIRDODGE_ACTION_ID and prev_self_action != AIRDODGE_ACTION_ID:
                        air_dodge_entries += 1

                    last_self_stocks = cur_self_stocks
                    last_opp_stocks = cur_opp_stocks
                    prev_self_pct = cur_self_pct
                    prev_opp_pct = cur_opp_pct
                    prev_self_action = cur_self_action

                decoded = agent.step(gamestate, self_port=port, opp_port=opponent_port)
                apply_action_to_controller(controller_self, decoded, flush=False)
                match_frames += 1

                if last_self_stocks <= 0 or last_opp_stocks <= 0 or match_frames >= max_match_frames:
                    break
            else:
                if active_started:
                    break
                if (time.monotonic() - menu_start_time) > menu_timeout_sec:
                    return _empty_match_result("menu_timeout", stage=stage, elapsed_sec=time.monotonic() - menu_start_time)

                opp_ready = _opp_css_ready(gamestate, opponent_port, opp_char, cpu_level)
                _call_menu_helper(
                    mh_self,
                    gamestate,
                    controller_self,
                    self_char,
                    stage_enum,
                    cpu_level=0,
                    costume=0,
                    autostart=opp_ready,
                )
                _call_menu_helper(
                    mh_opp,
                    gamestate,
                    controller_opp,
                    opp_char,
                    stage_enum,
                    cpu_level=cpu_level,
                    costume=1,
                    autostart=False,
                )
    finally:
        _safe_stop_console(console)

    elapsed_sec = round(time.monotonic() - match_start_wall, 2) if match_start_wall is not None else 0.0
    effective_speed_x = round((match_frames / 60.0) / max(elapsed_sec, 1e-6), 2) if match_frames > 0 else 0.0
    air_dodges_per_min = round(air_dodge_entries / max(match_frames / 3600.0, 1e-6), 2) if match_frames > 0 else 0.0
    ended_normally = last_self_stocks <= 0 or last_opp_stocks <= 0
    return {
        "stage": stage,
        "cpu_stocks_taken": max(0, 4 - last_opp_stocks),
        "cpu_stocks_lost": max(0, 4 - last_self_stocks),
        "cpu_match_won": int(last_opp_stocks <= 0 and last_self_stocks > 0),
        "cpu_match_frames": match_frames,
        "cpu_damage_dealt": round(damage_dealt, 1),
        "cpu_damage_taken": round(damage_taken, 1),
        "cpu_self_destructs": int(self_destructs),
        "cpu_air_dodges_per_min": air_dodges_per_min,
        "cpu_eval_status": "ok" if ended_normally else "timeout",
        "elapsed_sec": elapsed_sec,
        "effective_speed_x": effective_speed_x,
    }


def evaluate_benchmark(
    checkpoint_path: Path,
    iso_path: str,
    stages: Sequence[str] = ("BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY"),
    num_matches: int = 5,
    dolphin_path: str = r"C:\Users\aiden\AppData\Roaming\Slippi Launcher\netplay",
    port: int = 1,
    opponent_port: int = 2,
    cpu_level: int = 3,
    opponent_char: str = "MARTH",
    sample: bool = True,
    sample_cstick: bool = False,
    sample_buttons: Optional[bool] = None,
    mask_prev_action: bool = False,
    temperature: float = 0.6,
    button_threshold: float = 0.50,
    shield_threshold: float = 0.65,
    gru_window_mode: Optional[bool] = None,
    max_match_frames: int = 29400,
    menu_timeout_sec: float = 120.0,
    gfx_backend: str = "Null",
    emulation_speed: float = 0.0,
    blocking_input: bool = False,
    use_exi_inputs: bool = False,
    enable_ffw: bool = False,
    backend: str = "local",
    wsl_distro: str = "Ubuntu",
    wsl_python: str = "~/melee-bc-venv/bin/python",
    wsl_dolphin_path: str = "~/slippi-exiai/squashfs-root/AppRun",
) -> Dict[str, Any]:
    """Run num_matches across stages (each in a clean process when via WSL) and return averaged metrics."""
    stage_list = list(stages) if stages else ["BATTLEFIELD"]
    matches: List[Dict[str, Any]] = []
    use_wsl = os.name == "nt" and backend == "wsl_exiai"

    if gru_window_mode is None:
        ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        mcfg = ckpt_meta["config"]["model"]
        effective_window_mode = bool(str(mcfg.get("trunk", "mlp")).lower() == "gru" and not mcfg.get("stateful_bptt", False))
    else:
        effective_window_mode = bool(gru_window_mode)

    for i in range(int(num_matches)):
        st = stage_list[i % len(stage_list)]
        res = _empty_match_result("not_run", stage=st)
        for attempt in range(2):
            res = evaluate_vs_cpu(
                checkpoint_path=checkpoint_path,
                iso_path=iso_path,
                dolphin_path=dolphin_path,
                port=port,
                opponent_port=opponent_port,
                cpu_level=cpu_level,
                opponent_char=opponent_char,
                stage=st,
                sample=sample,
                sample_cstick=sample_cstick,
                sample_buttons=sample_buttons,
                mask_prev_action=mask_prev_action,
                temperature=temperature,
                button_threshold=button_threshold,
                shield_threshold=shield_threshold,
                gru_window_mode=gru_window_mode,
                max_match_frames=max_match_frames,
                menu_timeout_sec=menu_timeout_sec,
                gfx_backend=gfx_backend,
                emulation_speed=emulation_speed,
                blocking_input=blocking_input,
                use_exi_inputs=use_exi_inputs,
                enable_ffw=enable_ffw,
                backend=backend if use_wsl else "local",
                wsl_distro=wsl_distro,
                wsl_python=wsl_python,
                wsl_dolphin_path=wsl_dolphin_path,
                slippi_port=51441 + i * 2 + attempt,
            )
            if res["cpu_eval_status"] in ("ok", "timeout"):
                break
        matches.append(res)
        print(
            f"Match {i + 1}/{num_matches} ({st}): stocks={res['cpu_stocks_taken']}-{res['cpu_stocks_lost']} "
            f"dmg={res['cpu_damage_dealt']:.0f}/{res['cpu_damage_taken']:.0f} "
            f"sd={res['cpu_self_destructs']} ad/m={res['cpu_air_dodges_per_min']:.1f} "
            f"({res['cpu_match_frames']}f, {res['effective_speed_x']:.1f}x, {res['cpu_eval_status']})"
        )

    n = max(len(matches), 1)
    summary = {
        "num_matches": len(matches),
        "gru_window_mode": effective_window_mode,
        "stocks_taken": round(sum(m["cpu_stocks_taken"] for m in matches) / n, 3),
        "stocks_lost": round(sum(m["cpu_stocks_lost"] for m in matches) / n, 3),
        "win_rate": round(sum(m["cpu_match_won"] for m in matches) / n, 3),
        "damage_dealt": round(sum(m["cpu_damage_dealt"] for m in matches) / n, 1),
        "damage_taken": round(sum(m["cpu_damage_taken"] for m in matches) / n, 1),
        "self_destructs": round(sum(m["cpu_self_destructs"] for m in matches) / n, 3),
        "air_dodges_per_min": round(sum(m["cpu_air_dodges_per_min"] for m in matches) / n, 2),
        "avg_match_frames": round(sum(m["cpu_match_frames"] for m in matches) / n, 1),
        "avg_speed_x": round(sum(m["effective_speed_x"] for m in matches) / n, 2),
    }
    return {"summary": summary, "matches": matches}


def run_live(args: argparse.Namespace) -> None:
    agent = LiveBCAgent(
        checkpoint_path=args.checkpoint,
        sample=args.sample,
        sample_cstick=args.sample_cstick,
        sample_buttons=args.sample_buttons,
        mask_prev_action=args.mask_prev_action,
        temperature=args.temperature,
        button_threshold=args.button_threshold,
        shield_threshold=args.shield_threshold,
        gru_window_mode=args.gru_window_mode,
    )
    opp_type = str(getattr(args, "opponent_type", "cpu")).lower()
    self_char = getattr(melee.Character, str(agent.char_info["libmelee_name"]))
    opp_char_name = "FOX" if opp_type == "smashbot" else args.opponent_char
    opp_char = _resolve_enum_by_name(melee.Character, opp_char_name)
    stage_enum = _resolve_enum_by_name(melee.Stage, args.stage)
    css_cpu_level = args.cpu_level if opp_type == "cpu" else 0

    opp_ai_agent: Optional[LiveBCAgent] = None
    if opp_type == "ai":
        opp_ckpt = args.opponent_checkpoint or args.checkpoint
        opp_ai_agent = LiveBCAgent(
            checkpoint_path=opp_ckpt,
            sample=args.sample,
            sample_cstick=args.sample_cstick,
            sample_buttons=args.sample_buttons,
            mask_prev_action=args.mask_prev_action,
            temperature=args.temperature,
            button_threshold=args.button_threshold,
            shield_threshold=args.shield_threshold,
            gru_window_mode=args.gru_window_mode,
        )

    live_port = 51499 if int(args.slippi_port) == 51441 else int(args.slippi_port)
    live_gfx = "" if str(args.gfx_backend).lower() == "null" else str(args.gfx_backend)
    init_params = inspect.signature(melee.Console.__init__).parameters
    console_kwargs: Dict[str, Any] = {
        "path": str(Path(args.dolphin_path).expanduser()),
        "slippi_port": live_port,
        "fullscreen": False,
        "save_replays": False,
        "tmp_home_directory": True,
    }
    if live_gfx:
        console_kwargs["gfx_backend"] = live_gfx
    if "online_delay" in init_params:
        console_kwargs["online_delay"] = 0
    if "blocking_input" in init_params:
        console_kwargs["blocking_input"] = False
    console = melee.Console(**console_kwargs)
    controller_self = melee.Controller(console=console, port=args.port)
    controller_opp: Optional[melee.Controller] = None
    if opp_type != "human":
        controller_opp = melee.Controller(console=console, port=args.opponent_port)

    use_instance_mh = _menu_helper_is_instance_method()
    mh_self = melee.MenuHelper() if use_instance_mh else None
    mh_opp = melee.MenuHelper() if use_instance_mh else None

    smashbot_opp = None
    if opp_type == "smashbot":
        from src.smashbot_adapter import SmashBotOpponent

        sb_dir = Path(args.smashbot_dir)
        if not sb_dir.is_absolute():
            sb_dir = Path(__file__).resolve().parent.parent / sb_dir
        smashbot_opp = SmashBotOpponent(
            console=console,
            controller=controller_opp,
            smashbot_dir=sb_dir,
            port=args.opponent_port,
            opponent_port=args.port,
            difficulty=int(args.smashbot_difficulty),
        )

    slippi_ai_opp = None
    if opp_type == "slippi_ai":
        from src.slippi_ai_adapter import SlippiAIOpponent, resolve_slippi_ai_model

        proj_root = Path(__file__).resolve().parent.parent
        sai_repo = Path(args.slippi_ai_repo)
        if not sai_repo.is_absolute():
            sai_repo = proj_root / sai_repo
        sai_models_dir = Path(args.slippi_ai_models_dir)
        if not sai_models_dir.is_absolute():
            sai_models_dir = proj_root / sai_models_dir
        sai_model = resolve_slippi_ai_model(sai_models_dir, opp_char_name, explicit_model=args.slippi_ai_model)
        slippi_ai_opp = SlippiAIOpponent(
            controller=controller_opp,
            model_path=sai_model,
            port=args.opponent_port,
            opponent_port=args.port,
            console_delay=0,
            temperature=args.temperature,
            num_threads=2,
            slippi_ai_repo=sai_repo,
        )

    if args.iso_path:
        console.run(iso_path=args.iso_path)
    else:
        console.run()

    connected = False
    for _ in range(8):
        if console.connect():
            connected = True
            break
        time.sleep(0.5)
    if not connected:
        raise RuntimeError(f"Failed to connect to Dolphin console on port {live_port}.")
    if not controller_self.connect():
        raise RuntimeError(f"Failed to connect controller on port {args.port}.")
    if controller_opp is not None and not controller_opp.connect():
        raise RuntimeError(f"Failed to connect opponent controller on port {args.opponent_port}.")

    in_match = False
    try:
        while True:
            gamestate = console.step()
            if gamestate is None:
                continue

            if gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                cur_frame = int(getattr(gamestate, "frame", -123))
                if cur_frame < 0 or args.port not in gamestate.players or args.opponent_port not in gamestate.players:
                    agent.reset()
                    if opp_ai_agent is not None:
                        opp_ai_agent.reset()
                    in_match = False
                    controller_self.release_all()
                    if slippi_ai_opp is not None:
                        slippi_ai_opp.act(gamestate)
                    elif controller_opp is not None and opp_type in ("ai", "smashbot"):
                        controller_opp.release_all()
                    continue

                if not in_match:
                    agent.reset()
                    if opp_ai_agent is not None:
                        opp_ai_agent.reset()
                    in_match = True
                decoded = agent.step(gamestate, self_port=args.port, opp_port=args.opponent_port)
                apply_action_to_controller(controller_self, decoded, flush=False)
                if opp_ai_agent is not None and controller_opp is not None:
                    opp_decoded = opp_ai_agent.step(gamestate, self_port=args.opponent_port, opp_port=args.port)
                    apply_action_to_controller(controller_opp, opp_decoded, flush=False)
                elif smashbot_opp is not None:
                    smashbot_opp.act(gamestate)
                elif slippi_ai_opp is not None:
                    slippi_ai_opp.act(gamestate)
            else:
                if in_match:
                    agent.reset()
                    if opp_ai_agent is not None:
                        opp_ai_agent.reset()
                    in_match = False
                if slippi_ai_opp is not None:
                    slippi_ai_opp.reset_for_new_match()

                if opp_type == "human":
                    _call_menu_helper(
                        mh_self,
                        gamestate,
                        controller_self,
                        self_char,
                        stage_enum,
                        cpu_level=0,
                        costume=0,
                        autostart=False,
                    )
                else:
                    opp_ready = _opp_css_ready(gamestate, args.opponent_port, opp_char, css_cpu_level)
                    _call_menu_helper(
                        mh_self,
                        gamestate,
                        controller_self,
                        self_char,
                        stage_enum,
                        cpu_level=0,
                        costume=0,
                        autostart=opp_ready,
                    )
                    _call_menu_helper(
                        mh_opp,
                        gamestate,
                        controller_opp,
                        opp_char,
                        stage_enum,
                        cpu_level=css_cpu_level,
                        costume=1,
                        autostart=False,
                    )
    finally:
        _safe_stop_console(console)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Dolphin inference bridge for Melee BC.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml to load eval_live defaults.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--dolphin-path", type=str, default=None)
    parser.add_argument("--iso-path", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--opponent-port", type=int, default=None)
    parser.add_argument("--cpu-level", type=int, default=None)
    parser.add_argument("--opponent-char", type=str, default=None)
    parser.add_argument("--opponent-type", choices=["cpu", "human", "smashbot", "ai", "slippi_ai"], default="cpu")
    parser.add_argument("--opponent-checkpoint", type=Path, default=None)
    parser.add_argument("--smashbot-dir", type=Path, default=Path("external/SmashBot"))
    parser.add_argument("--smashbot-difficulty", type=int, default=4)
    parser.add_argument("--slippi-ai-repo", type=Path, default=Path("external/slippi-ai"))
    parser.add_argument("--slippi-ai-models-dir", type=Path, default=Path("external/slippi-ai-models"))
    parser.add_argument("--slippi-ai-model", type=Path, default=None)
    parser.add_argument("--stage", type=str, default=None)
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sample-cstick", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sample-buttons", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mask-prev-action", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--button-threshold", type=float, default=None)
    parser.add_argument("--shield-threshold", type=float, default=None)
    parser.add_argument("--gru-window-mode", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-match-frames", type=int, default=None)
    parser.add_argument("--menu-timeout-sec", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--single-match", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--num-matches", type=int, default=None)
    parser.add_argument("--benchmark-stages", nargs="+", default=None)
    parser.add_argument("--gfx-backend", type=str, default=None)
    parser.add_argument("--emulation-speed", type=float, default=None)
    parser.add_argument("--blocking-input", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use-exi-inputs", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--enable-ffw", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--backend", choices=["local", "wsl_exiai"], default=None)
    parser.add_argument("--wsl-distro", type=str, default=None)
    parser.add_argument("--wsl-python", type=str, default=None)
    parser.add_argument("--wsl-dolphin-path", type=str, default=None)
    parser.add_argument("--slippi-port", type=int, default=51441)
    args = parser.parse_args()

    cfg_eval: Dict[str, Any] = {}
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_eval = (yaml.safe_load(f) or {}).get("eval_live", {})

    def _pick(arg_val: Any, cfg_key: str, default: Any) -> Any:
        if arg_val is not None:
            return arg_val
        if cfg_key in cfg_eval:
            return cfg_eval[cfg_key]
        return default

    args.dolphin_path = _pick(
        args.dolphin_path, "dolphin_path", r"C:\Users\aiden\AppData\Roaming\Slippi Launcher\netplay"
    )
    args.iso_path = _pick(args.iso_path, "iso_path", None)
    args.port = int(_pick(args.port, "port", 1))
    args.opponent_port = int(_pick(args.opponent_port, "opponent_port", 2))
    args.cpu_level = int(_pick(args.cpu_level, "cpu_level", 3))
    args.opponent_char = str(_pick(args.opponent_char, "opponent_char", "MARTH"))
    args.stage = str(_pick(args.stage, "stage", "BATTLEFIELD"))
    args.sample = bool(_pick(args.sample, "sample", True))
    args.sample_cstick = bool(_pick(args.sample_cstick, "sample_cstick", False))
    if args.sample_buttons is None and "sample_buttons" in cfg_eval:
        args.sample_buttons = cfg_eval["sample_buttons"]
    args.mask_prev_action = bool(_pick(args.mask_prev_action, "mask_prev_action", False))
    args.temperature = float(_pick(args.temperature, "temperature", 0.6))
    args.button_threshold = float(_pick(args.button_threshold, "button_threshold", 0.50))
    args.shield_threshold = float(_pick(args.shield_threshold, "shield_threshold", 0.65))
    # Preserve explicit None so LiveBCAgent can auto-select window mode by checkpoint type
    if args.gru_window_mode is None and "gru_window_mode" in cfg_eval:
        args.gru_window_mode = cfg_eval["gru_window_mode"]
    args.max_match_frames = int(_pick(args.max_match_frames, "max_match_frames", 29400))
    args.menu_timeout_sec = float(_pick(args.menu_timeout_sec, "menu_timeout_sec", 120.0))
    args.num_matches = int(_pick(args.num_matches, "benchmark_matches", 5))
    args.benchmark_stages = _pick(
        args.benchmark_stages, "benchmark_stages", ["BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY"]
    )
    args.gfx_backend = str(_pick(args.gfx_backend, "gfx_backend", "Null"))
    args.emulation_speed = float(_pick(args.emulation_speed, "emulation_speed", 0.0))
    args.blocking_input = bool(_pick(args.blocking_input, "blocking_input", False))
    args.use_exi_inputs = bool(_pick(args.use_exi_inputs, "use_exi_inputs", False))
    args.enable_ffw = bool(_pick(args.enable_ffw, "enable_ffw", False))
    args.backend = str(_pick(args.backend, "backend", "local"))
    args.wsl_distro = str(_pick(args.wsl_distro, "wsl_distro", "Ubuntu"))
    args.wsl_python = str(_pick(args.wsl_python, "wsl_python", "~/melee-bc-venv/bin/python"))
    args.wsl_dolphin_path = str(
        _pick(args.wsl_dolphin_path, "wsl_dolphin_path", "~/slippi-exiai/squashfs-root/AppRun")
    )

    if args.dry_run:
        run_dry_run(
            args.checkpoint,
            sample=args.sample,
            sample_cstick=args.sample_cstick,
            sample_buttons=args.sample_buttons,
            mask_prev_action=args.mask_prev_action,
            temperature=args.temperature,
            button_threshold=args.button_threshold,
            shield_threshold=args.shield_threshold,
            gru_window_mode=args.gru_window_mode,
        )
    elif args.benchmark:
        if not args.iso_path:
            raise SystemExit("--benchmark requires --iso-path (or --config with eval_live.iso_path)")
        result = evaluate_benchmark(
            checkpoint_path=args.checkpoint,
            iso_path=args.iso_path,
            stages=args.benchmark_stages,
            num_matches=args.num_matches,
            dolphin_path=args.dolphin_path,
            port=args.port,
            opponent_port=args.opponent_port,
            cpu_level=args.cpu_level,
            opponent_char=args.opponent_char,
            sample=args.sample,
            sample_cstick=args.sample_cstick,
            sample_buttons=args.sample_buttons,
            mask_prev_action=args.mask_prev_action,
            temperature=args.temperature,
            button_threshold=args.button_threshold,
            shield_threshold=args.shield_threshold,
            gru_window_mode=args.gru_window_mode,
            max_match_frames=args.max_match_frames,
            menu_timeout_sec=args.menu_timeout_sec,
            gfx_backend=args.gfx_backend,
            emulation_speed=args.emulation_speed,
            blocking_input=args.blocking_input,
            use_exi_inputs=args.use_exi_inputs,
            enable_ffw=args.enable_ffw,
            backend=args.backend,
            wsl_distro=args.wsl_distro,
            wsl_python=args.wsl_python,
            wsl_dolphin_path=args.wsl_dolphin_path,
        )
        print("Benchmark result:", json.dumps(result))
    elif args.single_match:
        if not args.iso_path:
            raise SystemExit("--single-match requires --iso-path (or --config with eval_live.iso_path)")
        result = evaluate_vs_cpu(
            checkpoint_path=args.checkpoint,
            iso_path=args.iso_path,
            dolphin_path=args.dolphin_path,
            port=args.port,
            opponent_port=args.opponent_port,
            cpu_level=args.cpu_level,
            opponent_char=args.opponent_char,
            stage=args.stage,
            sample=args.sample,
            sample_cstick=args.sample_cstick,
            sample_buttons=args.sample_buttons,
            mask_prev_action=args.mask_prev_action,
            temperature=args.temperature,
            button_threshold=args.button_threshold,
            shield_threshold=args.shield_threshold,
            gru_window_mode=args.gru_window_mode,
            max_match_frames=args.max_match_frames,
            menu_timeout_sec=args.menu_timeout_sec,
            gfx_backend=args.gfx_backend,
            emulation_speed=args.emulation_speed,
            blocking_input=args.blocking_input,
            use_exi_inputs=args.use_exi_inputs,
            enable_ffw=args.enable_ffw,
            backend=args.backend,
            wsl_distro=args.wsl_distro,
            wsl_python=args.wsl_python,
            wsl_dolphin_path=args.wsl_dolphin_path,
            slippi_port=args.slippi_port,
        )
        print("Single match result:", json.dumps(result))
    else:
        run_live(args)


if __name__ == "__main__":
    main()
