"""Live Dolphin / libmelee inference bridge + self-contained dry-run verification."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Tuple

import melee
import numpy as np
import torch

from src.constants import BUTTON_NAMES, CHARACTER_INFO, STAGE_INFO, build_stage_maps
from src.encoding import decode_controller, encode_libmelee_frame
from src.model import build_model


class LiveBCAgent:
    """Maintains K-frame context window and finite-diff velocity state for live play."""

    def __init__(
        self,
        checkpoint_path: Path,
        sample: bool = False,
        temperature: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config: Dict[str, Any] = ckpt["config"]

        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        target_char = self.config["target_character"].upper()
        self.char_info = CHARACTER_INFO[target_char]
        self.max_jumps = int(self.char_info["max_jumps"])  # type: ignore[arg-type]
        self.stage_maps = build_stage_maps(self.config["stages"])
        self.context_frames = int(self.config["model"]["context_frames"])

        self.sample = bool(sample)
        self.temperature = max(float(temperature), 1e-4)

        self.frame_buffer: Deque[Tuple[np.ndarray, int, int, int]] = deque(maxlen=self.context_frames)
        self.prev_self_pos: Optional[Tuple[float, float]] = None
        self.prev_opp_pos: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.frame_buffer.clear()
        self.prev_self_pos = None
        self.prev_opp_pos = None

    @torch.no_grad()
    def step(self, gamestate: Any, self_port: int, opp_port: int) -> Dict[str, object]:
        me = gamestate.players[self_port]
        opp = gamestate.players[opp_port]

        frame_tuple = encode_libmelee_frame(
            gamestate=gamestate,
            self_port=self_port,
            opp_port=opp_port,
            stage_maps=self.stage_maps,
            max_jumps=self.max_jumps,
            fallback_stage_idx=0,
            prev_self_pos=self.prev_self_pos,
            prev_opp_pos=self.prev_opp_pos,
        )
        self.prev_self_pos = (float(me.x), float(me.y))
        self.prev_opp_pos = (float(opp.x), float(opp.y))
        self.frame_buffer.append(frame_tuple)

        frames_list = list(self.frame_buffer)
        while len(frames_list) < self.context_frames:
            frames_list.insert(0, frames_list[0])

        cont_np = np.stack([f[0] for f in frames_list], axis=0)
        self_act_np = np.array([f[1] for f in frames_list], dtype=np.int64)
        opp_act_np = np.array([f[2] for f in frames_list], dtype=np.int64)
        stage_np = np.array([f[3] for f in frames_list], dtype=np.int64)

        cont_t = torch.from_numpy(cont_np).unsqueeze(0).to(self.device)
        self_act_t = torch.from_numpy(self_act_np).unsqueeze(0).to(self.device)
        opp_act_t = torch.from_numpy(opp_act_np).unsqueeze(0).to(self.device)
        stage_t = torch.from_numpy(stage_np).unsqueeze(0).to(self.device)

        outputs = self.model(cont_t, self_act_t, opp_act_t, stage_t)
        main_logits = outputs["main_logits"][0]
        cstick_logits = outputs["cstick_logits"][0]
        button_logits = outputs["button_logits"][0]

        if self.sample:
            main_probs = torch.softmax(main_logits / self.temperature, dim=-1)
            cstick_probs = torch.softmax(cstick_logits / self.temperature, dim=-1)
            btn_probs = torch.sigmoid(button_logits / self.temperature)
            main_cls = int(torch.multinomial(main_probs, num_samples=1).item())
            cstick_cls = int(torch.multinomial(cstick_probs, num_samples=1).item())
            btn_vec = torch.bernoulli(btn_probs).to(torch.int64).cpu().numpy()
        else:
            main_cls = int(main_logits.argmax(dim=-1).item())
            cstick_cls = int(cstick_logits.argmax(dim=-1).item())
            btn_vec = (torch.sigmoid(button_logits) >= 0.5).to(torch.int64).cpu().numpy()

        return decode_controller(main_cls, cstick_cls, btn_vec)


def apply_action_to_controller(controller: Any, decoded: Dict[str, object]) -> None:
    """Send decoded stick centroids and buttons to a libmelee Controller."""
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


def run_dry_run(checkpoint_path: Path, sample: bool = False, temperature: float = 1.0) -> None:
    agent = LiveBCAgent(checkpoint_path=checkpoint_path, sample=sample, temperature=temperature)
    ctrl = _MockController()

    for frame_idx in range(30):
        me_player = SimpleNamespace(
            x=float(-20.0 + frame_idx * 1.2),
            y=float(0.0 if frame_idx < 15 else (frame_idx - 15) * 1.5),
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
            action=SimpleNamespace(value=14 if frame_idx < 15 else 25),
        )
        opp_player = SimpleNamespace(
            x=float(30.0 - frame_idx * 0.8),
            y=0.0,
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
            action=SimpleNamespace(value=14),
        )
        gs = SimpleNamespace(
            stage=melee.Stage.BATTLEFIELD,
            players={1: me_player, 2: opp_player},
        )
        decoded = agent.step(gs, self_port=1, opp_port=2)
        apply_action_to_controller(ctrl, decoded)

    assert ctrl.flushes == 30
    assert len(ctrl.main_history) == 30 and len(ctrl.c_history) == 30
    print(
        f"Dry-run PASSED (30 frames): sample_main={ctrl.main_history[0]}, "
        f"last_main={ctrl.main_history[-1]}, last_c={ctrl.c_history[-1]}, "
        f"last_buttons={ctrl.buttons_history[-1]}"
    )


def _resolve_enum_by_name(enum_cls: Any, name: str) -> Any:
    key = name.upper()
    if key in CHARACTER_INFO:
        key = str(CHARACTER_INFO[key]["libmelee_name"])
    elif key in STAGE_INFO:
        key = str(STAGE_INFO[key][3])
    return getattr(enum_cls, key)


def run_live(args: argparse.Namespace) -> None:
    agent = LiveBCAgent(
        checkpoint_path=args.checkpoint,
        sample=args.sample,
        temperature=args.temperature,
    )
    self_char = getattr(melee.Character, str(agent.char_info["libmelee_name"]))
    opp_char = _resolve_enum_by_name(melee.Character, args.opponent_char)
    stage_enum = _resolve_enum_by_name(melee.Stage, args.stage)

    console = melee.Console(path=args.dolphin_path)
    controller_self = melee.Controller(console=console, port=args.port)
    controller_opp = melee.Controller(console=console, port=args.opponent_port)

    if args.iso_path:
        console.run(iso_path=args.iso_path)
    else:
        console.run()

    if not console.connect():
        raise RuntimeError("Failed to connect to Dolphin console.")
    if not controller_self.connect():
        raise RuntimeError(f"Failed to connect controller on port {args.port}.")
    if not controller_opp.connect():
        raise RuntimeError(f"Failed to connect CPU controller on port {args.opponent_port}.")

    in_match = False
    while True:
        gamestate = console.step()
        if gamestate is None:
            continue

        if gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
            if not in_match:
                agent.reset()
                in_match = True
            if args.port in gamestate.players and args.opponent_port in gamestate.players:
                decoded = agent.step(gamestate, self_port=args.port, opp_port=args.opponent_port)
                apply_action_to_controller(controller_self, decoded)
            else:
                controller_self.release_all()
                controller_self.flush()
        else:
            if in_match:
                agent.reset()
                in_match = False

            melee.MenuHelper.menu_helper_simple(
                gamestate,
                controller_self,
                self_char,
                stage_enum,
                connect_code="",
                costume=0,
                autostart=True,
                swag=False,
            )
            melee.MenuHelper.menu_helper_simple(
                gamestate,
                controller_opp,
                opp_char,
                stage_enum,
                connect_code="",
                cpu_level=args.cpu_level,
                costume=1,
                autostart=True,
                swag=False,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Dolphin inference bridge for Melee BC.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument(
        "--dolphin-path",
        type=str,
        default=r"C:\Users\aiden\AppData\Roaming\Slippi Launcher\netplay",
    )
    parser.add_argument("--iso-path", type=str, default=None)
    parser.add_argument("--port", type=int, default=1)
    parser.add_argument("--opponent-port", type=int, default=2)
    parser.add_argument("--cpu-level", type=int, default=3)
    parser.add_argument("--opponent-char", type=str, default="MARTH")
    parser.add_argument("--stage", type=str, default="BATTLEFIELD")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run(args.checkpoint, sample=args.sample, temperature=args.temperature)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
