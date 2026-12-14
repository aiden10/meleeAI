"""Compatibility wrapper to run altf4/SmashBot on Port 2 inside our melee 0.49.0 ExiAI RL loop."""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any, Optional

import melee

_SHIM_APPLIED = False


def _unwrap_stage(stage_or_gs: Any) -> Any:
    """Accept either melee.Stage or melee.GameState (newer upstream libmelee passes GameState for FoD)."""
    if hasattr(stage_or_gs, "stage"):
        return stage_or_gs.stage
    return stage_or_gs


def apply_libmelee_compat_shim() -> None:
    """Bridge upstream libmelee API differences between altf4/SmashBot and vladfi1's melee 0.49.0 fork."""
    global _SHIM_APPLIED
    if _SHIM_APPLIED:
        return

    # 1. Restore legacy PlayerState/Projectile coordinate & ECB aliases used by FrameData.in_range & SmashBot
    ps = getattr(melee, "PlayerState", None)
    if ps is not None:
        if not hasattr(ps, "x"):
            ps.x = property(lambda self: self.position.x)  # type: ignore[attr-defined]
        if not hasattr(ps, "y"):
            ps.y = property(lambda self: self.position.y)  # type: ignore[attr-defined]
        if not hasattr(ps, "ecb_top"):
            ps.ecb_top = property(lambda self: (self.ecb.top.x, self.ecb.top.y))  # type: ignore[attr-defined]
        if not hasattr(ps, "ecb_bottom"):
            ps.ecb_bottom = property(lambda self: (self.ecb.bottom.x, self.ecb.bottom.y))  # type: ignore[attr-defined]
        if not hasattr(ps, "ecb_left"):
            ps.ecb_left = property(lambda self: (self.ecb.left.x, self.ecb.left.y))  # type: ignore[attr-defined]
        if not hasattr(ps, "ecb_right"):
            ps.ecb_right = property(lambda self: (self.ecb.right.x, self.ecb.right.y))  # type: ignore[attr-defined]

    proj = getattr(melee, "Projectile", None)
    if proj is not None:
        if not hasattr(proj, "x"):
            proj.x = property(lambda self: self.position.x)  # type: ignore[attr-defined]
        if not hasattr(proj, "y"):
            proj.y = property(lambda self: self.position.y)  # type: ignore[attr-defined]
        if not hasattr(proj, "x_speed"):
            proj.x_speed = property(lambda self: self.speed.x)  # type: ignore[attr-defined]
        if not hasattr(proj, "y_speed"):
            proj.y_speed = property(lambda self: self.speed.y)  # type: ignore[attr-defined]

    # 2. Wrap stage platform helpers to accept either Stage or GameState
    orig_top = melee.stages.top_platform_position
    orig_left = melee.stages.left_platform_position
    orig_right = melee.stages.right_platform_position
    orig_side = melee.stages.side_platform_position

    @functools.wraps(orig_top)
    def _top_platform_position(stage: Any) -> Any:
        return orig_top(_unwrap_stage(stage))

    @functools.wraps(orig_left)
    def _left_platform_position(stage: Any) -> Any:
        return orig_left(_unwrap_stage(stage))

    @functools.wraps(orig_right)
    def _right_platform_position(stage: Any) -> Any:
        return orig_right(_unwrap_stage(stage))

    @functools.wraps(orig_side)
    def _side_platform_position(right_platform: bool, stage: Any) -> Any:
        return orig_side(right_platform, _unwrap_stage(stage))

    melee.stages.top_platform_position = _top_platform_position
    melee.stages.left_platform_position = _left_platform_position
    melee.stages.right_platform_position = _right_platform_position
    melee.stages.side_platform_position = _side_platform_position
    melee.top_platform_position = _top_platform_position
    melee.left_platform_position = _left_platform_position
    melee.right_platform_position = _right_platform_position
    melee.side_platform_position = _side_platform_position

    # 3. Wrap FrameData methods that expect Stage (accept GameState too) & fix Action.UNKNOWN_ANIMATION bug
    fd_cls = melee.FrameData

    orig_in_range = fd_cls.in_range
    orig_roll_end = fd_cls.roll_end_position
    orig_project = fd_cls.project_hit_location

    @functools.wraps(orig_in_range)
    def _in_range(self: Any, attacker: Any, defender: Any, stage: Any) -> Any:
        return orig_in_range(self, attacker, defender, _unwrap_stage(stage))

    @functools.wraps(orig_roll_end)
    def _roll_end(self: Any, character_state: Any, stage: Any) -> Any:
        return orig_roll_end(self, character_state, _unwrap_stage(stage))

    @functools.wraps(orig_project)
    def _project_hit_location(self: Any, character_state: Any, stage: Any, frames: int = -1) -> Any:
        return orig_project(self, character_state, _unwrap_stage(stage), frames=frames)

    def _is_bmove(self: Any, character: Any, action: Any) -> bool:
        if action is None:
            return False
        unknown_act = getattr(melee.Action, "UNKNOWN_ANIMATION", None)
        if unknown_act is not None and action == unknown_act:
            return False
        if int(getattr(action, "value", -1)) == 0xFFFF:
            return False
        if character == melee.Character.PEACH and action in (
            melee.Action.LASER_GUN_PULL,
            melee.Action.NEUTRAL_B_CHARGING,
            melee.Action.NEUTRAL_B_ATTACKING,
            melee.Action.SWORD_DANCE_2_MID,
            melee.Action.SWORD_DANCE_1,
            melee.Action.SWORD_DANCE_2_HIGH,
        ):
            return False
        return int(action.value) >= int(melee.Action.LASER_GUN_PULL.value)

    fd_cls.in_range = _in_range  # type: ignore[method-assign]
    fd_cls.roll_end_position = _roll_end  # type: ignore[method-assign]
    fd_cls.project_hit_location = _project_hit_location  # type: ignore[method-assign]
    fd_cls.is_bmove = _is_bmove  # type: ignore[method-assign]

    _SHIM_APPLIED = True


class SmashBotOpponent:
    """Thin adapter around altf4/SmashBot ESAgent with libmelee 0.49.0 shims and safe error tracking."""

    def __init__(
        self,
        console: Any,
        controller: Any,
        smashbot_dir: Path,
        port: int = 2,
        opponent_port: int = 1,
        difficulty: int = 4,
    ) -> None:
        apply_libmelee_compat_shim()
        sb_path = str(Path(smashbot_dir).resolve())
        if sb_path not in sys.path:
            sys.path.insert(0, sb_path)

        from esagent import ESAgent  # type: ignore[import-not-found]

        self.port = int(port)
        self.opponent_port = int(opponent_port)
        self.controller = controller
        self.difficulty = int(difficulty)
        self.agent = ESAgent(
            dolphin=console,
            smashbot_port=self.port,
            opponent_port=self.opponent_port,
            controller=self.controller,
            difficulty=self.difficulty,
        )
        self.error_count = 0
        self.last_error: Optional[str] = None

    def act(self, gamestate: Any) -> None:
        """Advance SmashBot by one frame. Must be called AFTER Port-1 encodes gamestate (ESAgent mutates custom/projectiles)."""
        try:
            self.agent.act(gamestate)
        except Exception as exc:
            self.error_count += 1
            if self.last_error is None:
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.controller.release_all()
