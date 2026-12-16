"""Thin ONNX Runtime wrapper to run vladfi1/slippi-ai (Phillip II) checkpoints on Port 2."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Default character -> official compact (20 MB) slippi-ai ONNX model filename
SLIPPI_AI_DEFAULT_MODELS: Dict[str, str] = {
    "GANONDORF": "ganon_d18_ditto.onnx",
    "FOX": "fox_d18_imitation_v3.onnx",
    "MARTH": "marth_d18_imitation_v3.onnx",
    "FALCO": "falco_d18_imitation_v3.onnx",
}


def resolve_slippi_ai_model(models_dir: Path, opponent_char: str, explicit_model: Optional[Path] = None) -> Path:
    """Resolve an explicit .onnx path or pick the matching character model from external/slippi-ai-models/."""
    if explicit_model is not None:
        p = explicit_model if explicit_model.is_absolute() else (models_dir / explicit_model)
        if not p.is_file():
            p = explicit_model
        if not p.is_file():
            raise FileNotFoundError(f"slippi-ai ONNX model not found: {explicit_model}")
        return p.resolve()

    key = opponent_char.upper()
    if key not in SLIPPI_AI_DEFAULT_MODELS:
        raise ValueError(
            f"No default slippi-ai model for {opponent_char!r}; available: {sorted(SLIPPI_AI_DEFAULT_MODELS)}"
        )
    p = models_dir / SLIPPI_AI_DEFAULT_MODELS[key]
    if not p.is_file():
        raise FileNotFoundError(f"slippi-ai ONNX model not found at {p}")
    return p.resolve()


class SlippiAIOpponent:
    """Runs an exported slippi-ai ONNX policy on Port 2 (pure onnxruntime, no TF/JAX, no double-flush)."""

    def __init__(
        self,
        controller: Any,
        model_path: Path,
        port: int = 2,
        opponent_port: int = 1,
        console_delay: int = 0,
        temperature: float = 1.0,
        num_threads: int = 1,
        slippi_ai_repo: Optional[Path] = None,
    ) -> None:
        if slippi_ai_repo is not None:
            repo_str = str(Path(slippi_ai_repo).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        import numpy as np
        if not hasattr(np, "bool"):
            np.bool = np.bool_  # type: ignore[attr-defined]

        import melee
        import melee.console as _mc

        # Shim vladfi1 libmelee >= 0.47 symbols & __slots__ properties for upstream Windows libmelee
        if not hasattr(_mc, "get_dolphin_version"):
            _mc.get_dolphin_version = lambda *a, **kw: None  # type: ignore[attr-defined]
        if not hasattr(_mc, "DumpConfig"):
            _mc.DumpConfig = object  # type: ignore[attr-defined]
        if not hasattr(_mc, "DolphinBuild"):
            _mc.DolphinBuild = object  # type: ignore[attr-defined]
        if not hasattr(_mc, "default_dolphin_install_path"):
            _mc.default_dolphin_install_path = lambda *a, **kw: ""  # type: ignore[attr-defined]
        if not hasattr(melee.GameState, "fod_platforms"):
            melee.GameState.fod_platforms = None  # type: ignore[attr-defined]
        if not hasattr(melee.ControllerState, "processed_button"):
            melee.ControllerState.processed_button = property(lambda self: self.button)  # type: ignore[attr-defined]
        if not hasattr(melee.Projectile, "spawn_id"):
            melee.Projectile.spawn_id = property(lambda self: int(getattr(self, "frame", 0)))  # type: ignore[attr-defined]

        import onnxruntime as ort
        from slippi_ai import eval_lib, saving  # type: ignore[import-not-found]

        # Clamp ORT thread pool for parallel RL workers so workers don't contend across cores
        orig_session_options = ort.SessionOptions
        if num_threads > 0:

            def _make_opts(*args: Any, **kwargs: Any) -> Any:
                opts = orig_session_options(*args, **kwargs)
                opts.intra_op_num_threads = int(num_threads)
                opts.inter_op_num_threads = 1
                return opts

            ort.SessionOptions = _make_opts  # type: ignore[misc]

        try:
            state = saving.load_state_from_disk(str(Path(model_path).resolve()))
            name_map = state.get("name_map") or {}
            # Pick RL training name if present, else default/first valid name code in name_map
            rl_names = eval_lib.get_name_from_rl_state(state)
            if rl_names:
                name = rl_names[0]
            elif "Master Player" in name_map:
                name = "Master Player"
            elif name_map:
                name = next(iter(name_map.keys()))
            else:
                name = "Master Player"

            self.agent = eval_lib.build_agent(
                controller=controller,
                port=int(port),
                opponent_port=int(opponent_port),
                state=state,
                name=name,
                console_delay=int(console_delay),
                async_inference=False,
                sample_temperature=float(temperature),
                warmup=True,
                onnx={"providers": ["CPUExecutionProvider"], "cuda_graph": False},
            )
        finally:
            ort.SessionOptions = orig_session_options  # type: ignore[misc]

        self.port = int(port)
        self.opponent_port = int(opponent_port)
        self.controller = controller
        self.model_path = Path(model_path).resolve()
        self._parser_initialized = False
        self.error_count = 0
        self.last_error: Optional[str] = None

    def reset_for_new_match(self) -> None:
        self._parser_initialized = False

    def act(self, gamestate: Any) -> None:
        """Step slippi-ai (must be called starting from frame -123 so its delay queue & parser initialize)."""
        if self.port not in gamestate.players or self.opponent_port not in gamestate.players:
            self.controller.release_all()
            return
        try:
            # Ensure slippi-ai's internal Parser gets initialized even if frame -123 was skipped
            if not self._parser_initialized:
                from slippi_ai import eval_lib  # type: ignore[import-not-found]

                if not hasattr(self.agent, "_parser") or getattr(gamestate, "frame", -123) != -123:
                    self.agent._parser = eval_lib.Parser(ports=self.agent.players)
                self._parser_initialized = True
            self.agent.step(gamestate)
        except Exception as exc:
            self.error_count += 1
            if self.last_error is None:
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.controller.release_all()
