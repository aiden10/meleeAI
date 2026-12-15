"""Canonical constants, character/stage mappings, stick centroids, mirror maps, and button bitmasks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Character mapping:
# slp_external_id: CSS character ID in .slp game.start.players
# internal_id: In-game character ID in .slp post.character and libmelee.Character (0..26)
# libmelee_name: Enum member name in melee.Character
# hf_dir: Directory name in erickfm/slippi-public-dataset-v3.7
# max_jumps: Maximum air/ground jumps for normalization
CHARACTER_INFO: Dict[str, Dict[str, object]] = {
    "MARIO": {"slp_external_id": 8, "internal_id": 0, "libmelee_name": "MARIO", "hf_dir": "MARIO", "max_jumps": 2},
    "FOX": {"slp_external_id": 2, "internal_id": 1, "libmelee_name": "FOX", "hf_dir": "FOX", "max_jumps": 2},
    "CAPTAIN_FALCON": {"slp_external_id": 0, "internal_id": 2, "libmelee_name": "CPTFALCON", "hf_dir": "CPTFALCON", "max_jumps": 2},
    "DONKEY_KONG": {"slp_external_id": 1, "internal_id": 3, "libmelee_name": "DK", "hf_dir": "DK", "max_jumps": 2},
    "KIRBY": {"slp_external_id": 4, "internal_id": 4, "libmelee_name": "KIRBY", "hf_dir": "KIRBY", "max_jumps": 6},
    "BOWSER": {"slp_external_id": 5, "internal_id": 5, "libmelee_name": "BOWSER", "hf_dir": "BOWSER", "max_jumps": 2},
    "LINK": {"slp_external_id": 6, "internal_id": 6, "libmelee_name": "LINK", "hf_dir": "LINK", "max_jumps": 2},
    "SHEIK": {"slp_external_id": 19, "internal_id": 7, "libmelee_name": "SHEIK", "hf_dir": "ZELDA_SHEIK", "max_jumps": 2},
    "NESS": {"slp_external_id": 11, "internal_id": 8, "libmelee_name": "NESS", "hf_dir": "NESS", "max_jumps": 2},
    "PEACH": {"slp_external_id": 12, "internal_id": 9, "libmelee_name": "PEACH", "hf_dir": "PEACH", "max_jumps": 2},
    "ICE_CLIMBERS": {"slp_external_id": 14, "internal_id": 10, "libmelee_name": "POPO", "hf_dir": "ICE_CLIMBERS", "max_jumps": 2},
    "PIKACHU": {"slp_external_id": 13, "internal_id": 12, "libmelee_name": "PIKACHU", "hf_dir": "PIKACHU", "max_jumps": 2},
    "SAMUS": {"slp_external_id": 16, "internal_id": 13, "libmelee_name": "SAMUS", "hf_dir": "SAMUS", "max_jumps": 2},
    "YOSHI": {"slp_external_id": 17, "internal_id": 14, "libmelee_name": "YOSHI", "hf_dir": "YOSHI", "max_jumps": 2},
    "JIGGLYPUFF": {"slp_external_id": 15, "internal_id": 15, "libmelee_name": "JIGGLYPUFF", "hf_dir": "JIGGLYPUFF", "max_jumps": 6},
    "MEWTWO": {"slp_external_id": 10, "internal_id": 16, "libmelee_name": "MEWTWO", "hf_dir": "MEWTWO", "max_jumps": 2},
    "LUIGI": {"slp_external_id": 7, "internal_id": 17, "libmelee_name": "LUIGI", "hf_dir": "LUIGI", "max_jumps": 2},
    "MARTH": {"slp_external_id": 9, "internal_id": 18, "libmelee_name": "MARTH", "hf_dir": "MARTH", "max_jumps": 2},
    "ZELDA": {"slp_external_id": 18, "internal_id": 19, "libmelee_name": "ZELDA", "hf_dir": "ZELDA_SHEIK", "max_jumps": 2},
    "YOUNG_LINK": {"slp_external_id": 21, "internal_id": 20, "libmelee_name": "YLINK", "hf_dir": "YLINK", "max_jumps": 2},
    "DR_MARIO": {"slp_external_id": 22, "internal_id": 21, "libmelee_name": "DOC", "hf_dir": "DOC", "max_jumps": 2},
    "FALCO": {"slp_external_id": 20, "internal_id": 22, "libmelee_name": "FALCO", "hf_dir": "FALCO", "max_jumps": 2},
    "PICHU": {"slp_external_id": 24, "internal_id": 23, "libmelee_name": "PICHU", "hf_dir": "PICHU", "max_jumps": 2},
    "GAME_AND_WATCH": {"slp_external_id": 3, "internal_id": 24, "libmelee_name": "GAMEANDWATCH", "hf_dir": "GAMEANDWATCH", "max_jumps": 2},
    "GANONDORF": {"slp_external_id": 25, "internal_id": 25, "libmelee_name": "GANONDORF", "hf_dir": "GANONDORF", "max_jumps": 2},
    "ROY": {"slp_external_id": 23, "internal_id": 26, "libmelee_name": "ROY", "hf_dir": "ROY", "max_jumps": 2},
}

# Canonical mapping for all 25 character folders in erickfm/slippi-public-dataset-v3.7
# hf_dir -> {"ext_ids": tuple[int, ...], "int_ids": tuple[int, ...], "max_jumps": int, "allow_follower": bool}
HF_MULTICHAR_DIRS: Dict[str, Dict[str, object]] = {
    "BOWSER": {"ext_ids": (5,), "int_ids": (5,), "max_jumps": 2, "allow_follower": False},
    "CPTFALCON": {"ext_ids": (0,), "int_ids": (2,), "max_jumps": 2, "allow_follower": False},
    "DK": {"ext_ids": (1,), "int_ids": (3,), "max_jumps": 2, "allow_follower": False},
    "DOC": {"ext_ids": (22,), "int_ids": (21,), "max_jumps": 2, "allow_follower": False},
    "FALCO": {"ext_ids": (20,), "int_ids": (22,), "max_jumps": 2, "allow_follower": False},
    "FOX": {"ext_ids": (2,), "int_ids": (1,), "max_jumps": 2, "allow_follower": False},
    "GAMEANDWATCH": {"ext_ids": (3,), "int_ids": (24,), "max_jumps": 2, "allow_follower": False},
    "GANONDORF": {"ext_ids": (25,), "int_ids": (25,), "max_jumps": 2, "allow_follower": False},
    "ICE_CLIMBERS": {"ext_ids": (14,), "int_ids": (10,), "max_jumps": 2, "allow_follower": True},
    "JIGGLYPUFF": {"ext_ids": (15,), "int_ids": (15,), "max_jumps": 6, "allow_follower": False},
    "KIRBY": {"ext_ids": (4,), "int_ids": (4,), "max_jumps": 6, "allow_follower": False},
    "LINK": {"ext_ids": (6,), "int_ids": (6,), "max_jumps": 2, "allow_follower": False},
    "LUIGI": {"ext_ids": (7,), "int_ids": (17,), "max_jumps": 2, "allow_follower": False},
    "MARIO": {"ext_ids": (8,), "int_ids": (0,), "max_jumps": 2, "allow_follower": False},
    "MARTH": {"ext_ids": (9,), "int_ids": (18,), "max_jumps": 2, "allow_follower": False},
    "MEWTWO": {"ext_ids": (10,), "int_ids": (16,), "max_jumps": 2, "allow_follower": False},
    "NESS": {"ext_ids": (11,), "int_ids": (8,), "max_jumps": 2, "allow_follower": False},
    "PEACH": {"ext_ids": (12,), "int_ids": (9,), "max_jumps": 2, "allow_follower": False},
    "PICHU": {"ext_ids": (24,), "int_ids": (23,), "max_jumps": 2, "allow_follower": False},
    "PIKACHU": {"ext_ids": (13,), "int_ids": (12,), "max_jumps": 2, "allow_follower": False},
    "ROY": {"ext_ids": (23,), "int_ids": (26,), "max_jumps": 2, "allow_follower": False},
    "SAMUS": {"ext_ids": (16,), "int_ids": (13,), "max_jumps": 2, "allow_follower": False},
    "YLINK": {"ext_ids": (21,), "int_ids": (20,), "max_jumps": 2, "allow_follower": False},
    "YOSHI": {"ext_ids": (17,), "int_ids": (14,), "max_jumps": 2, "allow_follower": False},
    "ZELDA_SHEIK": {"ext_ids": (18, 19), "int_ids": (19, 7), "max_jumps": 2, "allow_follower": False},
}

# Stage mapping:
# canonical_name -> (slp_external_id, libmelee_internal_id, edge_x, libmelee_name, filename_tags, bottom_bz_y)
STAGE_INFO: Dict[str, Tuple[int, int, float, str, Tuple[str, ...], float]] = {
    "BATTLEFIELD": (31, 24, 68.4, "BATTLEFIELD", ("(BF)",), -108.8),
    "FINAL_DESTINATION": (32, 25, 85.5657, "FINAL_DESTINATION", ("(FD)",), -140.0),
    "YOSHIS_STORY": (8, 6, 56.0, "YOSHIS_STORY", ("(YS)",), -91.0),
    "DREAM_LAND_64": (28, 26, 77.2713, "DREAMLAND", ("(DL)",), -123.0),
    "POKEMON_STADIUM": (3, 18, 87.75, "POKEMON_STADIUM", ("(PS)",), -111.0),
    "FOUNTAIN_OF_DREAMS": (2, 8, 63.3475, "FOUNTAIN_OF_DREAMS", ("(FOD)",), -146.25),
}

ALL_KNOWN_STAGE_TAGS: Tuple[str, ...] = tuple(
    tag.upper() for info in STAGE_INFO.values() for tag in info[4]
)


def build_stage_maps(stage_names: List[str]) -> Dict[str, object]:
    """Build deterministic canonical stage index maps for the configured whitelist."""
    slp_to_idx: Dict[int, int] = {}
    libmelee_to_idx: Dict[int, int] = {}
    idx_to_edge_x: Dict[int, float] = {}
    idx_to_bottom_bz: Dict[int, float] = {}
    idx_to_name: Dict[int, str] = {}
    whitelisted_tags = set()

    for idx, name in enumerate(stage_names):
        key = name.upper()
        if key not in STAGE_INFO:
            raise ValueError(f"Unknown stage name in config: {name!r}")
        slp_id, lib_id, edge_x, _, tags, bottom_bz = STAGE_INFO[key]
        slp_to_idx[slp_id] = idx
        libmelee_to_idx[lib_id] = idx
        idx_to_edge_x[idx] = edge_x
        idx_to_bottom_bz[idx] = bottom_bz
        idx_to_name[idx] = key
        for tag in tags:
            whitelisted_tags.add(tag.upper())

    non_whitelisted_tags = tuple(
        tag for tag in ALL_KNOWN_STAGE_TAGS if tag not in whitelisted_tags
    )
    return {
        "slp_to_idx": slp_to_idx,
        "libmelee_to_idx": libmelee_to_idx,
        "idx_to_edge_x": idx_to_edge_x,
        "idx_to_bottom_bz": idx_to_bottom_bz,
        "idx_to_name": idx_to_name,
        "non_whitelisted_filename_tags": non_whitelisted_tags,
    }


def _build_legacy_main_stick_centroids() -> Tuple[np.ndarray, np.ndarray]:
    """Legacy v1 17-class main stick centroids + exact horizontal mirror map."""
    centroids = np.zeros((17, 2), dtype=np.float32)
    for k in range(8):
        angle = math.radians(k * 45.0)
        cx = math.cos(angle)
        cy = math.sin(angle)
        centroids[1 + k] = (0.55 * cx, 0.55 * cy)
        centroids[9 + k] = (1.0 * cx, 1.0 * cy)
    # 0->0; octants 0<->4, 1<->3, 2<->2, 5<->7, 6<->6
    oct_mirror = [4, 3, 2, 1, 0, 7, 6, 5]
    mirror = np.zeros(17, dtype=np.int64)
    for k in range(8):
        mirror[1 + k] = 1 + oct_mirror[k]
        mirror[9 + k] = 9 + oct_mirror[k]
    return centroids, mirror


MAIN_STICK_CENTROIDS_V1, MAIN_STICK_MIRROR_MAP_V1 = _build_legacy_main_stick_centroids()
MAIN_STICK_CENTROIDS: np.ndarray = MAIN_STICK_CENTROIDS_V1.copy()
MAIN_STICK_MIRROR_MAP: np.ndarray = MAIN_STICK_MIRROR_MAP_V1.copy()


def load_stick_clusters(cluster_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load symmetric data-driven main stick centroids + mirror map (falls back to legacy 17-class)."""
    if cluster_path is not None and cluster_path.is_file():
        with open(cluster_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        centroids = np.asarray(data["centroids"], dtype=np.float32)
        mirror_map = np.asarray(data["mirror_map"], dtype=np.int64)
        return centroids, mirror_map
    return MAIN_STICK_CENTROIDS_V1.copy(), MAIN_STICK_MIRROR_MAP_V1.copy()


# 5 deterministic C-stick centroids: Neutral, Right, Up, Left, Down
CSTICK_CENTROIDS: np.ndarray = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ],
    dtype=np.float32,
)
# C-stick horizontal mirror map: 0->0, 1(Right)<->3(Left), 2(Up)->2, 4(Down)->4, 5(MASK)->5
CSTICK_MIRROR_MAP: np.ndarray = np.array([0, 3, 2, 1, 4, 5], dtype=np.int64)

# Slippi physical button bitmasks (pre-frame buttons_physical)
BTN_Z = 0x0010
BTN_R = 0x0020
BTN_L = 0x0040
BTN_A = 0x0100
BTN_B = 0x0200
BTN_X = 0x0400
BTN_Y = 0x0800

BUTTON_NAMES: Tuple[str, ...] = ("A", "B", "Jump", "Z", "Shield")

CONT_DIM_V1 = 25
CONT_DIM_V2 = 28
CONT_DIM_V3 = 38
CONT_DIM = CONT_DIM_V3
MAX_PROJECTILES = 2
PROJ_FEAT_PER_ITEM = 5
PROJ_DIM = MAX_PROJECTILES * PROJ_FEAT_PER_ITEM  # 10

HITSTUN_ACTION_MIN = 75
HITSTUN_ACTION_MAX = 91
SHIELDSTUN_ACTION_ID = 181

SELF_ACTION_MAX = 399
OPP_ACTION_MAX = 341
OPP_CHAR_MAX_VALID = 26
OPP_CHAR_UNKNOWN = 27
OPP_CHAR_VOCAB = 28
SELF_CHAR_VOCAB = 28
NEUTRAL_STICK_RADIUS = 0.25
TRIGGER_THRESHOLD = 0.85

# Continuous feature slices affected by horizontal mirroring (filtered by < cont_dim in dataset.py)
CONT_MIRROR_NEGATE_INDICES: Tuple[int, ...] = (0, 6, 7, 14, 20, 28, 30)
CONT_MIRROR_FLIP_INDICES: Tuple[int, ...] = (10, 22)

# Continuous feature slices perturbed by anti-SD Gaussian noise during training (positions, velocities, ledge dx/dy)
INPUT_NOISE_CONT_INDICES: Tuple[int, ...] = (0, 1, 6, 7, 8, 14, 15, 20, 21, 28, 29)

# 11 valid Melee button combinations covering 99.87% of human frames:
# Bit order: A=1, B=2, Jump=4, Z=8, Shield=16
BUTTON_COMBO_BITMASKS: Tuple[int, ...] = (
    0,   # 0: NONE
    1,   # 1: A
    2,   # 2: B
    4,   # 3: Jump
    8,   # 4: Z
    16,  # 5: Shield
    20,  # 6: Jump+Shield (wavedash / jump-cancel shield)
    17,  # 7: A+Shield (shield grab)
    5,   # 8: A+Jump (instant aerial)
    18,  # 9: B+Shield (Up-B OoS)
    12,  # 10: Jump+Z (JC grab / aerial)
)


def _build_button_combo_tables() -> Tuple[np.ndarray, np.ndarray]:
    vectors = np.zeros((len(BUTTON_COMBO_BITMASKS), len(BUTTON_NAMES)), dtype=np.float32)
    mask_to_idx: Dict[int, int] = {}
    for idx, mask in enumerate(BUTTON_COMBO_BITMASKS):
        mask_to_idx[mask] = idx
        for bit in range(len(BUTTON_NAMES)):
            if (mask >> bit) & 1:
                vectors[idx, bit] = 1.0

    # Map all 32 possible 5-bit masks to the closest valid combo (exact match if present, else highest-overlap valid subset)
    lut = np.zeros(32, dtype=np.int64)
    for raw_mask in range(32):
        if raw_mask in mask_to_idx:
            lut[raw_mask] = mask_to_idx[raw_mask]
            continue
        best_idx = 0
        best_score = (-1, -1)
        for idx, valid_mask in enumerate(BUTTON_COMBO_BITMASKS):
            if (valid_mask & ~raw_mask) == 0:  # valid_mask is a subset of raw_mask
                overlap = bin(valid_mask & raw_mask).count("1")
                # Prefer non-Shield attacks/jumps/Z over plain Shield on rare multi-press overlaps
                priority = 1 if (valid_mask & 0b01111) else 0
                score = (overlap, priority)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        lut[raw_mask] = best_idx
    return vectors, lut


BUTTON_COMBO_VECTORS, BITMASK_TO_COMBO_IDX = _build_button_combo_tables()
