"""Discovery sampling contracts, independent of recurrent chunk sizes."""
DEFAULT_MICRO_CHUNK = 6
DEFAULT_MESO_CHUNK = 6

CALENDAR = "calendar-v1"
ROLLING = "rolling-28d-v1"
WINDOW_VERSIONS = {CALENDAR: "life-discovery-v1", ROLLING: "life-discovery-v2-rolling28"}
WINDOW_MODES = tuple(WINDOW_VERSIONS)


def check_window_mode(mode):
    if mode not in WINDOW_MODES:
        raise ValueError(f"Unknown Discovery window mode: {mode!r}")
    return mode


def checkpoint_window_mode(state):
    # Unversioned checkpoints predate rolling windows. Never reinterpret those weights.
    mode = check_window_mode(state.get("window_mode", CALENDAR))
    if state.get("version") != WINDOW_VERSIONS[mode]:
        raise ValueError("Incompatible Discovery checkpoint version for window mode")
    if state.get("report", {}).get("window_mode", mode) != mode:
        raise ValueError("Discovery checkpoint and report disagree on window mode")
    return mode
