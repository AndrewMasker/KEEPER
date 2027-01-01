"""Simulator-agnostic manipulation environment protocol for KEEPER evaluation and Stage-3 rollouts.

Kept strictly ``torch``-free and simulator-free so evaluation suites and tests
can inject lightweight fake environments without importing MuJoCo or OpenGL
(see AGENTS.md).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ManipEnv(Protocol):
    """Duck-typed closed-loop manipulation environment contract.

    Every observation dict returned by ``reset()`` and ``step()`` has the
    canonical layout::

        {
            "rgb": {cam_name: np.ndarray(H, W, 3) uint8 upright, un-mirrored},
            "proprio": {field_name: np.ndarray(d_k,) float32 raw physical units},
        }
    """

    task: str                                                     # canonical task identifier
    prompt: str                                                   # natural-language goal command
    cameras: tuple[str, ...]                                      # ordered logical camera names
    proprio_keys: tuple[str, ...]                                 # available proprioception field names
    control_hz: float                                             # env control frequency in Hz

    def reset(self, *, init_state_idx: int | None = None) -> dict[str, Any]:
        """Reset episode (optionally to a deterministic benchmark initial state) and return initial obs dict."""
        ...

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute one raw env action ``(action_dim,)`` -> ``(obs, reward, done, info)``."""
        ...

    def check_success(self) -> bool:
        """True if the simulator's task goal predicate is currently satisfied."""
        ...

    def close(self) -> None:
        """Release simulator / rendering resources."""
        ...
