"""Typed, torch-free configuration dataclass for KEEPER's online rollout buffer plugin (``rollouts``)."""

from __future__ import annotations

from dataclasses import dataclass, field

from keeper.data.config import BaseDataConfig

ROLLOUT_OUTCOMES = ("online_success", "online_failure")           # canonical Stage-3 outcome subset names


@dataclass
class RolloutDataConfig(BaseDataConfig):
    """Settings for loading collected online rollouts stored as portable per-task HDF5 files.

    Subsets correspond directly to outcome categories (``"online_success"``,
    ``"online_failure"``), so ``MixtureDataConfig`` can enforce exact
    stratified target fractions across ``{demo, online_success, online_failure}``
    (docs/keeper_training.md §5).
    """

    name: str = "rollouts"                                        # dataset plugin under keeper/data/sources/rollouts/
    root: str = "data/rollouts"                                   # folder holding <outcome>/*_rollouts.h5
    subsets: list[str] = field(default_factory=lambda: list(ROLLOUT_OUTCOMES))
    val_subsets: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=lambda: ["agentview", "eye_in_hand"])
    proprio_keys: list[str] = field(default_factory=lambda: ["ee_pos", "ee_ori", "gripper_states", "joint_states"])
    control_hz: float = 20.0                                      # env control rate recorded on rollout collection

    def __post_init__(self) -> None:
        """Validate plugin name, outcome subsets, and positive control rate."""
        super().__post_init__()
        if self.name != "rollouts":
            raise ValueError(f"RolloutDataConfig.name must be 'rollouts'; got {self.name!r}")
        if not self.subsets:
            raise ValueError("rollouts.subsets must contain at least one outcome subset")
        if self.control_hz <= 0.0:
            raise ValueError(f"rollouts.control_hz must be > 0; got {self.control_hz}")
