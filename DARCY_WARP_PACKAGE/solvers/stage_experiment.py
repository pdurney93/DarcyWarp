# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in forward benchmarks of prescribed-stage physical closure."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class StageExperiment:
    linear: float
    head: float
    relative: float
    absolute: float
    local: float
    polish: float = 0.9
    adaptive: bool = False
    steady_linear: float | None = None

    def __post_init__(self):
        if self.steady_linear is not None and not 0 < self.steady_linear < 1:
            raise ValueError("Invalid steady forcing")
        for value in (self.absolute, self.local):
            if isinstance(value, bool) or not isfinite(value) or value < 0.:
                raise ValueError("Expected nonnegative finite absolute flow controls")
        for value in (self.linear, self.head, self.relative, self.polish):
            if isinstance(value, bool) or not isfinite(value) or value <= 0.:
                raise ValueError("Expected positive finite stage controls")
        if self.linear >= 1 or self.relative >= 1 or self.polish > 1 or type(self.adaptive) is not bool:
            raise ValueError("Invalid stage experiment")

    def validate_backend(self, native, direct):
        if native and self.absolute != self.local:
            raise ValueError("Rust shares the absolute flow bound between RMS and local checks")
        if self.adaptive and (native or direct):
            raise ValueError("Adaptive forcing requires Warp CUDA")
        if self.polish != .9 and not native:
            raise ValueError("The polishing fraction is a Rust control")

    def rust_options(self):
        return dict(npf_final_relative_tolerance=self.relative, npf_final_head_tolerance_m=self.head,
                    npf_final_physical_tolerance=self.absolute, linear_tolerance=self.linear,
                    polish_fraction=self.polish)
