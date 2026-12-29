"""Rolling-element bearing defect frequencies.

For a bearing with n balls of diameter d on pitch diameter D and contact angle
phi, turning at shaft frequency fr (Hz), with a stationary outer race:

    BPFO = n/2 * fr * (1 - d/D cos(phi))        ball pass, outer race
    BPFI = n/2 * fr * (1 + d/D cos(phi))        ball pass, inner race
    FTF  = 1/2 * fr * (1 - d/D cos(phi))        cage (fundamental train)
    BSF  = D/(2d) * fr * (1 - (d/D cos(phi))^2) ball spin

A spall on a ball touches both races once per spin, so ball faults usually
show up at 2*BSF.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BearingGeometry:
    name: str
    n_balls: int
    ball_diameter: float  # mm
    pitch_diameter: float  # mm
    contact_angle_deg: float = 0.0

    @property
    def _ratio(self) -> float:
        return self.ball_diameter / self.pitch_diameter * math.cos(math.radians(self.contact_angle_deg))

    def bpfo(self, fr: float) -> float:
        return self.n_balls / 2 * fr * (1 - self._ratio)

    def bpfi(self, fr: float) -> float:
        return self.n_balls / 2 * fr * (1 + self._ratio)

    def ftf(self, fr: float) -> float:
        return 0.5 * fr * (1 - self._ratio)

    def bsf(self, fr: float) -> float:
        return self.pitch_diameter / (2 * self.ball_diameter) * fr * (1 - self._ratio**2)

    def defect_frequencies(self, rpm: float) -> dict[str, float]:
        fr = rpm / 60.0
        return {
            "shaft": fr,
            "ftf": self.ftf(fr),
            "bpfo": self.bpfo(fr),
            "bpfi": self.bpfi(fr),
            "bsf2": 2 * self.bsf(fr),
        }


# Drive-end bearing on the Case Western Reserve University test rig:
# SKF 6205-2RS JEM deep groove ball bearing, 9 balls,
# ball diameter 0.3126 in, pitch diameter 1.537 in.
CWRU_DRIVE_END = BearingGeometry(
    name="SKF 6205-2RS JEM",
    n_balls=9,
    ball_diameter=0.3126 * 25.4,
    pitch_diameter=1.537 * 25.4,
)
