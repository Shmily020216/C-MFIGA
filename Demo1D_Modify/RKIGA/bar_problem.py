"""Shared definition of the one-dimensional uniformly loaded bar benchmark."""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class BarProblem1D:
    Length: float = 1.0
    Modulus: float = 1.0
    Area: float = 1.0
    Body_force: float = 1.0
    Left_displacement: float = 0.0
    Right_traction: float = 0.0

    def __post_init__(self):
        if self.Length <= 0.0:
            raise ValueError("Length must be positive")
        if self.Modulus <= 0.0:
            raise ValueError("Modulus must be positive")
        if self.Area <= 0.0:
            raise ValueError("Area must be positive")

    @property
    def Axial_Rigidity(self) -> float:
        return self.Modulus * self.Area

    def distributed_load(self, x):
        """Return A*b in -(EA*u')'=A*b."""
        x = np.asarray(x)
        return np.zeros_like(x, dtype=float) + self.Area * self.Body_force

    def exact_displacement(self, x):
        """Exact solution for u(0)=u0 and EA*u'(L)=Right_traction."""
        x = np.asarray(x)
        slope_at_right = self.Right_traction / self.Axial_Rigidity
        return (
            self.Left_displacement
            + slope_at_right * x
            + self.Body_force
            * (self.Length * x - 0.5 * x**2)
            / self.Modulus
        )

    def exact_strain(self, x):
        x = np.asarray(x)
        return (
            self.Right_traction / self.Axial_Rigidity
            + self.Body_force * (self.Length - x) / self.Modulus
        )

    def exact_stress(self, x):
        return self.Modulus * self.exact_strain(x)

ORIGINAL_C_HIDENN_BAR = BarProblem1D()
