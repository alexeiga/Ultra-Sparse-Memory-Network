"""Build-time profiles for the two unsharded UltraMemV2 forward shapes."""
from dataclasses import dataclass
from math import isqrt


@dataclass(frozen=True)
class Shape:
    k: int
    d: int
    rows: int
    layer_rows: int

    def __post_init__(self):
        if (self.k, self.d) not in ((32, 192), (16, 512)):
            raise ValueError("Expected (K, Dp, Dv) = (32,192,192) or (16,512,512)")
        if not 1 <= self.layer_rows <= self.rows < 2**29 or self.rows * self.d >= 2**32:
            raise ValueError("Invalid table size")

    @property
    def tag(self):
        return f"k{self.k}_d{self.d}_n{self.rows}_l{self.layer_rows}"

    @property
    def defines(self):
        return dict(PV_K=self.k, PV_D=self.d, PV_N=self.rows, PV_L=self.layer_rows)


# run.sh and the default ModelConfig. Offsets are runtime row offsets.
PROFILES = {
    192: Shape(32, 192, 20*360**2, isqrt(10*360**2)**2),
    512: Shape(16, 512, 12*128**2, isqrt(12*128**2)**2),
}
