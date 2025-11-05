from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class FeatureSubset:
    name: str
    start_index: int
    end_index: int  # inclusive
    color_bgr: Tuple[int, int, int]

    @property
    def count(self) -> int:
        return self.end_index - self.start_index + 1


# dlib 68-point model subsets and indices
FEATURES: List[FeatureSubset] = [
    FeatureSubset("Jaw", 0, 16, (64, 64, 255)),
    FeatureSubset("Left Glass Corner", 17, 21, (0, 128, 255)),
    FeatureSubset("Right Glass Corner", 22, 26, (0, 255, 255)),
    FeatureSubset("Nose", 27, 35, (0, 255, 0)),
    FeatureSubset("Glass Temples", 36, 41, (255, 128, 0)),
    FeatureSubset("Glass Front", 42, 47, (255, 0, 0)),
    FeatureSubset("Mouth", 48, 67, (255, 0, 255)),
]


def total_points() -> int:
    return 68


def subset_for_global_index(idx: int) -> FeatureSubset:
    for s in FEATURES:
        if s.start_index <= idx <= s.end_index:
            return s
    raise IndexError(f"Index {idx} out of range for 68-point model")


def current_subset_from_count(n_points: int) -> int:
    """Return current subset index (0..len(FEATURES)-1) given how many points are already collected."""
    for i, s in enumerate(FEATURES):
        if n_points <= s.end_index:
            # n_points is count, global indices 0..n_points-1 collected
            if n_points == 0:
                return 0
            # If collected exactly end of previous subset, move to this one
            return i
    return len(FEATURES) - 1
