"""Teacher block <-> student stage mapping (0-based indices)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LayerMapping:
    teacher_blocks: tuple[int, ...] = (3, 5, 7, 11)
    student_stages: tuple[int, ...] = (0, 1, 2, 3)

    def __post_init__(self):
        if len(self.teacher_blocks) != len(self.student_stages):
            raise ValueError("teacher_blocks and student_stages must have equal length")

    def pairs(self):
        return list(zip(self.student_stages, self.teacher_blocks))


DEFAULT_MAPPING = LayerMapping()
