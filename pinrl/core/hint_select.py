"""Pick the hint whose teacher distribution stays closest to the student's (exp1 §3.2)."""

from __future__ import annotations

import torch


def topk_overlap(student_topk: torch.Tensor, teacher_topk: torch.Tensor) -> int:
    """O = sum_t |TopK_student(t) ∩ TopK_teacher(t)|. Inputs: token ids, shape [T, K]."""
    if student_topk.shape != teacher_topk.shape:
        raise ValueError(f"shape mismatch {tuple(student_topk.shape)} vs {tuple(teacher_topk.shape)}")
    return int((student_topk[:, :, None] == teacher_topk[:, None, :]).any(-1).sum())
