from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


STAGE_LABELS = ("I", "II", "III", "IV")


@dataclass
class StagePartition:
    indices: dict[str, Tensor]
    stage_index_tensor: Tensor


def partition_by_stage(stage_index: Tensor) -> StagePartition:
    out: dict[str, Tensor] = {}
    for idx, label in enumerate(STAGE_LABELS, start=1):
        out[label] = (stage_index == idx).nonzero(as_tuple=True)[0]
    return StagePartition(indices=out, stage_index_tensor=stage_index)


def select_indices(partition: StagePartition, stages: list[str]) -> Tensor:
    parts = [partition.indices[s] for s in stages]
    return torch.cat(parts, dim=0)


def stratified_kfold(stage_index: Tensor, n_folds: int = 5, seed: int = 0) -> list[tuple[Tensor, Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    folds: list[list[Tensor]] = [[] for _ in range(n_folds)]
    for stage in range(1, 5):
        idx = (stage_index == stage).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.shape[0], generator=generator)]
        chunks = torch.tensor_split(idx, n_folds)
        for i, chunk in enumerate(chunks):
            folds[i].append(chunk)
    pairs: list[tuple[Tensor, Tensor]] = []
    for i in range(n_folds):
        test_idx = torch.cat(folds[i], dim=0)
        train_idx = torch.cat([torch.cat(folds[j], dim=0) for j in range(n_folds) if j != i], dim=0)
        pairs.append((train_idx, test_idx))
    return pairs
