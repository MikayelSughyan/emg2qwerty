# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator, Iterable, Sequence
from pathlib import Path
from typing import Any

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn

_NO_DECAY_MODULE_TYPES = (
    nn.modules.batchnorm._NormBase,
    nn.modules.instancenorm._InstanceNorm,
    nn.GroupNorm,
    nn.LayerNorm,
)

def build_optimizer_params(module: nn.Module,
                           optimizer_config: DictConfig
) -> Iterable[nn.Parameter] | list[dict[str, Any]]:
    """Build parameter groups for the optimizer, excluding normalization layers,
    biases, and 1D parameters from weight decay when weight decay is enabled."""
    weight_decay = optimizer_config.get("weight_decay", None)
    target = str(optimizer_config.get("_target_", ""))
    has_weight_decay = (
        float(weight_decay) > 0.0
        if weight_decay is not None
        else target.endswith("AdamW")
    )
    if not has_weight_decay:
        return module.parameters()

    norm_param_ids = {
        id(p)
        for m in module.modules()
        if isinstance(m, _NO_DECAY_MODULE_TYPES)
        for p in m.parameters(recurse=False)
    }

    decay_params:    list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if (
            id(param) in norm_param_ids
            or name.endswith("bias")
            or param.ndim < 2
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return param_groups

def instantiate_optimizer_and_scheduler(
    # params: Iterator[nn.Parameter],
    params: Iterable[nn.Parameter] | Sequence[dict[str, Any]],
    optimizer_config: DictConfig,
    lr_scheduler_config: DictConfig,
) -> dict[str, Any]:
    optimizer = instantiate(optimizer_config, params)
    scheduler = instantiate(lr_scheduler_config.scheduler, optimizer)
    lr_scheduler = instantiate(lr_scheduler_config, scheduler=scheduler)
    return {
        "optimizer": optimizer,
        "lr_scheduler": OmegaConf.to_container(lr_scheduler),
    }


def get_last_checkpoint(checkpoint_dir: Path) -> Path | None:
    checkpoints = list(checkpoint_dir.glob("*.ckpt"))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda p: p.stat().st_mtime)


def cpus_per_task(gpus_per_node: int, tasks_per_node: int, num_workers: int) -> int:
    """Number of CPUs to request per task per node taking into account
    the number of GPUs and dataloading workers."""
    gpus_per_task = gpus_per_node // tasks_per_node
    if gpus_per_task <= 0:
        return num_workers + 1
    else:
        return (num_workers + 1) * gpus_per_task
