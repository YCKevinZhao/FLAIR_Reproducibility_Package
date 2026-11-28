"""Main-model forward pass shared by training and inference."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from model_factory import ensure_same_device, get_module_device


def train_experiment(system: SimpleNamespace, train_loader, val_loader, test_loader, cfg):
    """Keep the training API used by the historical Reliability model interfaces."""
    package_root = str(Path(__file__).resolve().parents[2])
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    from reproduction.main_model.training_loop import train_experiment as run_training

    return run_training(system, train_loader, val_loader, test_loader, cfg)


def move_batch_to_device(batch: Any, device: torch.device, non_blocking: bool = True):
    if hasattr(batch, "to"):
        return batch.to(device, non_blocking=non_blocking)
    return batch


def get_module_dtype(module) -> torch.dtype:
    try:
        return next(module.parameters()).dtype
    except StopIteration:
        return torch.float32


def _get_solvent_feat(batch) -> torch.Tensor:
    if hasattr(batch, "solvent_feat"):
        feat = batch.solvent_feat
    elif hasattr(batch, "solv_cond"):
        feat = batch.solv_cond
    else:
        raise ValueError("batch  solvent_feat / solv_cond。 data_loading.py 。")

    if not isinstance(feat, torch.Tensor):
        feat = torch.as_tensor(feat)

    if feat.ndim == 1:
        feat = feat.view(1, -1)
    elif feat.ndim == 3 and feat.size(1) == 1:
        feat = feat.view(feat.size(0), feat.size(-1))
    elif feat.ndim != 2:
        raise ValueError(f"solvent_feat  [B,D]  [B,1,D]， {tuple(feat.shape)}")

    return feat.float()


def _get_solvent_graph_output(
    batch,
    system: SimpleNamespace,
    *,
    return_node_embeddings: bool = False,
):
    if not hasattr(batch, "solvent_x"):
        raise ValueError("batch  solvent_x。 data_loading.py 。")
    if not hasattr(batch, "solvent_edge_index"):
        raise ValueError("batch  solvent_edge_index。 data_loading.py 。")

    work_device = ensure_same_device(system.mol_encoder, system.mlp, system.sol_encoder)
    if getattr(system, "use_fusion_self_attention", False):
        work_device = ensure_same_device(
            system.mol_encoder, system.mlp, system.sol_encoder, system.fusion_encoder
        )
    work_dtype = get_module_dtype(system.mlp)

    sol_x = batch.solvent_x.to(device=work_device, dtype=work_dtype, non_blocking=True)
    sol_edge_index = batch.solvent_edge_index.to(device=work_device, non_blocking=True)

    if hasattr(batch, "solvent_x_batch"):
        sol_batch = batch.solvent_x_batch.to(device=work_device, non_blocking=True)
    else:
        sol_batch = torch.zeros(sol_x.size(0), dtype=torch.long, device=work_device)

    use_edge_attr = bool(getattr(system, "use_solvent_edge_attr", False))
    if use_edge_attr and hasattr(batch, "solvent_edge_attr"):
        sol_edge_attr = batch.solvent_edge_attr.to(
            device=work_device, dtype=work_dtype, non_blocking=True
        )
    else:
        sol_edge_attr = None

    if return_node_embeddings:
        sol_vec, solvent_node_tokens = system.sol_encoder(
            x=sol_x,
            edge_index=sol_edge_index,
            batch=sol_batch,
            edge_attr=sol_edge_attr,
            return_node_embeddings=True,
        )
        return sol_vec, solvent_node_tokens, sol_batch

    sol_vec = system.sol_encoder(
        x=sol_x,
        edge_index=sol_edge_index,
        batch=sol_batch,
        edge_attr=sol_edge_attr,
    )

    return sol_vec


def _get_solvent_graph_vec(batch, system: SimpleNamespace) -> torch.Tensor:
    return _get_solvent_graph_output(batch, system, return_node_embeddings=False)


def build_x_vec(batch, system: SimpleNamespace) -> torch.Tensor:
    modules_for_device = [system.mol_encoder, system.mlp]
    if getattr(system, "use_solvent_graph_encoder", False):
        modules_for_device.append(system.sol_encoder)
    if getattr(system, "use_fusion_self_attention", False):
        modules_for_device.append(system.fusion_encoder)

    work_device = ensure_same_device(*modules_for_device)
    work_dtype = get_module_dtype(system.mlp)

    use_fusion = bool(getattr(system, "use_fusion_self_attention", False))

    if use_fusion:

        mol_vec, solute_node_tokens = system.mol_encoder(data=batch, return_node_embeddings=True)
        if solute_node_tokens is None:
            raise ValueError(" mol_encoder  solute_node_tokens，" " token-level Self-Attention。")

        if not getattr(system, "use_solvent_graph_encoder", False):
            raise ValueError(
                "token-level Self-Attention  solvent graph encoder，"
                " solvent_graph_encoder_type='transformer'。"
            )

        sol_vec, solvent_node_tokens, solvent_batch = _get_solvent_graph_output(
            batch,
            system,
            return_node_embeddings=True,
        )

        if hasattr(batch, "batch") and batch.batch is not None:
            solute_batch = batch.batch.to(device=work_device, non_blocking=True)
        else:
            solute_batch = torch.zeros(
                solute_node_tokens.size(0),
                dtype=torch.long,
                device=work_device,
            )
    else:
        mol_vec = system.mol_encoder(data=batch)
        solute_node_tokens = None
        solute_batch = None
        solvent_node_tokens = None
        solvent_batch = None

        if getattr(system, "use_solvent_graph_encoder", False):
            sol_vec = _get_solvent_graph_vec(batch, system)
        else:
            sol_vec = _get_solvent_feat(batch).to(
                device=work_device, dtype=work_dtype, non_blocking=True
            )

    if mol_vec.device != work_device or mol_vec.dtype != work_dtype:
        mol_vec = mol_vec.to(device=work_device, dtype=work_dtype, non_blocking=True)

    if sol_vec.device != work_device or sol_vec.dtype != work_dtype:
        sol_vec = sol_vec.to(device=work_device, dtype=work_dtype, non_blocking=True)

    if use_fusion:
        solute_node_tokens = solute_node_tokens.to(
            device=work_device, dtype=work_dtype, non_blocking=True
        )
        solvent_node_tokens = solvent_node_tokens.to(
            device=work_device, dtype=work_dtype, non_blocking=True
        )
        solute_batch = solute_batch.to(device=work_device, non_blocking=True)
        solvent_batch = solvent_batch.to(device=work_device, non_blocking=True)

        interaction_vec = system.fusion_encoder(
            solute_tokens=solute_node_tokens,
            solute_batch=solute_batch,
            solvent_tokens=solvent_node_tokens,
            solvent_batch=solvent_batch,
        )

        if interaction_vec.device != work_device or interaction_vec.dtype != work_dtype:
            interaction_vec = interaction_vec.to(
                device=work_device, dtype=work_dtype, non_blocking=True
            )

        x_vec = torch.cat([mol_vec, sol_vec, interaction_vec], dim=1)
    else:

        x_vec = torch.cat([mol_vec, sol_vec], dim=1)

    if x_vec.ndim != 2 or x_vec.size(1) != system.mlp_input_dim:
        raise ValueError(f"build_x_vec ： [B, {system.mlp_input_dim}]， {tuple(x_vec.shape)}")

    return x_vec
