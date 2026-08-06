"""Generic hypergraph coupling, Eqs. (3)--(10)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _validate_incidence(incidence: Tensor) -> Tensor:
    if not isinstance(incidence, Tensor):
        raise TypeError("incidence must be a torch.Tensor.")
    if incidence.ndim != 2 or incidence.shape[0] < 1 or incidence.shape[1] < 1:
        raise ValueError("incidence must have shape [variables, hyperedges].")
    incidence = incidence.detach().to(dtype=torch.float32).clone()
    if not bool(torch.isfinite(incidence).all()):
        raise ValueError("incidence must contain only finite values.")
    if not bool(((incidence == 0) | (incidence == 1)).all()):
        raise ValueError("incidence must be binary.")
    if bool((incidence.sum(dim=0) < 2).any()):
        raise ValueError("every hyperedge must contain at least two variables.")
    if bool((incidence.sum(dim=1) == 0).any()):
        raise ValueError("every variable must belong to at least one hyperedge.")
    return incidence


def weighted_normalized_laplacian(
    incidence: Tensor,
    edge_weights: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute the weighted normalized hypergraph Laplacian in Eq. (6)."""

    if incidence.ndim != 2:
        raise ValueError("incidence must have shape [variables, hyperedges].")
    if edge_weights.shape != (incidence.shape[1],):
        raise ValueError("edge_weights must contain one value per hyperedge.")
    edge_degree = incidence.sum(dim=0).clamp_min(eps)
    node_degree = (incidence * edge_weights[None]).sum(dim=1).clamp_min(eps)
    inverse_node_sqrt = node_degree.rsqrt()
    propagation = (
        inverse_node_sqrt[:, None]
        * incidence
        * edge_weights[None]
        * edge_degree.reciprocal()[None]
    ) @ (incidence.T * inverse_node_sqrt[None])
    identity = torch.eye(
        incidence.shape[0], dtype=incidence.dtype, device=incidence.device
    )
    return identity - propagation


class DomainHypergraph(nn.Module):
    """Fixed memberships with learnable edge weights and coupling strength."""

    def __init__(self, incidence: Tensor, initial_strength: float = 0.1) -> None:
        super().__init__()
        if initial_strength <= 0:
            raise ValueError("initial_strength must be positive.")
        incidence = _validate_incidence(incidence)
        self.register_buffer("incidence", incidence, persistent=True)
        self.edge_logits = nn.Parameter(torch.zeros(incidence.shape[1]))
        initial = torch.tensor(float(initial_strength), dtype=incidence.dtype)
        self.raw_strength = nn.Parameter(torch.log(torch.expm1(initial)))

    @property
    def edge_weights(self) -> Tensor:
        """Positive relative weights with an initial value of one per edge."""

        return self.edge_logits.numel() * torch.softmax(self.edge_logits, dim=0)

    @property
    def strength(self) -> Tensor:
        """Nonnegative global coupling coefficient ``kappa``."""

        return F.softplus(self.raw_strength)

    @property
    def laplacian(self) -> Tensor:
        return weighted_normalized_laplacian(self.incidence, self.edge_weights)

    def forward(self, state: Tensor) -> Tensor:
        if state.shape[-2] != self.incidence.shape[0]:
            raise ValueError(
                f"Hypergraph expects {self.incidence.shape[0]} variables, "
                f"received {state.shape[-2]}."
            )
        return -self.strength * torch.einsum(
            "nm,...md->...nd", self.laplacian, state
        )
