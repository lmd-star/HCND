"""Node-local latent dynamics, Eqs. (8)--(10)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NodeLocalDynamics(nn.Module):
    """Shared pointwise ``f_psi(h_i(t), t, v_i)`` without node mixing."""

    def __init__(self, latent_dim: int, time_scale: float) -> None:
        super().__init__()
        if time_scale <= 0:
            raise ValueError("time_scale must be positive.")
        self.time_scale = float(time_scale)
        self.network = nn.Sequential(
            nn.LayerNorm(2 * latent_dim + 1),
            nn.Linear(2 * latent_dim + 1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self,
        state: Tensor,
        query_time: Tensor,
        variable_embedding: Tensor,
    ) -> Tensor:
        if state.ndim != 4:
            raise ValueError("state must have shape [batch, query, variable, latent].")
        batch_size, n_queries, n_variables, latent_dim = state.shape
        if query_time.shape != (batch_size, n_queries, 1):
            raise ValueError("query_time must have shape [batch, query, 1].")
        if variable_embedding.shape != (n_variables, latent_dim):
            raise ValueError(
                "variable_embedding must have shape [variable, latent] matching state."
            )
        variable = variable_embedding[None, None].expand(
            batch_size, n_queries, -1, -1
        )
        normalized_time = (query_time / self.time_scale)[:, :, None].expand(
            -1, -1, n_variables, -1
        )
        return self.network(torch.cat((state, variable, normalized_time), dim=-1))
