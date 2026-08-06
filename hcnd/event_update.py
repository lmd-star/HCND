"""Event-triggered variable-state updates, Eqs. (11)--(14)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class EventEncoder(nn.Module):
    """Shared encoder for value, elapsed time, and variable identity."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(latent_dim + 2),
            nn.Linear(latent_dim + 2, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self,
        values: Tensor,
        elapsed: Tensor,
        variable_embedding: Tensor,
    ) -> Tensor:
        variable = variable_embedding.unsqueeze(0).expand(values.shape[0], -1, -1)
        features = torch.cat((values[..., None], elapsed[..., None], variable), dim=-1)
        return self.network(features)


class EventBoundaryUpdate(nn.Module):
    """Update observed variables and leave unobserved variables unchanged."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.encoder = EventEncoder(latent_dim)
        self.cell = nn.GRUCell(latent_dim, latent_dim)

    def forward(
        self,
        state: Tensor,
        values: Tensor,
        event_time: Tensor,
        observed: Tensor,
        last_observation_time: Tensor,
        variable_embedding: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch_size, n_variables, latent_dim = state.shape
        time_by_variable = event_time[:, None].expand(-1, n_variables)
        elapsed = (time_by_variable - last_observation_time).clamp_min(0.0)
        encoded = self.encoder(values, elapsed, variable_embedding)

        observed_index = observed.nonzero(as_tuple=False)
        if observed_index.numel() == 0:
            return state, last_observation_time
        batch_index, variable_index = observed_index.unbind(dim=1)
        updated = self.cell(
            encoded[batch_index, variable_index],
            state[batch_index, variable_index],
        )
        flat_index = batch_index * n_variables + variable_index
        next_state = state.reshape(batch_size * n_variables, latent_dim).index_copy(
            0, flat_index, updated
        ).reshape_as(state)
        next_last_time = torch.where(
            observed,
            time_by_variable,
            last_observation_time,
        )
        return next_state, next_last_time
