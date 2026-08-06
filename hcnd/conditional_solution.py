"""Boundary-exact conditional neural solution, Eqs. (15)--(19)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ConditionalNeuralSolution(nn.Module):
    """Represent an interval trajectory without numerical ODE integration.

    The paper constrains the interval solution to equal the post-event state at
    the left boundary. The internal parameterization of ``N_theta`` is not
    prescribed, so this implementation combines each node state with a pooled
    representation of the complete boundary state and two time features.
    """

    def __init__(self, latent_dim: int, dropout: float, time_scale: float) -> None:
        super().__init__()
        if time_scale <= 0:
            raise ValueError("time_scale must be positive.")
        self.time_scale = float(time_scale)
        input_dim = 2 * latent_dim + 2
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self,
        boundary_state: Tensor,
        boundary_time: Tensor,
        query_time: Tensor,
    ) -> Tensor:
        """Evaluate ``H(t) = H_plus + (t - t_k) N_theta``.

        Args:
            boundary_state: Post-event state with shape ``[B, N, D]``.
            boundary_time: Left-boundary time with shape ``[B]`` or ``[B, 1]``.
            query_time: Evaluation times with shape ``[B, Q, 1]``.
        """

        if boundary_state.ndim != 3:
            raise ValueError("boundary_state must have shape [batch, variable, latent].")
        if query_time.ndim != 3 or query_time.shape[-1] != 1:
            raise ValueError("query_time must have shape [batch, query, 1].")
        if query_time.shape[0] != boundary_state.shape[0]:
            raise ValueError("boundary_state and query_time must share the batch size.")
        if boundary_time.ndim == 2:
            if boundary_time.shape != (boundary_state.shape[0], 1):
                raise ValueError("boundary_time must have shape [batch] or [batch, 1].")
            boundary_time = boundary_time[:, 0]
        if boundary_time.shape != (boundary_state.shape[0],):
            raise ValueError("boundary_time must have shape [batch] or [batch, 1].")

        batch_size, n_variables, _ = boundary_state.shape
        n_queries = query_time.shape[1]
        elapsed = query_time - boundary_time[:, None, None]

        state = boundary_state[:, None].expand(-1, n_queries, -1, -1)
        joint_state = boundary_state.mean(dim=1)[:, None, None].expand(
            -1, n_queries, n_variables, -1
        )
        time_features = torch.cat(
            (
                elapsed / self.time_scale,
                (boundary_time[:, None, None] / self.time_scale).expand(
                    batch_size, n_queries, 1
                ),
            ),
            dim=-1,
        )[:, :, None].expand(-1, -1, n_variables, -1)
        velocity = self.network(torch.cat((state, joint_state, time_features), dim=-1))
        return state + elapsed[:, :, None] * velocity
