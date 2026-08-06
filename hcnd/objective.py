"""Collocation-time state-equation residual, Eqs. (20)--(23)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.func import jvp

from hcnd.conditional_solution import ConditionalNeuralSolution
from hcnd.dynamics import NodeLocalDynamics
from hcnd.hypergraph import DomainHypergraph
from hcnd.outputs import ResidualStatistics


class DynamicsResidual(nn.Module):
    """Evaluate the HCND residual at inter-event collocation times."""

    def __init__(self, n_collocation_points: int) -> None:
        super().__init__()
        if n_collocation_points < 1:
            raise ValueError("n_collocation_points must be positive.")
        self.n_collocation_points = int(n_collocation_points)

    def forward(
        self,
        boundary_state: Tensor,
        start_time: Tensor,
        end_time: Tensor,
        valid_interval: Tensor,
        variable_embedding: Tensor,
        solution: ConditionalNeuralSolution,
        local_dynamics: NodeLocalDynamics,
        hypergraph: DomainHypergraph | None,
    ) -> ResidualStatistics:
        """Return additive residual statistics for interval chunks.

        The state has shape ``[B, K, N, D]`` and interval tensors have shape
        ``[B, K]``. Following Eq. (23), the denominator counts collocation
        points, while each numerator term is a Frobenius norm over ``N x D``.
        """

        if boundary_state.ndim != 4:
            raise ValueError("boundary_state must have shape [batch, interval, variable, latent].")
        batch_size, n_intervals, n_variables, latent_dim = boundary_state.shape
        expected_interval_shape = (batch_size, n_intervals)
        if (
            start_time.shape != expected_interval_shape
            or end_time.shape != expected_interval_shape
            or valid_interval.shape != expected_interval_shape
        ):
            raise ValueError("start_time, end_time, and valid_interval must have shape [batch, interval].")

        flat_state = boundary_state.reshape(
            batch_size * n_intervals, n_variables, latent_dim
        )
        flat_start = start_time.reshape(-1)
        flat_end = end_time.reshape(-1)
        flat_valid = valid_interval.reshape(-1).to(torch.bool)
        flat_valid = flat_valid & ((flat_end - flat_start) > 0)
        interval_length = (flat_end - flat_start).clamp_min(0.0)

        strata = torch.arange(
            self.n_collocation_points,
            dtype=flat_state.dtype,
            device=flat_state.device,
        )[None, :, None]
        if self.training:
            offset = torch.rand(
                flat_state.shape[0],
                self.n_collocation_points,
                1,
                dtype=flat_state.dtype,
                device=flat_state.device,
            )
        else:
            offset = flat_state.new_full(
                (flat_state.shape[0], self.n_collocation_points, 1), 0.5
            )
        alpha = (strata + offset) / self.n_collocation_points
        collocation_time = (
            flat_start[:, None, None] + interval_length[:, None, None] * alpha
        )

        def trajectory(time: Tensor) -> Tensor:
            return solution(flat_state, flat_start, time)

        state, time_derivative = jvp(
            trajectory,
            (collocation_time,),
            (torch.ones_like(collocation_time),),
        )
        local_rate = local_dynamics(state, collocation_time, variable_embedding)
        coupling_rate = (
            hypergraph(state) if hypergraph is not None else torch.zeros_like(local_rate)
        )
        residual = time_derivative - local_rate - coupling_rate
        valid = flat_valid[:, None, None, None].to(residual.dtype)

        collocation_count = (
            flat_valid.sum().to(residual.dtype) * self.n_collocation_points
        )
        return ResidualStatistics(
            residual_sum=(residual.square() * valid).sum(),
            collocation_count=collocation_count,
            state_element_count=collocation_count * n_variables * latent_dim,
            local_square_sum=(local_rate.square() * valid).sum(),
            coupling_square_sum=(coupling_rate.square() * valid).sum(),
            local_coupling_sum=(local_rate * coupling_rate * valid).sum(),
        )
