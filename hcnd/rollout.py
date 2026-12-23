"""Chronological HCND training and inference procedure, Algorithm 1."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from hcnd.conditional_solution import ConditionalNeuralSolution
from hcnd.decoder import VariableSpecificDecoder
from hcnd.dynamics import NodeLocalDynamics
from hcnd.event_update import EventBoundaryUpdate
from hcnd.hypergraph import DomainHypergraph
from hcnd.objective import DynamicsResidual
from hcnd.outputs import ResidualStatistics, RolloutResult


def rollout_hcnd(
    *,
    x: Tensor,
    x_mark: Tensor,
    x_mask: Tensor,
    y: Tensor | None,
    y_mark: Tensor,
    y_mask: Tensor | None,
    variable_embedding: Tensor,
    initial_state_network: nn.Module,
    event_update: EventBoundaryUpdate,
    solution: ConditionalNeuralSolution,
    decoder: VariableSpecificDecoder,
    local_dynamics: NodeLocalDynamics,
    hypergraph: DomainHypergraph | None,
    residual_module: DynamicsResidual | None,
    dynamics_weight: float,
    residual_chunk_size: int,
    training_terms: bool,
) -> dict[str, Tensor]:
    """Process observed events, constrain intervals, and forecast queries."""

    if x.ndim != 3 or x_mask.shape != x.shape:
        raise ValueError("x and x_mask must have shape [batch, event, variable].")
    if x_mark.ndim != 3 or x_mark.shape[:2] != x.shape[:2] or x_mark.shape[-1] != 1:
        raise ValueError("x_mark must have shape [batch, event, 1].")
    if y_mark.ndim != 3 or y_mark.shape[0] != x.shape[0] or y_mark.shape[-1] != 1:
        raise ValueError("y_mark must have shape [batch, query, 1].")
    batch_size, sequence_length, n_variables = x.shape
    if n_variables != variable_embedding.shape[0]:
        raise ValueError(
            f"Input has {n_variables} variables but the model has "
            f"{variable_embedding.shape[0]} variable embeddings."
        )
    expected_target_shape = (batch_size, y_mark.shape[1], n_variables)
    if y is not None and y.shape != expected_target_shape:
        raise ValueError("y must have shape [batch, query, variable].")
    if y_mask is not None and y_mask.shape != expected_target_shape:
        raise ValueError("y_mask must have shape [batch, query, variable].")

    event_times = x_mark[..., 0]
    observed_mask = x_mask.to(torch.bool)
    active_events = observed_mask.any(dim=-1)
    active_queries = (
        y_mask.to(torch.bool).any(dim=-1)
        if y_mask is not None
        else torch.ones(y_mark.shape[:2], dtype=torch.bool, device=y_mark.device)
    )
    if not bool(torch.isfinite(event_times[active_events]).all()):
        raise ValueError("Observed event timestamps must be finite.")
    if not bool(torch.isfinite(y_mark[..., 0][active_queries]).all()):
        raise ValueError("Evaluated query timestamps must be finite.")
    if not bool(torch.isfinite(x[observed_mask]).all()):
        raise ValueError("Observed input values must be finite.")
    if y is not None and y_mask is not None:
        if not bool(torch.isfinite(y[y_mask.to(torch.bool)]).all()):
            raise ValueError("Evaluated target values must be finite.")

    state = initial_state_network(variable_embedding)[None].expand(
        batch_size, -1, -1
    ).clone()
    previous_event_time = x.new_zeros(batch_size)
    last_observation_time = x.new_zeros(batch_size, n_variables)
    has_boundary = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

    interval_state_sse = x.new_zeros(())
    interval_state_count = x.new_zeros(())
    historical_interval_count = x.new_zeros(())
    historical_stats = ResidualStatistics.zeros(x)
    forecast_stats = ResidualStatistics.zeros(x)

    chunk_states: list[Tensor] = []
    chunk_starts: list[Tensor] = []
    chunk_ends: list[Tensor] = []
    chunk_validity: list[Tensor] = []

    def evaluate_residual_chunk() -> None:
        nonlocal historical_stats
        if not chunk_states or residual_module is None:
            return
        # Recompute the collocation graph during backward on long histories.
        chunk_stats = checkpoint(
            residual_module, use_reentrant=False,
            boundary_state=torch.stack(chunk_states, dim=1),
            start_time=torch.stack(chunk_starts, dim=1),
            end_time=torch.stack(chunk_ends, dim=1),
            valid_interval=torch.stack(chunk_validity, dim=1),
            variable_embedding=variable_embedding,
            solution=solution,
            local_dynamics=local_dynamics,
            hypergraph=hypergraph,
        )
        historical_stats = historical_stats + chunk_stats
        chunk_states.clear()
        chunk_starts.clear()
        chunk_ends.clear()
        chunk_validity.clear()

    use_checkpoint = training_terms and torch.is_grad_enabled()

    for event_index in range(sequence_length):
        observed = observed_mask[:, event_index]
        has_event = observed.any(dim=-1)
        if not bool(has_event.any()):
            continue
        current_time = event_times[:, event_index]
        invalid_order = (
            has_boundary & has_event & (current_time <= previous_event_time)
        )
        if bool(invalid_order.any()):
            raise ValueError(
                "Observed events must be strictly chronological; group values "
                "with the same timestamp into one event."
            )
        valid_interval = has_boundary & has_event

        if bool(valid_interval.any()):
            if training_terms and residual_module is not None:
                chunk_states.append(state)
                chunk_starts.append(previous_event_time)
                chunk_ends.append(current_time)
                chunk_validity.append(valid_interval)
                historical_interval_count = (
                    historical_interval_count + valid_interval.sum()
                )
                if len(chunk_states) >= residual_chunk_size:
                    evaluate_residual_chunk()

            selected = valid_interval.nonzero(as_tuple=False).squeeze(-1)
            selected_state = state.index_select(0, selected)
            selected_start = previous_event_time.index_select(0, selected)
            selected_end = current_time.index_select(0, selected)

            def evolve_interval(
                interval_state: Tensor,
                interval_start: Tensor,
                interval_end: Tensor,
            ) -> Tensor:
                return solution(
                    interval_state,
                    interval_start,
                    interval_end[:, None, None],
                )[:, 0]

            if use_checkpoint:
                evolved = checkpoint(
                    evolve_interval,
                    selected_state,
                    selected_start,
                    selected_end,
                    use_reentrant=False,
                )
            else:
                evolved = evolve_interval(selected_state, selected_start, selected_end)

            if training_terms:
                interval_target = x[:, event_index].index_select(0, selected)
                selected_observed = observed.index_select(0, selected)
                interval_mask = selected_observed.to(x.dtype)
                interval_prediction = decoder(evolved)
                interval_error = torch.where(
                    selected_observed,
                    interval_prediction - interval_target,
                    torch.zeros_like(interval_prediction),
                )
                interval_state_sse = interval_state_sse + (
                    interval_error.square()
                ).sum()
                interval_state_count = interval_state_count + interval_mask.sum()
            state = state.index_copy(0, selected, evolved)

        values = x[:, event_index]

        def measurement_step(
            current_state: Tensor,
            current_values: Tensor,
            current_event_time: Tensor,
            current_observed: Tensor,
            current_last_time: Tensor,
            embeddings: Tensor,
        ) -> tuple[Tensor, Tensor]:
            safe_values = torch.where(
                current_observed.to(torch.bool),
                current_values,
                torch.zeros_like(current_values),
            )
            return event_update(
                current_state,
                safe_values,
                current_event_time,
                current_observed.to(torch.bool),
                current_last_time,
                embeddings,
            )

        if use_checkpoint:
            state, last_observation_time = checkpoint(
                measurement_step,
                state,
                values,
                current_time,
                observed,
                last_observation_time,
                variable_embedding,
                use_reentrant=False,
            )
        else:
            state, last_observation_time = measurement_step(
                state,
                values,
                current_time,
                observed,
                last_observation_time,
                variable_embedding,
            )
        previous_event_time = torch.where(
            has_event, current_time, previous_event_time
        )
        has_boundary = has_boundary | has_event

    if not bool(has_boundary.all()):
        raise ValueError("Each sample must contain at least one observed event.")
    if training_terms and residual_module is not None:
        evaluate_residual_chunk()

    supplied_query_mask = (
        y_mask.to(torch.bool).any(dim=-1)
        if y_mask is not None
        else torch.ones(y_mark.shape[:2], dtype=torch.bool, device=y_mark.device)
    )
    invalid_query = supplied_query_mask & (
        y_mark[..., 0] <= previous_event_time[:, None]
    )
    if bool(invalid_query.any()):
        raise ValueError(
            "Every evaluated query time must be strictly later than the "
            "supplied observation history."
        )

    query_state = solution(state, previous_event_time, y_mark)
    prediction = decoder(query_state)
    if y is None:
        target = torch.zeros_like(prediction)
        target_mask = torch.zeros_like(prediction)
    else:
        target = y
        target_mask = torch.ones_like(prediction) if y_mask is None else y_mask
    if target.shape != prediction.shape or target_mask.shape != prediction.shape:
        raise ValueError("y and y_mask must match the HCND prediction shape.")

    if training_terms and residual_module is not None:
        n_queries = y_mark.shape[1]
        query_end = y_mark[..., 0]
        query_valid = target_mask.to(torch.bool).any(dim=-1)
        forecast_stats = residual_module(
            boundary_state=state[:, None].expand(-1, n_queries, -1, -1),
            start_time=previous_event_time[:, None].expand(-1, n_queries),
            end_time=query_end,
            valid_interval=query_valid,
            variable_embedding=variable_embedding,
            solution=solution,
            local_dynamics=local_dynamics,
            hypergraph=hypergraph,
        )

    result = RolloutResult(
        prediction=prediction,
        target=target,
        target_mask=target_mask,
        interval_state_sse=interval_state_sse,
        interval_state_count=interval_state_count,
        historical_dynamics=historical_stats,
        forecast_dynamics=forecast_stats,
        historical_interval_count=historical_interval_count,
    )
    return result.as_dict(
        dynamics_weight=(dynamics_weight if residual_module is not None else 0.0),
        include_training_terms=training_terms,
    )
