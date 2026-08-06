"""HCND model assembled from the paper-defined components."""

from __future__ import annotations

from torch import Tensor, nn

from hcnd.conditional_solution import ConditionalNeuralSolution
from hcnd.config import HCNDConfig
from hcnd.decoder import VariableSpecificDecoder
from hcnd.dynamics import NodeLocalDynamics
from hcnd.event_update import EventBoundaryUpdate
from hcnd.hypergraph import DomainHypergraph
from hcnd.objective import DynamicsResidual
from hcnd.rollout import rollout_hcnd


class HCND(nn.Module):
    """Hypergraph-Constrained Neural Dynamics for asynchronous forecasting."""

    def __init__(self, config: HCNDConfig, incidence: Tensor | None = None) -> None:
        super().__init__()
        self.config = config
        self.variable_embedding = nn.Embedding(
            config.n_variables, config.latent_dim
        )
        self.initial_state = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.Tanh(),
        )
        self.event_update = EventBoundaryUpdate(config.latent_dim)
        self.conditional_solution = ConditionalNeuralSolution(
            latent_dim=config.latent_dim,
            dropout=config.solution_dropout,
            time_scale=config.time_scale,
        )
        self.local_dynamics = NodeLocalDynamics(
            latent_dim=config.latent_dim,
            time_scale=config.time_scale,
        )
        self.decoder = VariableSpecificDecoder(
            n_variables=config.n_variables,
            latent_dim=config.latent_dim,
            dropout=config.decoder_dropout,
        )

        self.hypergraph: DomainHypergraph | None = None
        if config.use_hypergraph_coupling:
            if incidence is None:
                raise ValueError(
                    "incidence is required when hypergraph coupling is enabled."
                )
            if incidence.ndim != 2 or incidence.shape[0] != config.n_variables:
                raise ValueError(
                    "incidence must have shape [n_variables, n_hyperedges]."
                )
            self.hypergraph = DomainHypergraph(
                incidence=incidence,
                initial_strength=config.initial_coupling_strength,
            )
        elif incidence is not None:
            raise ValueError(
                "incidence was supplied while hypergraph coupling is disabled."
            )

        self.dynamics_residual = (
            DynamicsResidual(config.n_collocation_points)
            if config.use_dynamics_residual
            else None
        )

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor,
        x_mask: Tensor,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        stage: str = "train",
    ) -> dict[str, Tensor]:
        if y_mark is None:
            raise ValueError("HCND requires query timestamps in y_mark.")
        if stage not in {"train", "evaluate", "predict"}:
            raise ValueError("stage must be 'train', 'evaluate', or 'predict'.")
        if stage == "train" and (y is None or y_mask is None):
            raise ValueError("Training requires both y and y_mask.")

        output = rollout_hcnd(
            x=x,
            x_mark=x_mark,
            x_mask=x_mask,
            y=y,
            y_mark=y_mark,
            y_mask=y_mask,
            variable_embedding=self.variable_embedding.weight,
            initial_state_network=self.initial_state,
            event_update=self.event_update,
            solution=self.conditional_solution,
            decoder=self.decoder,
            local_dynamics=self.local_dynamics,
            hypergraph=self.hypergraph,
            residual_module=self.dynamics_residual,
            dynamics_weight=self.config.dynamics_weight,
            residual_chunk_size=self.config.residual_chunk_size,
            training_terms=(stage == "train"),
        )
        if stage == "train" and self.hypergraph is not None:
            output["hypergraph_strength"] = self.hypergraph.strength.detach()
            output["hypergraph_edge_weights"] = self.hypergraph.edge_weights.detach()
        return output
