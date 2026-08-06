"""Configuration for the HCND model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HCNDConfig:
    """Model parameters reported by the paper and explicit implementation choices."""

    n_variables: int
    latent_dim: int = 128
    n_collocation_points: int = 4
    dynamics_weight: float = 1.0
    initial_coupling_strength: float = 0.1
    time_scale: float = 1.0
    decoder_dropout: float = 0.05
    solution_dropout: float = 0.0
    residual_chunk_size: int = 8
    use_dynamics_residual: bool = True
    use_hypergraph_coupling: bool = True

    def __post_init__(self) -> None:
        if self.n_variables < 1:
            raise ValueError("n_variables must be positive.")
        if self.latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        if self.n_collocation_points < 1:
            raise ValueError("n_collocation_points must be positive.")
        if self.dynamics_weight < 0:
            raise ValueError("dynamics_weight must be nonnegative.")
        if self.initial_coupling_strength <= 0:
            raise ValueError("initial_coupling_strength must be positive.")
        if self.time_scale <= 0:
            raise ValueError("time_scale must be positive.")
        if not 0 <= self.decoder_dropout < 1:
            raise ValueError("decoder_dropout must be in [0, 1).")
        if not 0 <= self.solution_dropout < 1:
            raise ValueError("solution_dropout must be in [0, 1).")
        if self.residual_chunk_size < 1:
            raise ValueError("residual_chunk_size must be positive.")
