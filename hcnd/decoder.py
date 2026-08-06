"""Variable-specific forecasting heads, Eq. (24)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class VariableSpecificDecoder(nn.Module):
    """Use a common topology with distinct parameters for every variable."""

    def __init__(self, n_variables: int, latent_dim: int, dropout: float) -> None:
        super().__init__()
        self.n_variables = int(n_variables)
        self.norm = nn.LayerNorm(latent_dim)
        self.hidden_weight = nn.Parameter(
            torch.empty(n_variables, latent_dim, latent_dim)
        )
        self.hidden_bias = nn.Parameter(torch.zeros(n_variables, latent_dim))
        self.output_weight = nn.Parameter(torch.empty(n_variables, latent_dim))
        self.output_bias = nn.Parameter(torch.zeros(n_variables))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.hidden_weight)
        nn.init.xavier_uniform_(self.output_weight)

    def forward(self, state: Tensor) -> Tensor:
        if state.ndim < 3 or state.shape[-2] != self.n_variables:
            raise ValueError(
                f"Expected {self.n_variables} variables in the penultimate dimension."
            )
        hidden = torch.einsum(
            "...nh,nhk->...nk", self.norm(state), self.hidden_weight
        ) + self.hidden_bias
        hidden = self.dropout(torch.nn.functional.silu(hidden))
        return torch.einsum(
            "...nh,nh->...n", hidden, self.output_weight
        ) + self.output_bias
