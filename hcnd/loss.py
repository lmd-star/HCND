"""Paper-aligned HCND objective, Eqs. (25)--(27)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class HCNDLoss(nn.Module):
    """Combine masked state reconstruction and dynamics consistency losses."""

    def forward(
        self,
        *,
        pred: Tensor,
        true: Tensor,
        mask: Tensor,
        interval_state_sse: Tensor,
        interval_state_count: Tensor,
        dynamics_loss: Tensor,
        dynamics_weight: Tensor | float,
        **_: Tensor,
    ) -> dict[str, Tensor]:
        if pred.shape != true.shape or pred.shape != mask.shape:
            raise ValueError("pred, true, and mask must have the same shape.")
        observed = mask.to(torch.bool)
        mask = observed.to(dtype=pred.dtype)
        forecast_error = torch.where(
            observed,
            pred - true,
            torch.zeros_like(pred),
        )
        forecast_sse = forecast_error.square().sum()
        forecast_count = mask.sum()
        total_state_count = forecast_count + interval_state_count
        state_loss = (forecast_sse + interval_state_sse) / total_state_count.clamp_min(1.0)
        weight = torch.as_tensor(
            dynamics_weight, dtype=pred.dtype, device=pred.device
        )
        total_loss = state_loss + weight * dynamics_loss
        return {
            "loss": total_loss,
            "state_loss": state_loss.detach(),
            "forecast_state_loss": (
                forecast_sse / forecast_count.clamp_min(1.0)
            ).detach(),
            "interval_state_loss": (
                interval_state_sse / interval_state_count.clamp_min(1.0)
            ).detach(),
            "dynamics_loss": dynamics_loss.detach(),
        }
