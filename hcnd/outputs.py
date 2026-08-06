"""Structured results for HCND rollout and residual evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class ResidualStatistics:
    """Sufficient statistics for Eq. (23) and diagnostic logging."""

    residual_sum: Tensor
    collocation_count: Tensor
    state_element_count: Tensor
    local_square_sum: Tensor
    coupling_square_sum: Tensor
    local_coupling_sum: Tensor

    @classmethod
    def zeros(cls, reference: Tensor) -> "ResidualStatistics":
        zero = reference.new_zeros(())
        return cls(zero, zero, zero, zero, zero, zero)

    def __add__(self, other: "ResidualStatistics") -> "ResidualStatistics":
        return ResidualStatistics(
            self.residual_sum + other.residual_sum,
            self.collocation_count + other.collocation_count,
            self.state_element_count + other.state_element_count,
            self.local_square_sum + other.local_square_sum,
            self.coupling_square_sum + other.coupling_square_sum,
            self.local_coupling_sum + other.local_coupling_sum,
        )

    @property
    def loss(self) -> Tensor:
        return self.residual_sum / self.collocation_count.clamp_min(1.0)

    @property
    def local_rms(self) -> Tensor:
        return (self.local_square_sum / self.state_element_count.clamp_min(1.0)).sqrt()

    @property
    def coupling_rms(self) -> Tensor:
        return (
            self.coupling_square_sum / self.state_element_count.clamp_min(1.0)
        ).sqrt()

    @property
    def cosine(self) -> Tensor:
        mean_dot = self.local_coupling_sum / self.state_element_count.clamp_min(1.0)
        return mean_dot / (self.local_rms * self.coupling_rms).clamp_min(1e-12)


@dataclass
class RolloutResult:
    """Outputs produced by the chronological event rollout."""

    prediction: Tensor
    target: Tensor
    target_mask: Tensor
    interval_state_sse: Tensor
    interval_state_count: Tensor
    historical_dynamics: ResidualStatistics
    forecast_dynamics: ResidualStatistics
    historical_interval_count: Tensor

    def as_dict(
        self,
        dynamics_weight: float,
        include_training_terms: bool,
    ) -> dict[str, Tensor]:
        output = {
            "pred": self.prediction,
            "true": self.target,
            "mask": self.target_mask,
        }
        if not include_training_terms:
            return output

        dynamics = self.historical_dynamics + self.forecast_dynamics
        output.update(
            {
                "interval_state_sse": self.interval_state_sse,
                "interval_state_count": self.interval_state_count,
                "dynamics_loss": dynamics.loss,
                "dynamics_weight": self.prediction.new_tensor(dynamics_weight),
                "historical_dynamics_loss": self.historical_dynamics.loss.detach(),
                "forecast_dynamics_loss": self.forecast_dynamics.loss.detach(),
                "local_rate_rms": dynamics.local_rms.detach(),
                "coupling_rate_rms": dynamics.coupling_rms.detach(),
                "local_coupling_cosine": dynamics.cosine.detach(),
                "historical_interval_count": self.historical_interval_count.detach(),
                "historical_state_element_count": (
                    self.historical_dynamics.state_element_count.detach()
                ),
            }
        )
        return output
