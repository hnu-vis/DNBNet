import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableTimeKDE(nn.Module):
    """Learnable KDE estimator for observation-time density p(t)."""

    def __init__(
        self,
        n_vars: int,
        bandwidth_init: float = 0.05,
        min_bandwidth: float = 1e-3,
        density_floor: float = 1e-4,
    ):
        super().__init__()
        if n_vars < 1:
            raise ValueError(f"n_vars must be >= 1, got {n_vars}.")
        if bandwidth_init <= min_bandwidth:
            raise ValueError(
                "bandwidth_init must be larger than min_bandwidth, "
                f"got bandwidth_init={bandwidth_init}, min_bandwidth={min_bandwidth}."
            )
        self.n_vars = n_vars
        self.min_bandwidth = float(min_bandwidth)
        self.density_floor = float(density_floor)

        raw_init = math.log(math.expm1(float(bandwidth_init) - self.min_bandwidth))
        self.bandwidth_raw = nn.Parameter(torch.full((n_vars,), raw_init))

    def _default_var_index(self, batch_series: int, device: torch.device) -> torch.Tensor:
        if batch_series % self.n_vars != 0:
            raise ValueError(
                f"Cannot infer variable indices for {batch_series} flattened series "
                f"with n_vars={self.n_vars}."
            )
        batch_size = batch_series // self.n_vars
        return (
            torch.arange(self.n_vars, device=device)
            .view(1, self.n_vars)
            .expand(batch_size, self.n_vars)
            .reshape(batch_series)
        )

    def forward(
        self,
        t_stacked: torch.Tensor,
        mask_stacked: torch.Tensor,
        var_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if t_stacked.dim() != 3 or t_stacked.shape[-1] != 1:
            raise ValueError(f"t_stacked must have shape [B*, L, 1], got {tuple(t_stacked.shape)}.")
        if mask_stacked.shape != t_stacked.shape:
            raise ValueError(
                f"mask_stacked must have the same shape as t_stacked, got "
                f"{tuple(mask_stacked.shape)} and {tuple(t_stacked.shape)}."
            )

        batch_series = t_stacked.shape[0]
        if var_index is None:
            var_index = self._default_var_index(batch_series, t_stacked.device)
        else:
            var_index = var_index.to(device=t_stacked.device, dtype=torch.long)
            if var_index.numel() != batch_series:
                raise ValueError(
                    f"var_index must contain {batch_series} entries, got {var_index.numel()}."
                )

        t = t_stacked.squeeze(-1)
        observed = mask_stacked.squeeze(-1) > 0
        count = observed.sum(dim=1, keepdim=True).clamp_min(1)

        bandwidths = F.softplus(self.bandwidth_raw) + self.min_bandwidth
        bandwidth = bandwidths[var_index].to(device=t.device, dtype=t.dtype).view(-1, 1, 1)

        diff = t.unsqueeze(-1) - t.unsqueeze(-2)
        scaled_diff = diff / bandwidth
        kernel = torch.exp(-0.5 * scaled_diff.square()) * (1.0 / math.sqrt(2.0 * math.pi))
        pair_mask = observed.unsqueeze(1) & observed.unsqueeze(2)

        density = (kernel * pair_mask.to(kernel.dtype)).sum(dim=-1)
        density = density / (count.to(kernel.dtype) * bandwidth.squeeze(-1))
        density = density.clamp_min(self.density_floor)
        return density.unsqueeze(-1)
