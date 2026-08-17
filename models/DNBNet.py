import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.globals import logger


class TimeEmbedding(nn.Module):
    def __init__(self, te_dim: int):
        super().__init__()
        self.te_dim = te_dim
        self.linear_scale = nn.Linear(1, 1)
        self.linear_periodic = nn.Linear(1, te_dim - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        out_scale = self.linear_scale(t)
        out_periodic = torch.sin(self.linear_periodic(t))
        return torch.cat([out_scale, out_periodic], dim=-1)


class IMTS_SubModel(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.var_n = configs.enc_in
        self.dropout_rate = configs.dropout
        self.d_model = configs.d_model
        self.num_basis = configs.dnbnet_num_basis
        self.te_dim = configs.dnbnet_te_dim
        self.use_mask_norm = bool(getattr(configs, "dnbnet_use_mask_norm", 1))
        self.eps = 1e-6
        self.avgpool_window_sizes = list(getattr(configs, "dnbnet_avgpool_window_sizes", []))
        self.avgpool_strides = list(getattr(configs, "dnbnet_avgpool_strides", []))
        if len(self.avgpool_window_sizes) != len(self.avgpool_strides):
            raise ValueError(
                "dnbnet_avgpool_window_sizes and dnbnet_avgpool_strides must have the same length, "
                f"got {len(self.avgpool_window_sizes)} and {len(self.avgpool_strides)}."
            )
        for window_size, stride in zip(self.avgpool_window_sizes, self.avgpool_strides):
            if window_size < 1 or stride < 1:
                raise ValueError(
                    f"Average-pooling window sizes and strides must be >= 1, got {window_size=} and {stride=}."
                )
        self.num_extra_scales = len(self.avgpool_window_sizes)
        self.num_scales = 1 + self.num_extra_scales

        # One learnable KDE bandwidth per scale and per variable: (S, N)
        self.kde_min_bandwidth = 1e-3
        self.kde_density_floor = 1e-4
        raw_init = math.log(math.expm1(0.05 - self.kde_min_bandwidth))
        self.kde_bandwidth_raw = nn.Parameter(torch.full((self.num_scales, self.var_n), raw_init))

        # Fixed learnable_mass_weighted fusion parameters: (1, S, K).
        self.mass_temperature = nn.Parameter(torch.ones(1, self.num_scales, self.num_basis))
        self.scale_basis_fusion_bias = nn.Parameter(torch.zeros(1, self.num_scales, self.num_basis))

        # Raw timestamps: (BN, L, 1) -> basis weights: (BN, L, K)
        self.basis_mlp = nn.Sequential(
            nn.Linear(1, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.num_basis),
        )


        # Basis coefficients: (BN, K) -> latent state: (BN, D)
        self.encoder_proj = nn.Linear(self.num_basis, self.d_model)
        self.encoder_ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        self.encoder_norm = nn.LayerNorm(self.d_model)

        # Learnable variable identity embedding: (1, N, D)
        self.variable_embedding = nn.Parameter(
            torch.randn(1, self.var_n, self.d_model) * 0.02
        )

        # Decoder input: [series_state, future_time_embedding]
        self.decoder = nn.Sequential(
            nn.Linear(self.d_model + self.te_dim, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.d_model * 2, 1),
        )

        # Per-variable fusion gate:
        # 1 -> decoder branch, 0 -> direct density-corrected basis branch.
        self.fusion_logit = nn.Parameter(torch.zeros(1, self.var_n, 1))
        self.te_embedding = TimeEmbedding(self.te_dim)


    def masked_normalize(self, x: torch.Tensor, mask: torch.Tensor):
        # x/mask: (BN, L, 1)
        count = mask.sum(dim=1, keepdim=True)
        has_obs = count > 0
        count_safe = count.clamp_min(1.0)

        mean = (x * mask).sum(dim=1, keepdim=True) / count_safe
        var = (((x - mean) * mask) ** 2).sum(dim=1, keepdim=True) / count_safe
        std = torch.sqrt(var + self.eps)

        mean = torch.where(has_obs, mean, torch.zeros_like(mean))
        std = torch.where(has_obs, std, torch.ones_like(std))
        x_norm = ((x - mean) / std) * mask
        return x_norm, mean, std


    def estimate_time_density(
        self,
        t_stacked: torch.Tensor,
        mask_stacked: torch.Tensor,
        var_index: torch.Tensor,
        scale_index: int,
    ) -> torch.Tensor:
        # t_stacked/mask_stacked: (BN, L, 1), var_index: (BN,)
        t = t_stacked.squeeze(-1)                              # (BN, L)
        observed = mask_stacked.squeeze(-1) > 0                 # (BN, L)
        count = observed.sum(dim=1, keepdim=True).clamp_min(1)  # (BN, 1)

        bandwidths = F.softplus(self.kde_bandwidth_raw) + self.kde_min_bandwidth  # (S, N)
        bandwidth = bandwidths[scale_index, var_index].to(
            device=t.device,
            dtype=t.dtype,
        ).view(-1, 1, 1)                                        # (BN, 1, 1)

        diff = t.unsqueeze(-1) - t.unsqueeze(-2)                # (BN, L, L)
        scaled_diff = diff / bandwidth
        kernel = torch.exp(-0.5 * scaled_diff.square()) * (1.0 / math.sqrt(2.0 * math.pi))
        pair_mask = observed.unsqueeze(1) & observed.unsqueeze(2)

        density = (kernel * pair_mask.to(kernel.dtype)).sum(dim=-1)
        density = density / (count.to(kernel.dtype) * bandwidth.squeeze(-1))
        density = density.clamp_min(self.kde_density_floor)
        return density.unsqueeze(-1)                            # (BN, L, 1)

    
    def generate_average_pool_series(
        self,
        x_feature: torch.Tensor,
        t_stacked: torch.Tensor,
        mask_stacked: torch.Tensor,
        window_size: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Sliding-window average pooling with explicit window size and stride.
        # Values and timestamps use mask-aware means; empty windows fall back to raw time means.
        L = x_feature.shape[1]
        if L <= window_size:
            padded_len = window_size
        else:
            n_windows = math.ceil((L - window_size) / stride) + 1
            padded_len = (n_windows - 1) * stride + window_size
        pad_len = padded_len - L
        valid = torch.ones_like(mask_stacked)

        def pool_sum(values: torch.Tensor) -> torch.Tensor:
            values = values.transpose(1, 2)                      # (BN, 1, L)
            if pad_len > 0:
                values = F.pad(values, (0, pad_len), value=0.0)
            pooled = F.avg_pool1d(
                values,
                kernel_size=window_size,
                stride=stride,
                ceil_mode=False,
                count_include_pad=True,
            )
            return (pooled * window_size).transpose(1, 2)        # (BN, L_s, 1)

        mask_count = pool_sum(mask_stacked)                      # (BN, L_s, 1)
        valid_count = pool_sum(valid).clamp_min(1.0)             # (BN, L_s, 1)

        x_s = pool_sum(x_feature * mask_stacked) / mask_count.clamp_min(1.0)
        observed_t_mean = pool_sum(t_stacked * mask_stacked) / mask_count.clamp_min(1.0)
        fallback_t_mean = pool_sum(t_stacked * valid) / valid_count
        t_s = torch.where(mask_count > 0, observed_t_mean, fallback_t_mean)
        mask_s = (mask_count > 0).to(mask_stacked.dtype)
        return x_s, t_s, mask_s


    def compute_basis_projection(
        self,
        x_feature_s: torch.Tensor,
        t_s: torch.Tensor,
        mask_s: torch.Tensor,
        var_index: torch.Tensor,
        scale_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x_feature_s/t_s/mask_s: (BN, L_s, 1)
        basis = F.softmax(self.basis_mlp(t_s), dim=-1)            # (BN, L_s, K)
        density = self.estimate_time_density(
            t_stacked=t_s,
            mask_stacked=mask_s,
            var_index=var_index,
            scale_index=scale_index,
        )                                                        # (BN, L_s, 1)
        importance_weight = mask_s / density                     # (BN, L_s, 1)
        basis_weight = basis * importance_weight                 # (BN, L_s, K)
        basis_mass = basis_weight.sum(dim=1)                     # (BN, K)

        coefficient = torch.bmm(
            x_feature_s.transpose(-1, -2), basis_weight
        ).squeeze(-2)                                            # (BN, K)
        coefficient = coefficient / basis_mass.clamp_min(self.eps)
        coefficient = torch.nan_to_num(coefficient, nan=0.0, posinf=0.0, neginf=0.0)
        return coefficient, basis_mass


    def forward(
        self,
        x: torch.Tensor,
        x_mark: torch.Tensor,
        x_mask: torch.Tensor,
        y_mark: torch.Tensor,
    ) -> torch.Tensor:
        B, L, N = x.shape

        # 1) Flatten each variable into an independent series: (B, L, N) -> (B*N, L, 1).
        hist_time = x_mark[:, :, [0]]
        hist_time_stacked = (
            hist_time.repeat(1, 1, N).permute(0, 2, 1).reshape(B * N, L, 1)
        )                                                       # (BN, L, 1)

        x_stacked = x.permute(0, 2, 1).reshape(B * N, L, 1)
        mask_stacked = x_mask.permute(0, 2, 1).reshape(B * N, L, 1)
        var_index = torch.arange(N, device=x.device).view(1, N).expand(B, N).reshape(B * N)

        # 2) Normalize observed history per flattened variable series.
        if self.use_mask_norm:
            x_feature, mean, std = self.masked_normalize(x_stacked, mask_stacked)
        else:
            x_feature = x_stacked * mask_stacked
            mean = torch.zeros_like(x_stacked[:, :1, :])
            std = torch.ones_like(x_stacked[:, :1, :])

        # 3) Project the original history and extra sliding average-pooled histories.
        coefficients = []
        basis_masses = []
        scale_specs: list[tuple[int | None, int | None]] = [(None, None)]
        scale_specs.extend(zip(self.avgpool_window_sizes, self.avgpool_strides))
        for scale_index, (window_size, stride) in enumerate(scale_specs):
            if scale_index == 0:
                x_feature_s, t_s, mask_s = x_feature, hist_time_stacked, mask_stacked
            else:
                x_feature_s, t_s, mask_s = self.generate_average_pool_series(
                    x_feature=x_feature,
                    t_stacked=hist_time_stacked,
                    mask_stacked=mask_stacked,
                    window_size=window_size,
                    stride=stride,
                )                                               # each: (BN, L_s, 1)
            coefficient_s, basis_mass_s = self.compute_basis_projection(
                x_feature_s=x_feature_s,
                t_s=t_s,
                mask_s=mask_s,
                var_index=var_index,
                scale_index=scale_index,
            )                                                   # each: (BN, K)
            coefficients.append(coefficient_s)
            basis_masses.append(basis_mass_s)

        coefficients_by_scale = torch.stack(coefficients, dim=1) # (BN, S, K)
        mass_by_scale = torch.stack(basis_masses, dim=1)         # (BN, S, K)

        # 4) Fuse scale-specific basis coefficients with learnable mass-aware weights.
        scale_scores = (
            self.mass_temperature * torch.log1p(mass_by_scale.clamp_min(0.0))
            + self.scale_basis_fusion_bias
        )                                                       # (BN, S, K)
        scale_weights = torch.softmax(scale_scores, dim=1)      # (BN, S, K)
        coefficient = (scale_weights * coefficients_by_scale).sum(dim=1)
        coefficient = torch.nan_to_num(coefficient, nan=0.0, posinf=0.0, neginf=0.0)

        # 5) Encode fused coefficients into latent variable states.
        series_hidden = self.encoder_proj(coefficient)          # (BN, D)
        series_state = self.encoder_norm(
            series_hidden + self.encoder_ffn(series_hidden)
        )                                                       # (BN, D)
        mean = mean.squeeze(1)
        std = std.squeeze(1)

        series_state = series_state.view(B, N, self.d_model)    # (B, N, D)
        series_state = series_state + self.variable_embedding[:, :N, :]
        coefficient = coefficient.view(B, N, self.num_basis)    # (B, N, K)
        mean = mean.view(B, N, 1)
        std = std.view(B, N, 1)

        # 6) Embed target timestamps for future decoding.
        future_time = y_mark[:, :, [0]]                         # (B, L_pred, 1)
        l_pred = future_time.shape[1]
        future_time_exp = future_time.view(B, 1, l_pred, 1).repeat(1, N, 1, 1)
        te_pred = self.te_embedding(future_time_exp)            # (B, N, L_pred, te_dim)

        # 7) Branch 1: decoder prediction from latent series state.
        series_state_exp = series_state.unsqueeze(-2).repeat(1, 1, l_pred, 1)
        decoder_input = torch.cat([series_state_exp, te_pred], dim=-1)
        decoder_outputs_raw = self.decoder(decoder_input).squeeze(-1)

        # 8) Branch 2: direct basis reconstruction at future timestamps.
        future_basis = F.softmax(
            self.basis_mlp(future_time_exp.reshape(B * N, l_pred, 1)),
            dim=-1,
        )                                                       # (BN, L_pred, K)
        basis_outputs_raw = torch.bmm(
            future_basis,
            coefficient.reshape(B * N, self.num_basis).unsqueeze(-1),
        ).squeeze(-1).view(B, N, l_pred)                        # (B, N, L_pred)

        # 9) Fuse the decoder and direct basis branches, then restore original value scale.
        fusion_gate = torch.sigmoid(self.fusion_logit[:, :N, :])
        outputs_raw = (
            fusion_gate * decoder_outputs_raw
            + (1 - fusion_gate) * basis_outputs_raw
        )                                                       # (B, N, L_pred)

        outputs = (outputs_raw * std + mean).permute(0, 2, 1)   # (B, L_pred, N)
        return outputs


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.model = IMTS_SubModel(configs)

    def forward(
        self,
        x: torch.Tensor,
        x_mark: torch.Tensor | None = None,
        x_mask: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
        y_mark: torch.Tensor | None = None,
        y_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        B, L, N = x.shape
        y_len = self.configs.pred_len if self.configs.pred_len != 0 else L

        # Fill missing optional inputs for flops tests or standalone calls.
        if x_mark is None:
            x_mark = torch.arange(L, dtype=x.dtype, device=x.device).view(1, L, 1).repeat(B, 1, 1)
            x_mark = x_mark / max(L, 1)

        if x_mask is None:
            x_mask = torch.ones_like(x, dtype=x.dtype, device=x.device)

        if y is None:
            logger.warning(
                "y is missing for the model input. This is only reasonable when testing flops."
            )
            y = torch.ones((B, y_len, N), dtype=x.dtype, device=x.device)

        if y_mark is None:
            y_mark = torch.arange(y.shape[1], dtype=y.dtype, device=y.device).view(1, y.shape[1], 1).repeat(B, 1, 1)
            y_mark = y_mark / max(y.shape[1], 1)

        if y_mask is None:
            y_mask = torch.ones_like(y, dtype=y.dtype, device=y.device)

        predictions = self.model(x, x_mark, x_mask, y_mark)

        # Match PyOmniTS' expected output dict and feature slicing convention.
        f_dim = -1 if self.configs.features == "MS" else 0
        return {
            "pred": predictions[:, :, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:],
        }
