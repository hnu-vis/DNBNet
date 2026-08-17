# Code adapted from KAFNet.
from types import SimpleNamespace

import torch
import torch.nn as nn
from einops import repeat
from torch import Tensor

from models.KAFNet_core import KAFNet as KAFNetCore
from utils.ExpConfigs import ExpConfigs
from utils.globals import logger


class Model(nn.Module):
    """
    PyOmniTS adapter for KAFNet.

    The original KAFNet code expects:
    - tp_pred: [B, pred_len]
    - X: [B, obs_len, n_vars]
    - tp_true: [B, obs_len]
    - mask: [B, obs_len, n_vars]

    PyOmniTS models receive a dictionary-style batch, so this wrapper keeps the
    original architecture untouched and only translates tensor shapes.
    """

    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.configs = configs
        self.pred_len = configs.pred_len_max_irr or configs.pred_len

        if configs.d_model % configs.n_heads != 0:
            raise ValueError(
                f"KAFNet requires --d_model divisible by --n_heads, got d_model={configs.d_model} "
                f"and n_heads={configs.n_heads}."
            )
        if configs.d_model % 2 != 0:
            raise ValueError(f"KAFNet requires an even --d_model because its frequency block forms complex pairs, got d_model={configs.d_model}.")
        if configs.kafnet_te_dim < 2:
            raise ValueError(f"KAFNet requires --kafnet_te_dim >= 2, got kafnet_te_dim={configs.kafnet_te_dim}.")

        args = SimpleNamespace(
            ndim=configs.enc_in,
            K=configs.kafnet_K,
            hid_dim=configs.d_model,
            te_dim=configs.kafnet_te_dim,
            preconvdim=configs.kafnet_preconvdim,
            time_kernel=configs.kafnet_time_kernel,
            use_density_projection=bool(getattr(configs, "kafnet_use_density_projection", 0)),
            density_kde_bandwidth_init=getattr(configs, "density_kde_bandwidth_init", 0.05),
            density_kde_min_bandwidth=getattr(configs, "density_kde_min_bandwidth", 1e-3),
            density_kde_density_floor=getattr(configs, "density_kde_density_floor", 1e-4),
            nhead=configs.n_heads,
            nlayer=configs.n_layers,
        )
        self.model = KAFNetCore(args)

    @staticmethod
    def _default_time(batch_size: int, length: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        return repeat(
            torch.arange(end=length, dtype=dtype, device=device) / max(length, 1),
            "L -> B L 1",
            B=batch_size,
        )

    @staticmethod
    def _first_time_channel(mark: Tensor) -> Tensor:
        if mark.dim() == 3:
            return mark[:, :, 0]
        if mark.dim() == 2:
            return mark
        raise ValueError(f"KAFNet expects time marks with shape [B, L] or [B, L, D], got {tuple(mark.shape)}.")

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor = None,
        x_mask: Tensor = None,
        y: Tensor = None,
        y_mark: Tensor = None,
        y_mask: Tensor = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        if self.configs.task_name not in ["short_term_forecast", "long_term_forecast", "imputation"]:
            raise NotImplementedError(
                f"KAFNet only supports forecasting/imputation-style tensor outputs, got task_name={self.configs.task_name}."
            )

        batch_size, _, enc_in = x.shape
        if x_mark is None:
            x_mark = self._default_time(batch_size, x.shape[1], x.dtype, x.device)
        if x_mask is None:
            x_mask = torch.ones_like(x, dtype=x.dtype, device=x.device)
        if y is None:
            if self.configs.task_name in ["short_term_forecast", "long_term_forecast"]:
                logger.warning("y is missing for KAFNet input. This is only reasonable when testing flops.")
            y = torch.ones((batch_size, self.pred_len, enc_in), dtype=x.dtype, device=x.device)
        if y_mark is None:
            y_mark = self._default_time(batch_size, y.shape[1], y.dtype, y.device)
        if y_mask is None:
            y_mask = torch.ones_like(y, dtype=y.dtype, device=y.device)

        pred = self.model(
            tp_pred=self._first_time_channel(y_mark),
            X=x,
            tp_true=self._first_time_channel(x_mark),
            mask=x_mask,
        )
        if pred.dim() == 4 and pred.shape[0] == 1:
            pred = pred.squeeze(0)
        if pred.dim() != 3:
            raise ValueError(f"KAFNet returned an unexpected prediction shape: {tuple(pred.shape)}.")

        f_dim = -1 if self.configs.features == "MS" else 0
        pred_len = y.shape[1]
        return {
            "pred": pred[:, -pred_len:, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:],
        }
