# Code adapted for PyOmniTS IMM-TSF numeric-only integration.
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from utils.ExpConfigs import ExpConfigs
from utils.globals import logger


TIME_UNIT_TO_SECONDS = {
    "minute": 60.0,
    "minutes": 60.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "day": 86400.0,
    "days": 86400.0,
    "week": 604800.0,
    "weeks": 604800.0,
}


@dataclass(frozen=True)
class IMMTSNumericSpec:
    dataset_name_raw: str
    time_unit: str
    stride: int | None = None


class IMMTSNumericWindowDataset(Dataset):
    """Generic numeric-only adapter for IMM-TSF processed datasets."""

    CACHE_VERSION = 1

    def __init__(
        self,
        configs: ExpConfigs,
        flag: str,
        spec: IMMTSNumericSpec,
    ):
        self.configs = configs
        assert flag in ["train", "val", "test", "test_all"]
        self.flag = flag
        self.spec = spec

        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.L_TOTAL = self.seq_len + self.pred_len
        self.stride = spec.stride or self.pred_len
        self.dataset_root_path = Path(configs.dataset_root_path)

        if spec.time_unit not in TIME_UNIT_TO_SECONDS:
            raise ValueError(f"Unsupported time unit: {spec.time_unit}")

        self._check_lengths()
        cache_bundle = self._load_or_build_cache()

        self.feature_names: list[str] = cache_bundle["feature_names"]
        self.entity_ids: list[str] = cache_bundle["entity_ids"]
        self.records: list[dict[str, Tensor | str]] = cache_bundle["records"]

        self.configs.enc_in = len(self.feature_names)
        self.configs.dec_in = len(self.feature_names)
        self.configs.c_out = len(self.feature_names)

        self._preprocess()
        self._get_sample_index()

    def __getitem__(self, index: int) -> dict[str, Tensor | int | ExpConfigs]:
        sample = dict(self.data[index])
        sample["_configs"] = self.configs
        sample["_L_TOTAL"] = self.L_TOTAL
        return sample

    def __len__(self) -> int:
        return len(self.data)

    def _check_lengths(self) -> None:
        if self.configs.task_name not in ["short_term_forecast", "long_term_forecast"]:
            raise NotImplementedError(
                f"{self.__class__.__name__} only supports forecasting tasks for now."
            )
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError(f"Expect positive seq_len/pred_len, got {self.seq_len=}, {self.pred_len=}")
        if self.stride <= 0:
            raise ValueError(f"Expect positive stride, got {self.stride=}")

    def _cache_file(self) -> Path:
        return self.dataset_root_path / ".pyomnits_numeric_cache.pt"

    def _load_or_build_cache(self) -> dict:
        cache_file = self._cache_file()
        if cache_file.exists():
            cache_bundle = torch.load(cache_file, map_location="cpu")
            if (
                cache_bundle.get("cache_version") == self.CACHE_VERSION
                and cache_bundle.get("time_unit") == self.spec.time_unit
                and cache_bundle.get("dataset_name_raw") == self.spec.dataset_name_raw
            ):
                return cache_bundle

        cache_bundle = self._build_cache()
        torch.save(cache_bundle, cache_file)
        return cache_bundle

    def _build_cache(self) -> dict:
        processed_root = self.dataset_root_path / "processed"
        if not processed_root.exists():
            raise FileNotFoundError(
                f"Processed directory not found: {processed_root}. "
                "Expected IMM-TSF style layout with processed/<entity>/time_series.csv."
            )

        entity_dirs = sorted(path for path in processed_root.iterdir() if path.is_dir())
        if not entity_dirs:
            raise RuntimeError(f"No entity folders found under {processed_root}")

        feature_names: list[str] | None = None
        records: list[dict[str, Tensor | str]] = []
        time_scale = TIME_UNIT_TO_SECONDS[self.spec.time_unit]

        for entity_dir in entity_dirs:
            csv_path = entity_dir / "time_series.csv"
            if not csv_path.exists():
                continue

            df = pd.read_csv(csv_path)
            if "date_time" not in df.columns:
                raise ValueError(f"Missing 'date_time' column in {csv_path}")

            current_feature_names = [
                column
                for column in df.columns
                if column not in {"date_time", "record_id"}
            ]
            if not current_feature_names:
                raise RuntimeError(f"No numeric feature columns found in {csv_path}")

            if feature_names is None:
                feature_names = current_feature_names
            elif current_feature_names != feature_names:
                raise ValueError(
                    f"Inconsistent feature columns in {csv_path}: "
                    f"expect {feature_names}, got {current_feature_names}"
                )

            df = df.sort_values("date_time").reset_index(drop=True)
            timestamps = pd.to_datetime(df["date_time"], errors="raise")
            rel_time = (
                (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy(dtype="float32")
                / time_scale
            )

            values_np = df[feature_names].astype("float32").to_numpy()
            values = torch.tensor(values_np, dtype=torch.float32)
            mask = torch.isfinite(values)
            valid_rows = mask.any(dim=1)

            if valid_rows.sum().item() < 2:
                logger.warning(
                    "Skipping entity '%s' because it has fewer than 2 observed rows after filtering.",
                    entity_dir.name,
                )
                continue

            records.append(
                {
                    "entity_id": entity_dir.name,
                    "times": torch.tensor(rel_time, dtype=torch.float32)[valid_rows],
                    "values": values[valid_rows],
                    "mask": mask[valid_rows],
                }
            )

        if feature_names is None or not records:
            raise RuntimeError(f"Failed to build numeric cache from {processed_root}")

        return {
            "cache_version": self.CACHE_VERSION,
            "dataset_name_raw": self.spec.dataset_name_raw,
            "time_unit": self.spec.time_unit,
            "feature_names": feature_names,
            "entity_ids": [record["entity_id"] for record in records],
            "records": records,
        }

    def _split_record_samples(self, samples: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
        n_total = len(samples)
        if n_total == 0:
            return [], [], []
        if n_total == 1:
            return samples, [], []
        if n_total == 2:
            return samples[:1], [], samples[1:]

        n_test = max(1, math.ceil(n_total * 0.1))
        n_seen = n_total - n_test
        n_val = max(1, math.ceil(n_seen * 0.1))
        n_train = max(1, n_seen - n_val)

        train_samples = samples[:n_train]
        val_samples = samples[n_train:n_train + n_val]
        test_samples = samples[n_train + n_val:]

        if not test_samples and val_samples:
            test_samples = val_samples[-1:]
            val_samples = val_samples[:-1]
        if not val_samples and len(train_samples) > 1:
            val_samples = train_samples[-1:]
            train_samples = train_samples[:-1]

        return train_samples, val_samples, test_samples

    def _compute_train_statistics(self, train_samples: list[dict]) -> tuple[Tensor, Tensor]:
        sums = torch.zeros(len(self.feature_names), dtype=torch.float64)
        sq_sums = torch.zeros(len(self.feature_names), dtype=torch.float64)
        counts = torch.zeros(len(self.feature_names), dtype=torch.float64)

        for sample in train_samples:
            for key in ["x", "y"]:
                values: Tensor = sample[key]
                mask: Tensor = sample[f"{key}_mask"].bool()
                values_filled = torch.where(mask, values, torch.zeros_like(values))
                sums += values_filled.sum(dim=0, dtype=torch.float64)
                sq_sums += (values_filled ** 2).sum(dim=0, dtype=torch.float64)
                counts += mask.sum(dim=0, dtype=torch.float64)

        counts = counts.clamp_min(1.0)
        mean = sums / counts
        variance = sq_sums / counts - mean.square()
        variance = variance.clamp_min(1e-6)
        std = torch.sqrt(variance)
        std = torch.where(std > 0, std, torch.ones_like(std))
        return mean.float(), std.float()

    def _normalize_sample(self, sample: dict, mean: Tensor, std: Tensor) -> dict:
        normalized_sample = dict(sample)
        for key in ["x", "y"]:
            values: Tensor = sample[key]
            mask: Tensor = sample[f"{key}_mask"].bool()
            normalized_sample[key] = torch.where(
                mask,
                (values - mean) / std,
                torch.full_like(values, float("nan")),
            ).float()
            normalized_sample[f"{key}_mask"] = sample[f"{key}_mask"].float()
        normalized_sample["x_mark"] = sample["x_mark"].float()
        normalized_sample["y_mark"] = sample["y_mark"].float()
        return normalized_sample

    def _window_record(self, record: dict[str, Tensor | str], sample_id_start: int) -> list[dict]:
        times: Tensor = record["times"]  # type: ignore[assignment]
        values: Tensor = record["values"]  # type: ignore[assignment]
        mask: Tensor = record["mask"]  # type: ignore[assignment]

        max_time = float(times.max().item())
        last_start = math.floor(max_time - self.L_TOTAL + 1)
        if last_start < 0:
            return []

        samples: list[dict] = []
        sample_id = sample_id_start

        for start in range(0, last_start + 1, self.stride):
            obs_end = start + self.seq_len
            pred_end = start + self.L_TOTAL

            x_idx = (times >= start) & (times < obs_end)
            y_idx = (times >= obs_end) & (times < pred_end)
            if not x_idx.any() or not y_idx.any():
                continue

            x_mask = mask[x_idx]
            y_mask = mask[y_idx]
            if not x_mask.any() or not y_mask.any():
                continue

            samples.append(
                {
                    "sample_ID": sample_id,
                    "x_mark": ((times[x_idx] - start) / self.L_TOTAL).float(),
                    "y_mark": ((times[y_idx] - start) / self.L_TOTAL).float(),
                    "x": values[x_idx].float(),
                    "y": values[y_idx].float(),
                    "x_mask": x_mask.float(),
                    "y_mask": y_mask.float(),
                }
            )
            sample_id += 1

        return samples

    def _compute_irregular_length_metadata(self, samples_all: list[dict]) -> None:
        self.seq_len_max_irr = 0
        self.pred_len_max_irr = 0
        self.patch_len_max_irr = 0

        for sample in samples_all:
            self.seq_len_max_irr = max(self.seq_len_max_irr, sample["x"].shape[0])
            self.pred_len_max_irr = max(self.pred_len_max_irr, sample["y"].shape[0])

            if self.configs.collate_fn in ["collate_fn_patch", "collate_fn_tpatch"]:
                n_patch = math.ceil(self.seq_len / self.configs.patch_len)
                n_patch_y = math.ceil(self.pred_len / self.configs.patch_len)

                patch_end_prev = 0
                for patch_idx in range(n_patch):
                    boundary = (patch_idx + 1) * self.configs.patch_len / self.L_TOTAL
                    patch_end = int((sample["x_mark"] < boundary).sum().item())
                    self.patch_len_max_irr = max(
                        self.patch_len_max_irr,
                        len(sample["x"][slice(patch_end_prev, patch_end)]),
                    )
                    patch_end_prev = patch_end

                patch_end_prev = 0
                for patch_idx in range(n_patch_y):
                    boundary = (self.seq_len + (patch_idx + 1) * self.configs.patch_len) / self.L_TOTAL
                    patch_end = int((sample["y_mark"] < boundary).sum().item())
                    self.patch_len_max_irr = max(
                        self.patch_len_max_irr,
                        len(sample["y"][slice(patch_end_prev, patch_end)]),
                    )
                    patch_end_prev = patch_end

                self.seq_len_max_irr = max(self.seq_len_max_irr, self.patch_len_max_irr * n_patch)
                self.pred_len_max_irr = max(self.pred_len_max_irr, self.patch_len_max_irr * n_patch_y)

        self.configs.seq_len_max_irr = self.seq_len_max_irr
        self.configs.pred_len_max_irr = self.pred_len_max_irr
        if self.configs.collate_fn in ["collate_fn_patch", "collate_fn_tpatch"]:
            self.configs.patch_len_max_irr = self.patch_len_max_irr

    def _preprocess(self) -> None:
        raw_split_samples: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
        global_sample_id = 0
        for record in self.records:
            samples = self._window_record(record, sample_id_start=global_sample_id)
            global_sample_id += len(samples)
            train_samples, val_samples, test_samples = self._split_record_samples(samples)
            raw_split_samples["train"].extend(train_samples)
            raw_split_samples["val"].extend(val_samples)
            raw_split_samples["test"].extend(test_samples)

        if not raw_split_samples["train"]:
            raise RuntimeError(
                f"{self.spec.dataset_name_raw} has no training windows under seq_len={self.seq_len}, pred_len={self.pred_len}, stride={self.stride}."
            )

        mean, std = self._compute_train_statistics(raw_split_samples["train"])
        split_samples = {
            split_name: [self._normalize_sample(sample, mean, std) for sample in split_samples_raw]
            for split_name, split_samples_raw in raw_split_samples.items()
        }

        self.N_SAMPLES_TRAIN = len(split_samples["train"])
        self.N_SAMPLES_VAL = len(split_samples["val"])
        self.N_SAMPLES_TEST = len(split_samples["test"])
        self.N_SAMPLES = self.N_SAMPLES_TRAIN + self.N_SAMPLES_VAL + self.N_SAMPLES_TEST

        if self.flag != "val":
            self._compute_irregular_length_metadata(
                split_samples["train"] + split_samples["val"] + split_samples["test"]
            )

        if self.flag == "test_all":
            self.data = split_samples["train"] + split_samples["val"] + split_samples["test"]
        else:
            self.data = split_samples[self.flag]

        logger.debug(
            "%s prepared %d/%d/%d train/val/test samples from %d entities.",
            self.spec.dataset_name_raw,
            self.N_SAMPLES_TRAIN,
            self.N_SAMPLES_VAL,
            self.N_SAMPLES_TEST,
            len(self.entity_ids),
        )

    def _get_sample_index(self) -> None:
        self.sample_index = torch.tensor([sample["sample_ID"] for sample in self.data], dtype=torch.long)
