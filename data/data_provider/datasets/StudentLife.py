# Code from: https://github.com/Ladbaby/PyOmniTS
import warnings

from data.dependencies.IMMTSNumeric import IMMTSNumericSpec, IMMTSNumericWindowDataset
from data.dependencies.tsdm.PyOmniTS.tsdmDataset import (
    collate_fn,
    collate_fn_patch,
    collate_fn_tpatch,
)
from utils.ExpConfigs import ExpConfigs

warnings.filterwarnings("ignore")


class Data(IMMTSNumericWindowDataset):
    """
    Numeric-only adapter for IMM-TSF StudentLife.

    - source layout: IMM-TSF/data/StudentLife/processed/<student>/time_series.csv
    - tasks: forecasting
    - time unit for seq_len/pred_len: day
    - number of variables: 9
    """

    def __init__(self, configs: ExpConfigs, flag: str = "train", **kwargs):
        super().__init__(
            configs=configs,
            flag=flag,
            spec=IMMTSNumericSpec(
                dataset_name_raw="StudentLife",
                time_unit="day",
            ),
        )
