"""IAM dataset + loader. Owner: Huzaifa (Module 1). Spec: SRS 6, 7.4, 7.5.

TODO (M1-T5): implement IAMWordDataset.
dataset[i] -> refs [10,1,32,128], target [1,32,128], ids [10], length,
mask [10], writer_idx, sample_ids. float32 in [-1,1], white = +1.
Augmentation: training only. Never augment val/test.
"""
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class IAMWordDataset:
    def __init__(self, manifest_path: str, split: str, cfg: dict,
                 train: bool = False, seed: int = 0):
        raise NotImplementedError("M1-T5")

    def __len__(self):
        raise NotImplementedError("M1-T5")

    def __getitem__(self, i):
        raise NotImplementedError("M1-T5")
