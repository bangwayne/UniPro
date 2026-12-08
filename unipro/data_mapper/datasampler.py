from torch.utils.data import Sampler
import numpy as np
import torch
import math


class WeightedDistributedSampler(Sampler):

    def __init__(self, dataset, weights, num_samples=None, replacement=True,
                 shuffle=True, num_replicas=None, rank=None, seed=42):
        if not torch.distributed.is_available():
            raise RuntimeError("Requires distributed package to be available.")
        if not torch.distributed.is_initialized():
            raise RuntimeError("Distributed process group is not initialized.")

        self.dataset = dataset
        self.weights = weights.float()
        self.replacement = replacement
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.num_replicas = num_replicas if num_replicas is not None else torch.distributed.get_world_size()
        self.rank = rank if rank is not None else torch.distributed.get_rank()

        self.num_samples = num_samples or len(dataset)
        self.num_samples_per_replica = math.ceil(self.num_samples / self.num_replicas)

        self.total_size = self.num_samples_per_replica * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=self.replacement,
            generator=g
        ).tolist()

        if self.shuffle:
            rng = np.random.RandomState(self.seed + self.epoch)
            rng.shuffle(indices)

        indices = indices[self.rank::self.num_replicas]

        return iter(indices)

    def __len__(self):
        return self.num_samples_per_replica


def batch_collate_fn(batch):
    return batch
