import math
import warnings
from typing import List

from torch.optim.lr_scheduler import _LRScheduler


class LinearWarmupCosineAnnealingLR(_LRScheduler):

    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if max_epochs <= 0:
            raise ValueError("max_epochs must be positive")
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")
        if warmup_epochs > max_epochs:
            raise ValueError("warmup_epochs cannot exceed max_epochs")

        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            super().__init__(optimizer, last_epoch)

        self.base_lrs: List[float] = [group["lr"] for group in optimizer.param_groups]

        if self.warmup_epochs > 0:
            for param_group in optimizer.param_groups:
                param_group["lr"] = warmup_start_lr

    def step(self, epoch=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            super().step(epoch)

    def get_lr(self) -> List[float]:
        epoch = self.last_epoch + 1

        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            warmup_factor = epoch / self.warmup_epochs
            return [
                self.warmup_start_lr + warmup_factor * (base_lr - self.warmup_start_lr)
                for base_lr in self.base_lrs
            ]

        progress = (epoch - self.warmup_epochs) / max(1, self.max_epochs - self.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return [
            self.eta_min
            + 0.5 * (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]

    def _get_closed_form_lr(self) -> List[float]:
        return self.get_lr()
