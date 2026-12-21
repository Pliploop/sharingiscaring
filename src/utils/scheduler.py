import math
import warnings
from typing import List, Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lightning.pytorch import Trainer


class LinearWarmupCosineAnnealingLR(LRScheduler):
    """Sets the learning rate of each parameter group to follow a linear warmup schedule between warmup_start_lr and
    base_lr followed by a cosine annealing schedule between base_lr and eta_min.

    .. warning::
        It is recommended to call :func:`.step()` for :class:`LinearWarmupCosineAnnealingLR`
        after each iteration as calling it after each epoch will keep the starting lr at
        warmup_start_lr for the first epoch which is 0 in most cases.

    .. warning::
        passing epoch to :func:`.step()` is being deprecated and comes with an EPOCH_DEPRECATION_WARNING.
        It calls the :func:`_get_closed_form_lr()` method for this scheduler instead of
        :func:`get_lr()`. Though this does not change the behavior of the scheduler, when passing
        epoch param to :func:`.step()`, the user should call the :func:`.step()` function before calling
        train and validation methods.

    Example:
        >>> import torch.nn as nn
        >>> from torch.optim import Adam
        >>> #
        >>> layer = nn.Linear(10, 1)
        >>> optimizer = Adam(layer.parameters(), lr=0.02)
        >>> scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=10, max_epochs=40)
        >>> # the default case
        >>> for epoch in range(40):
        ...     # train(...)
        ...     # validate(...)
        ...     scheduler.step()
        >>> # passing epoch param case
        >>> for epoch in range(40):
        ...     scheduler.step(epoch)
        ...     # train(...)
        ...     # validate(...)

    """

    def __init__(
            self,
            optimizer: Optimizer,
            warmup_epochs: Optional[int] = None,
            warmup_steps: Optional[int] = None,
            max_steps: Optional[int] = None,
            trainer: Optional[Trainer] = None,
            warmup_start_lr: float = 0.0,
            eta_min: float = 0.0,
            last_epoch: int = -1,
    ) -> None:
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            warmup_epochs (int, optional): Number of epochs for linear warmup. Requires trainer.
                Use with trainer when training by epochs.
            warmup_steps (int, optional): Number of steps for linear warmup. Requires max_steps.
                Use when epochs are not specified (e.g. max_steps training).
            max_steps (int, optional): Total number of training steps. Use with warmup_steps.
            trainer (Trainer, optional): Lightning trainer. Required when using warmup_epochs.
            warmup_start_lr (float): Learning rate to start the linear warmup. Default: 0.
            eta_min (float): Minimum learning rate. Default: 0.
            last_epoch (int): The index of last epoch. Default: -1.

        Either (warmup_epochs, trainer) or (warmup_steps, max_steps) must be provided.
        """
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min

        super().__init__(optimizer, last_epoch)

        use_epochs = warmup_epochs is not None and trainer is not None
        use_steps = warmup_steps is not None and max_steps is not None
        if use_epochs and not use_steps:
            self._trainer = trainer
            self._warmup_epochs = warmup_epochs
            self._warmup_steps = None
            self._max_steps = None
        elif use_steps and not use_epochs:
            self._trainer = None
            self._warmup_epochs = None
            self._warmup_steps = warmup_steps
            self._max_steps = max_steps
        else:
            raise TypeError(
                "Provide either (warmup_epochs, trainer) or (warmup_steps, max_steps)."
            )

        self._batches_per_epoch = None
        self._max_epochs = None

    def get_lr(self) -> List[float]:
        """Compute learning rate using chainable form of the scheduler."""
        if self._step_count == 1:
            return [self.warmup_start_lr for _ in self.base_lrs]

        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler; please use `get_last_lr()`.",
                UserWarning,
            )

        return self._get_closed_form_lr()

    def _get_closed_form_lr(self) -> List[float]:
        """Called when epoch is passed as a param to the `step` function of the scheduler."""
        warmup_steps = self.warmup_epochs
        if self.last_epoch < warmup_steps:
            denom = max(1, warmup_steps - 1)
            return [
                self.warmup_start_lr
                + self.last_epoch * (base_lr - self.warmup_start_lr) / denom
                for base_lr in self.base_lrs
            ]

        warmup_steps = self.warmup_epochs
        decay_steps = self.max_epochs - warmup_steps
        return [
            self.eta_min
            + 0.5
            * (base_lr - self.eta_min)
            * (1 + math.cos(math.pi * (self.last_epoch - warmup_steps) / max(1, decay_steps)))
            for base_lr in self.base_lrs
        ]

    @property
    def batches_per_epoch(self) -> int:
        if self._trainer is None:
            raise RuntimeError("batches_per_epoch only available when using (warmup_epochs, trainer).")
        if self._batches_per_epoch is None:
            self._batches_per_epoch = len(self._trainer.train_dataloader) // self._trainer.true_accumulate_grad_batches + 1
            self._max_epochs = self._trainer.max_epochs
            self._trainer = None  # otherwise it messes up the checkpoints because Trainer is not picklable
        return self._batches_per_epoch

    def _get_warmup_steps(self) -> int:
        if self._warmup_steps is not None:
            return self._warmup_steps
        return self.batches_per_epoch * self._warmup_epochs

    def _get_max_steps(self) -> int:
        if self._max_steps is not None:
            return self._max_steps
        return self.batches_per_epoch * self._max_epochs

    @property
    def warmup_epochs(self) -> int:
        """Total number of warmup steps (used internally)."""
        return self._get_warmup_steps()

    @property
    def max_epochs(self) -> int:
        """Total number of training steps (used internally)."""
        return self._get_max_steps()

    @property
    def interval(self) -> str:
        """Lightning lr_scheduler interval. Always 'step' since both modes count steps internally."""
        return "step"
        return self.batches_per_epoch * self._warmup


class LinearWarmupStableLR(LRScheduler):
    """
    Linear warmup to base_lr, then keep LR constant.

    Recommended to call `.step()` after each iteration.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        trainer: Trainer,
        warmup_epochs: int,
        warmup_start_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            trainer (Trainer): Lightning trainer.
            warmup_epochs (int): Number of warmup epochs.
            warmup_start_lr (float): Starting LR for warmup.
            last_epoch (int): The index of last epoch. Default: -1.
        """

        self.warmup_start_lr = warmup_start_lr

        super().__init__(optimizer, last_epoch)

        self._trainer = trainer
        self._warmup = warmup_epochs

        self._batches_per_epoch = None
        self._max_epochs = None

    # --------------------------------------------------
    # Core LR logic
    # --------------------------------------------------

    def get_lr(self) -> List[float]:
        """Compute learning rate using chainable form."""

        if self._step_count == 1:
            return [self.warmup_start_lr for _ in self.base_lrs]

        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler; "
                "please use `get_last_lr()`.",
                UserWarning,
            )

        return self._get_closed_form_lr()

    def _get_closed_form_lr(self) -> List[float]:
        """Closed-form LR computation."""

        step = self.last_epoch

        # ------------------
        # Warmup phase
        # ------------------
        if step < self.warmup_epochs:
            return [
                self.warmup_start_lr
                + step * (base_lr - self.warmup_start_lr)
                / max(1, self.warmup_epochs - 1)
                for base_lr in self.base_lrs
            ]

        # ------------------
        # Stable phase
        # ------------------
        return list(self.base_lrs)

    # --------------------------------------------------
    # Trainer-dependent helpers
    # --------------------------------------------------

    @property
    def batches_per_epoch(self) -> int:
        if self._batches_per_epoch is None:
            self._batches_per_epoch = (
                len(self._trainer.train_dataloader)
                // self._trainer.true_accumulate_grad_batches
                + 1
            )
            self._max_epochs = self._trainer.max_epochs
            self._trainer = None  # avoid pickling issues
        return self._batches_per_epoch

    @property
    def warmup_epochs(self) -> int:
        return self.batches_per_epoch * self._warmup


class CosineDecay:
    def __new__(
        cls,
        optimizer,
        trainer,
        warmup_epochs: int = 0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ):
        return LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            trainer=trainer,
            warmup_epochs=trainer.current_epoch,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )
