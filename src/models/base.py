import abc
import logging
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Tuple, Type, Dict, Any

import torch
import torch.distributed as dist
import torch.nn as nn

import lightning.pytorch as pl
from omegaconf import OmegaConf

from src.callbacks.ma_update import MAWeightUpdate

log = logging.getLogger(__name__)


class NoOpCallback:
    def on_train_batch_end(*args, **kwargs):
        pass


class BaseModule(pl.LightningModule, metaclass=abc.ABCMeta):
    def __init__(
            self,
            audio_encoder: nn.Module,
            text_encoder: nn.Module,
            loss_fn: nn.Module,
            optimizer: Type[torch.optim.Optimizer],
            scheduler: Type[torch.optim.lr_scheduler.LRScheduler] | None = None,
            compile: bool | str = False,
            **kwargs
    ):
        super(BaseModule, self).__init__()
        self.audio_encoder = audio_encoder
        self.text_encoder = text_encoder
        self.loss_fn = loss_fn
        self.optimizer_cls = optimizer
        self.scheduler_cls = scheduler

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        config_path = Path(self.trainer.checkpoint_callback.dirpath) / "config.yaml"
        if config_path.exists():
            checkpoint["config"] = OmegaConf.to_container(
                OmegaConf.load(config_path),
                resolve=True,
            )
        else:
            log.warning(f"Could not find Hydra config to save in checkpoint: {config_path}")

    def on_fit_start(self) -> None:
        # retrieve tokenizer defined elsewhere
        tokenizer_source = getattr(getattr(self.text_encoder, "encoder", None), "tokenizer", None)
        if tokenizer_source is None:
            tokenizer_source = getattr(self.text_encoder, "tokenizer", None)
        if tokenizer_source is None:
            raise AttributeError(
                f"Could not find tokenizer on text encoder of type {self.text_encoder.__class__.__name__}"
            )

        if self.trainer.datamodule.tokenizer is None:
            self.trainer.datamodule.tokenizer = tokenizer_source
        elif self.trainer.datamodule.tokenizer.tokenizer is None:
            self.trainer.datamodule.tokenizer.tokenizer = tokenizer_source
            self.trainer.datamodule.tokenizer.update_options(self.trainer.datamodule.tokenizer.tokenizer_options)
        
    def _resolve_optimizer_cls(self) -> None:
        """Strip the custom `flash` sentinel from optimizer kwargs and swap in a flashoptim variant if requested."""
        if self.optimizer_cls.keywords.pop("flash", False):
            try:
                import flashoptim

                if "16" in self.trainer.precision:  # cast mixed precision models
                    dtype = torch.bfloat16 if self.trainer.precision.startswith("bf16") else torch.float16
                    for model in [self.audio_encoder, self.text_encoder, self.loss_fn]:
                        flashoptim.cast_model(model, dtype=dtype)

                self.optimizer_cls = partial(
                    getattr(flashoptim, "Flash" + self.optimizer_cls.func.__name__),
                    **self.optimizer_cls.keywords
                )
            except (ImportError, ModuleNotFoundError) as e:
                log.warning(f"Could not use `flashoptim`: {str(e)}")

        self._maybe_register_bnb_embedding_overrides()

    def _maybe_register_bnb_embedding_overrides(self) -> None:
        """Keep nn.Embedding optimizer state in fp32 when using a bitsandbytes optimizer.

        Why: 8-bit AdamW quantizes (m, v) blockwise. Embedding tables receive sparse,
        high-magnitude updates per row, and per-row variance is poorly captured by
        block-quantized state — leaving their state in fp32 is the bnb-recommended fix.
        Reference: bitsandbytes/optim/optimizer.py GlobalOptimManager docs.
        """
        target = getattr(self.optimizer_cls, "func", self.optimizer_cls)
        target_module = getattr(target, "__module__", "") or ""
        if not target_module.startswith("bitsandbytes"):
            return
        try:
            import bitsandbytes as bnb
        except (ImportError, ModuleNotFoundError) as e:
            log.warning(f"bitsandbytes optimizer requested but import failed: {e}")
            return
        manager = bnb.optim.GlobalOptimManager.get_instance()
        manager.initialize()
        n_overridden = 0
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                manager.register_module_override(module, "weight", {"optim_bits": 32})
                n_overridden += 1
        log.info(
            f"bnb optimizer detected ({target_module}); "
            f"registered fp32 optimizer-state override for {n_overridden} nn.Embedding module(s)."
        )

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        self._resolve_optimizer_cls()

        parameters = [p for p in dict.fromkeys(  # dedup: modules shared between the arms (e.g. a tied predictor)
            list(self.audio_encoder.parameters()) + list(self.text_encoder.parameters()) + list(self.loss_fn.parameters()))
            if p.requires_grad]
        optimizer = self.optimizer_cls(params=parameters)
        if self.scheduler_cls is not None:
            try:
                scheduler = self.scheduler_cls(optimizer=optimizer)
            except TypeError:
                scheduler = self.scheduler_cls(optimizer=optimizer, trainer=self.trainer)
            interval = getattr(scheduler, "interval", "step")
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": interval, "frequency": 1}}
        return {"optimizer": optimizer}

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.audio_encoder = torch.compile(self.audio_encoder)
            self.text_encoder = torch.compile(self.text_encoder)
    
    # def on_after_backward(self):
    #     if self.trainer.is_global_zero:
    #         self.report_unused_parameters()
    
    def report_unused_parameters(self):
        """
        Prints a report of all parameters that have no gradient.
        Useful for debugging DistributedDataParallel warnings.
        """
        unused = []

        for name, param in self.named_parameters():
            if param.requires_grad and param.grad is None:
                unused.append(name)

        if not unused:
            print("\n🎉 No unused parameters detected — all parameters received gradients.")
        else:
            print("\n⚠️ Unused parameters detected:")
            for name in unused:
                print(f"  - {name}")
            print("\n(This indicates these parameters did not participate in the forward pass.)")



class BaseEMAModule(BaseModule):
    def __init__(
            self,
            audio_encoder: nn.Module,
            text_encoder: nn.Module,
            loss_fn: nn.Module,
            optimizer: Type[torch.optim.Optimizer],
            scheduler: Type[torch.optim.lr_scheduler.LRScheduler] | None = None,
            ma_callback: MAWeightUpdate = MAWeightUpdate(),
            compile: bool | str = False,
            **kwargs
    ):
        super(BaseEMAModule, self).__init__(
            audio_encoder=audio_encoder,
            text_encoder=text_encoder,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            compile=compile,
            **kwargs
        )
        self.save_hyperparameters(ignore=["audio_encoder", "text_encoder", "loss_fn", "optimizer", "scheduler", "ma_callback"])

        self.audio_ema = deepcopy(self.audio_encoder)
        self.audio_ema.transform = nn.Identity()
        for param in self.audio_ema.parameters():
            param.requires_grad = False
        
        self.text_ema = deepcopy(self.text_encoder)
        self.text_ema.transform = nn.Identity()
        for param in self.text_ema.parameters():
            param.requires_grad = False
        
        self.ma_callback = ma_callback

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        log.debug(f"[Rank {rank}] BaseEMAModule.setup called - stage={stage} (world_size={world_size})")
        
        # we extract maximal prefix and suffix from csv paths to define dataset names
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - Accessing trainer.datamodule.val_datasets...")
        if not hasattr(self.trainer, 'datamodule'):
            log.debug(f"[Rank {rank}] BaseEMAModule.setup - ERROR: trainer has no datamodule attribute!")
            raise AttributeError("trainer has no datamodule attribute")
        
        # AudioFolderDataModule has no CSV val sets (evaluation by callbacks, FullPoolRetrieval): no dataset names
        val_datasets = getattr(self.trainer.datamodule, 'val_datasets', None) or []
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - val_datasets type: {type(val_datasets)}, "
                 f"length: {len(val_datasets) if val_datasets else 'None'}")
        
        if val_datasets is None or len(val_datasets) == 0:
            log.debug(f"[Rank {rank}] BaseEMAModule.setup - WARNING: val_datasets is None or empty!")
        
        csv_paths = [d.csv_path for d in val_datasets]
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - Extracted {len(csv_paths)} csv_paths: {csv_paths}")
        
        a = b = 0
        for a, chars in enumerate(zip(*csv_paths)):
            if not all(c == chars[0] for c in chars):
                break
        
        for b, chars in enumerate(zip(*[p[::-1] for p in csv_paths])):
            if not all(c == chars[0] for c in chars):
                break
        
        self.datasets = [p[a:-b] for p in csv_paths]
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - Extracted dataset names: {self.datasets}")
        print(val_datasets, csv_paths, self.datasets)
        
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - Updating checkpoint callbacks...")
        for callback in self.trainer.checkpoint_callbacks:
            if callback.monitor is not None:
                old_monitor = callback.monitor
                callback.monitor = callback.monitor.replace("#DATASET", self.datasets[0])
                log.debug(f"[Rank {rank}] BaseEMAModule.setup - Updated callback monitor: {old_monitor} -> {callback.monitor}")
        
        log.info(f"Evaluating on {self.datasets}.")
        log.debug(f"[Rank {rank}] BaseEMAModule.setup - Dataset names set: {self.datasets}")

        if self.hparams.compile and stage == "fit":
            mode = self.hparams.compile if isinstance(self.hparams.compile, str) else "default"
            log.debug(f"[Rank {rank}] BaseEMAModule.setup - Compiling models with mode={mode}...")
            self.audio_encoder = torch.compile(self.audio_encoder, mode=mode)
            self.text_encoder = torch.compile(self.text_encoder, mode=mode)

            self.audio_ema = torch.compile(self.audio_ema, mode=mode)
            self.text_ema = torch.compile(self.text_ema, mode=mode)
            log.debug(f"[Rank {rank}] BaseEMAModule.setup - Models compiled")
        
        log.debug(f"[Rank {rank}] BaseEMAModule.setup completed")
    
    def on_train_batch_end(self, outputs: torch.Tensor, batch: torch.Tensor, batch_idx: int) -> None:
        self.ma_callback.on_train_batch_end(self.trainer, self, outputs, batch, batch_idx)

    # # is it really necessary?
    # def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
    #     checkpoint["audio_ema"] = self.audio_ema.state_dict()
    #     checkpoint["text_ema"] = self.text_ema.state_dict()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if not self.hparams.compile and checkpoint["hyper_parameters"]["compile"]:
            checkpoint["state_dict"] = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
    #     self.audio_ema.load_state_dict(checkpoint["audio_ema"])
    #     self.text_ema.load_state_dict(checkpoint["text_ema"])


class BaseJEPAEMAModule(BaseEMAModule):
    """
    Base class for JEPA-style models with EMA updates for modules stored in ModuleDict.
    Only performs EMA updates on modules in the ModuleDict, not on audio_encoder/text_encoder
    (unless they are explicitly in the ModuleDict).
    """
    def __init__(
        self,
        modules: nn.ModuleDict,
        loss_fn: nn.Module,
        optimizer: Type[torch.optim.Optimizer],
        scheduler: Type[torch.optim.lr_scheduler.LRScheduler] | None = None,
        ma_callback: MAWeightUpdate = MAWeightUpdate(),
        compile: bool | str = False,
        **kwargs
    ):
        # Initialize with audio_encoder and text_encoder from kwargs if provided
        # Otherwise, they should be set manually after initialization
        audio_encoder = kwargs.pop("audio_encoder", None)
        text_encoder = kwargs.pop("text_encoder", None)
        
        # If audio/text encoders not provided, create dummy modules (will be set later)
        if audio_encoder is None:
            audio_encoder = nn.Identity()
        if text_encoder is None:
            text_encoder = nn.Identity()
        
        super().__init__(
            audio_encoder=audio_encoder,
            text_encoder=text_encoder,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            ma_callback=ma_callback,
            compile=compile,
            **kwargs
        )
        
        # Remove audio_ema and text_ema created by parent - we only want EMA for modules in ModuleDict
        if hasattr(self, 'audio_ema'):
            delattr(self, 'audio_ema')
        if hasattr(self, 'text_ema'):
            delattr(self, 'text_ema')
        
        # Store modules and create EMA versions (only for modules in ModuleDict)
        self.modules_ = modules
        self.modules_ema = nn.ModuleDict()
        for name, module in modules.items():
            ema_module = deepcopy(module)
            for param in ema_module.parameters():
                param.requires_grad = False
            self.modules_ema[name] = ema_module
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers including modules parameters."""
        self._resolve_optimizer_cls()
        # Get parameters from audio_encoder, text_encoder, modules, and loss_fn
        all_parameters = (
            list(self.audio_encoder.parameters()) +
            list(self.text_encoder.parameters()) +
            list(self.loss_fn.parameters())
        )
        for module in self.modules_.values():
            all_parameters.extend(list(module.parameters()))
        parameters = [p for p in dict.fromkeys(all_parameters) if p.requires_grad]  # dedup modules shared between arms
        
        optimizer = self.optimizer_cls(params=parameters)
        if self.scheduler_cls is not None:
            try:
                scheduler = self.scheduler_cls(optimizer=optimizer)
            except TypeError:
                scheduler = self.scheduler_cls(optimizer=optimizer, trainer=self.trainer)
            interval = getattr(scheduler, "interval", "step")
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": interval, "frequency": 1}}
        return {"optimizer": optimizer}
    
    def setup(self, stage: str) -> None:
        """Setup method that also handles modules compilation."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup called - stage={stage}")
        
        # Extract dataset names (same logic as BaseEMAModule.setup)
        if not hasattr(self.trainer, 'datamodule'):
            log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - ERROR: trainer has no datamodule attribute!")
            raise AttributeError("trainer has no datamodule attribute")
        
        if not hasattr(self.trainer.datamodule, 'val_datasets'):
            log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - ERROR: datamodule has no val_datasets attribute!")
            raise AttributeError("datamodule has no val_datasets attribute")
        
        val_datasets = self.trainer.datamodule.val_datasets
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - val_datasets type: {type(val_datasets)}, "
                 f"length: {len(val_datasets) if val_datasets else 'None'}")
        
        if val_datasets is None or len(val_datasets) == 0:
            log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - WARNING: val_datasets is None or empty!")
        
        csv_paths = [d.csv_path for d in val_datasets]
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Extracted {len(csv_paths)} csv_paths: {csv_paths}")
        
        for a, chars in enumerate(zip(*csv_paths)):
            if not all(c == chars[0] for c in chars):
                break
        
        for b, chars in enumerate(zip(*[p[::-1] for p in csv_paths])):
            if not all(c == chars[0] for c in chars):
                break
        
        self.datasets = [p[a:-b] for p in csv_paths]
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Extracted dataset names: {self.datasets}")
        
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Updating checkpoint callbacks...")
        for callback in self.trainer.checkpoint_callbacks:
            if callback.monitor is not None:
                old_monitor = callback.monitor
                callback.monitor = callback.monitor.replace("#DATASET", self.datasets[0])
                log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Updated callback monitor: {old_monitor} -> {callback.monitor}")
        
        log.info(f"Evaluating on {self.datasets}.")
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Dataset names set: {self.datasets}")
        
        # Call BaseModule.setup for audio/text encoder compilation (skip BaseEMAModule.setup to avoid audio/text EMA compilation)
        BaseModule.setup(self, stage)
        
        if self.hparams.compile and stage == "fit":
            mode = self.hparams.compile if isinstance(self.hparams.compile, str) else "default"
            log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Compiling modules with mode={mode}...")
            for name, module in self.modules_.items():
                self.modules_[name] = torch.compile(module, mode=mode)
            for name, module in self.modules_ema.items():
                self.modules_ema[name] = torch.compile(module, mode=mode)
            log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup - Modules compiled")
        
        log.debug(f"[Rank {rank}] BaseJEPAEMAModule.setup completed")
