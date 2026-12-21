from __future__ import annotations

from fnmatch import fnmatch
from typing import Any

from dora.hydra import HydraMain as DoraHydraMain
from dora.xp import XP
from omegaconf import DictConfig, ListConfig, OmegaConf


class ContentHashHydraMain(DoraHydraMain):
    """
    Dora Hydra wrapper that hashes the resolved config content rather than only
    the override delta.

    This makes in-place edits to config files produce new experiment
    signatures, while still respecting Dora's exclusion patterns.
    """

    _implicit_exclude = ("hash",)

    def get_xp(self, argv):
        argv = self._simplify_argv(argv)
        cfg = self._get_config(argv)
        content_delta = self._config_content_delta(cfg)
        return XP(dora=self.dora, cfg=cfg, argv=argv, delta=content_delta)

    @staticmethod
    def _simplify_argv(argv: list[str] | tuple[str, ...]) -> list[str]:
        simplified = []
        seen = set()
        for arg in list(argv)[::-1]:
            assert "=" in arg, f"Argument {arg} does not contain ="
            key, _ = arg.split("=", 1)
            key = key.strip()
            if key in seen:
                continue
            seen.add(key)
            simplified.append(arg)
        return simplified[::-1]

    def _is_excluded(self, path: str) -> bool:
        if path in self._implicit_exclude:
            return True
        return any(fnmatch(path, pattern) for pattern in self.dora.exclude)

    def _config_content_delta(self, cfg: DictConfig) -> list[tuple[str, Any]]:
        delta: list[tuple[str, Any]] = []
        self._collect_content(cfg, "", delta)
        return delta

    def _collect_content(self, node: Any, path: str, delta: list[tuple[str, Any]]) -> None:
        if path and self._is_excluded(path):
            return

        if isinstance(node, DictConfig):
            keys = sorted(node.keys())
            if not keys and path:
                delta.append((path, {}))
                return
            for key in keys:
                child_path = f"{path}.{key}" if path else str(key)
                self._collect_content(node[key], child_path, delta)
            return

        if isinstance(node, ListConfig):
            if len(node) == 0 and path:
                delta.append((path, []))
                return
            for idx, value in enumerate(node):
                child_path = f"{path}.{idx}" if path else str(idx)
                self._collect_content(value, child_path, delta)
            return

        if OmegaConf.is_config(node):
            resolved = OmegaConf.to_container(node, resolve=True)
        else:
            resolved = node
        if path:
            delta.append((path, resolved))


def hydra_main(config_name: str, config_path: str, **kwargs):
    def _decorator(main):
        return ContentHashHydraMain(
            main,
            config_name=config_name,
            config_path=config_path,
            **kwargs,
        )

    return _decorator
