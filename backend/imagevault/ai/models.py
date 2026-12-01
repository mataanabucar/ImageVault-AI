"""On-demand local model manager (lead-owned). R-P: one large GPU model at a time,
FP16 where validated, adaptive batch size with OOM recovery, automatic CPU fallback.
All weights are downloaded once into settings.models_dir; images never leave the machine.
"""
from __future__ import annotations

import gc
import os
import threading
from functools import wraps
from typing import Any, Callable

from ..config import get_settings

model_lock = threading.RLock()


def model_session(fn):
    @wraps(fn)
    def locked(*args, **kwargs):
        with model_lock:
            return fn(*args, **kwargs)
    return locked


class ModelManager:
    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._large: str | None = None
        self.device = "cpu"
        self.batch_size = get_settings().limits.ai_batch_size
        self.fp16 = False

    # ---- device ----
    def pick_device(self) -> str:
        lim = get_settings().limits
        try:
            import torch
            if lim.allow_gpu and torch.cuda.is_available():
                free, _total = torch.cuda.mem_get_info()
                if free / 2**30 >= 1.0:
                    frac = min(0.95, lim.gpu_memory_budget_gb * 2**30 / _total)
                    torch.cuda.set_per_process_memory_fraction(frac)
                    self.device = "cuda"
                    self.fp16 = lim.use_fp16
                    return self.device
        except Exception:
            pass
        self.device, self.fp16 = "cpu", False
        return self.device

    def loaded(self) -> list[str]:
        return list(self._models)

    def get(self, name: str, loader: Callable[[str, bool], Any], *, large: bool = False) -> Any:
        with model_lock:
            if name in self._models:
                return self._models[name]
            if large and self._large and self._large != name:
                self.unload(self._large)
            os.environ.setdefault("HF_HOME", str(get_settings().models_dir / "hf"))
            if self.device == "cpu" and get_settings().limits.allow_gpu:
                self.pick_device()
            try:
                m = loader(self.device, self.fp16)
            except RuntimeError as e:  # CUDA init/OOM => CPU fallback
                if "out of memory" not in str(e).lower() and "cuda" not in str(e).lower():
                    raise
                self.free_cuda()
                self.device, self.fp16 = "cpu", False
                m = loader("cpu", False)
            self._models[name] = m
            if large:
                self._large = name
            return m

    def unload(self, name: str) -> None:
        with model_lock:
            if self._models.pop(name, None) is None:
                return
            if self._large == name:
                self._large = None
            self.free_cuda()

    def unload_all(self) -> None:
        with model_lock:
            names = self.loaded()
            for n in names:
                self.unload(n)
            return names

    @staticmethod
    def free_cuda() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---- adaptive batching ----
    def run_batched(self, items: list, fn: Callable[[list], list]) -> list:
        """Apply fn over items in adaptive batches; halve on CUDA OOM, grow slowly on success."""
        lim = get_settings().limits
        out: list = []
        i = 0
        while i < len(items):
            bs = max(1, min(self.batch_size, lim.ai_max_batch_size))
            chunk = items[i:i + bs]
            try:
                out.extend(fn(chunk))
                i += len(chunk)
                if self.batch_size < lim.ai_max_batch_size and len(chunk) == bs:
                    self.batch_size = min(lim.ai_max_batch_size, self.batch_size + 4)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or bs == 1:
                    raise
                self.free_cuda()
                self.batch_size = max(1, bs // 2)
        return out


_manager: ModelManager | None = None


def manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager
