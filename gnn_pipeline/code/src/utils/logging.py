"""
Lightweight logging helpers. Wraps W&B if available, else falls back to printing.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict


class Logger:
    def __init__(self, use_wandb: bool, project: str, name: str, output_dir: str):
        self.use_wandb = use_wandb
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._wandb = None
        if use_wandb:
            try:
                import wandb  # type: ignore
                self._wandb = wandb.init(project=project, name=name, config={})
            except Exception as e:
                print(f"[Logger] W&B init failed ({e}); falling back to local logging.")
                self.use_wandb = False

    def log(self, payload: Dict[str, Any], step: int = None):
        if self.use_wandb and self._wandb is not None:
            self._wandb.log(payload, step=step)
        else:
            tag = f"step={step}" if step is not None else ""
            print(f"[log {tag}] {payload}")

    def save_results(self, results: Dict[str, Any], filename: str = "results.json"):
        path = os.path.join(self.output_dir, filename)

        def _safe(o):
            if isinstance(o, dict):
                return {str(k): _safe(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_safe(x) for x in o]
            try:
                json.dumps(o)
                return o
            except TypeError:
                return str(o)

        with open(path, "w") as f:
            json.dump(_safe(results), f, indent=2, default=str)
        print(f"[Logger] saved results to {path}")

    def finish(self):
        if self.use_wandb and self._wandb is not None:
            self._wandb.finish()
