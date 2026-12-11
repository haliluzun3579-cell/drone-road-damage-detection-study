"""Early stopping hook for the local TI YOLOX-S-Lite training run."""

from __future__ import annotations

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class ValidationPatienceHook(Hook):
    """Stop after validation mAP50 stalls, while keeping the best checkpoint."""

    def __init__(
        self,
        metric: str = "coco/bbox_mAP_50",
        patience: int = 8,
        min_epochs: int = 15,
        min_delta: float = 0.0001,
    ) -> None:
        self.metric = metric
        self.patience = patience
        self.min_epochs = min_epochs
        self.min_delta = min_delta
        self.best = float("-inf")
        self.best_epoch = 0
        self.wait = 0
        self._missing_metric_reported = False

    def after_val_epoch(self, runner, metrics=None) -> None:
        if not metrics:
            return

        metric_name = self.metric
        value = metrics.get(metric_name)
        if value is None:
            # Some MMDetection versions omit the default "coco/" prefix.
            value = metrics.get("bbox_mAP_50")
            metric_name = "bbox_mAP_50"
        if value is None:
            if not self._missing_metric_reported:
                print(
                    f"[early-stop] metric not found; available: {list(metrics)}",
                    flush=True,
                )
                self._missing_metric_reported = True
            return

        value = float(value)
        # MMEngine increments runner.epoch before entering after_val_epoch.
        epoch = runner.epoch
        if value > self.best + self.min_delta:
            self.best = value
            self.best_epoch = epoch
            self.wait = 0
        else:
            self.wait += 1

        print(
            f"[early-stop] epoch {epoch}: {metric_name}={value:.4f}; "
            f"best={self.best:.4f} (epoch {self.best_epoch}); "
            f"no-improvement={self.wait}/{self.patience}",
            flush=True,
        )

        if epoch >= self.min_epochs and self.wait >= self.patience:
            print(
                f"[early-stop] stopping after epoch {epoch}; "
                f"best validation mAP50 was {self.best:.4f} at epoch {self.best_epoch}.",
                flush=True,
            )
            runner.train_loop.stop_training = True
