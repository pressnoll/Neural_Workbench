"""Single-batch checks on isolated PyTorch training objects."""

import math
import warnings
from collections import Counter

import torch
from torch import nn

from .runner.shapes import trace
from .schema import Check, LoaderError, Result

STAGES = ("Forward", "Loss", "Gradients", "Optimizer", "Step")


def record(result: Result, stage, status, message: str, path=None) -> None:
    result.checks.append(
        Check(stage=stage, status=status, message=message, module_path=path)
    )


def finish(result: Result) -> None:
    if result.error and not result.checks:
        record(
            result, "Forward", "error", result.error.message, result.error.module_path
        )
    for stage in STAGES:
        if not any(c.stage == stage for c in result.checks):
            record(result, stage, "skipped", "This stage did not run because an earlier check failed.")
    result.checks.sort(key=lambda c: STAGES.index(c.stage))
    failure = next((c for c in result.checks if c.status == "error"), None)
    if failure:
        result.status = "error"
        if not result.error:
            result.error = LoaderError(
                type=f"{failure.stage}Error",
                message=failure.message,
                module_path=failure.module_path,
            )


def optimizer_checks(result, params, optimizer):
    if optimizer is None:
        record(result, "Optimizer", "skipped", "No optimizer supplied.")
        return
    groups = optimizer.param_groups
    ids = Counter(id(p) for group in groups for p in group["params"])
    foreign = set(ids) - {id(p) for p in params.values()}
    if foreign:
        missing = any(p.requires_grad and not ids[id(p)] for p in params.values())
        record(
            result,
            "Optimizer",
            "error",
            f"{len(foreign)} parameter(s) belong outside this model. "
            + (
                "The optimizer tracks different tensors from the current model. This can happen when a layer is replaced after the optimizer was created."
                if missing else "These tensors are in the optimizer but are not registered on the current model."
            ),
        )
    for name, p in params.items():
        path = name.rpartition(".")[0]
        if p.requires_grad and not ids[id(p)]:
            record(
                result,
                "Optimizer",
                "error",
                f"{name} is trainable but absent from the optimizer. This optimizer cannot update it, even if backward computes a gradient.",
                path,
            )
        if ids[id(p)] > 1:
            record(
                result,
                "Optimizer",
                "error",
                f"{name} occurs more than once. One step can update the same parameter multiple times.",
                path,
            )
    for i, g in enumerate(groups):
        if "lr" in g:
            rate = float(g["lr"])
            if not math.isfinite(rate) or rate < 0:
                record(
                    result,
                    "Optimizer",
                    "error",
                    f"Group {i} has an invalid learning rate.",
                )
            elif rate == 0:
                record(
                    result,
                    "Optimizer",
                    "warning",
                    f"Group {i} has zero learning rate. This group has no learning-rate-driven update at its current rate.",
                )
    if not result.checks:
        record(
            result,
            "Optimizer",
            "pass",
            f"{len(groups)} group(s) cover the trainable parameters.",
        )


def check_batch(
    model, result: Result, args, named, targets, loss_fn, optimizer, dry_run, monitor=None
) -> None:
    params = dict(model.named_parameters())
    trainable = {n: p for n, p in params.items() if p.requires_grad}
    stage = "Optimizer"
    try:
        optimizer_checks(result, params, optimizer)
        if not dry_run:
            record(
                result,
                "Step",
                "skipped",
                "No trial update was requested.",
            )
        stage = "Forward"
        model.zero_grad(set_to_none=True)
        output: list = []
        trace(model, result, named, args=args, training_output=output)
        if result.error:
            record(
                result, stage, "error", result.error.message, result.error.module_path
            )
            return
        prediction = output.pop()
        if (
            isinstance(prediction, torch.Tensor)
            and not torch.isfinite(prediction).all()
        ):
            record(
                result,
                stage,
                "error",
                "Model output contains NaN or infinity. At least one prediction is not a finite number, so the loss was not evaluated.",
            )
            return
        record(result, stage, "pass", "Training forward completed on this batch.")
        stage = "Loss"
        if (
            isinstance(loss_fn, (nn.CrossEntropyLoss, nn.NLLLoss))
            and isinstance(prediction, torch.Tensor)
            and isinstance(targets, torch.Tensor)
            and prediction.ndim
            and not targets.is_floating_point()
            and not targets.is_complex()
        ):
            classes = prediction.shape[1 if prediction.ndim > 1 else 0]
            invalid = ((targets < 0) | (targets >= classes)) & (
                targets != loss_fn.ignore_index
            )
            if invalid.any():
                record(
                    result,
                    stage,
                    "error",
                    f"Class index {targets[invalid].flatten()[0].item()} is outside 0–{classes - 1}. The model produces {classes} class scores per example.",
                )
                return
        if (
            isinstance(loss_fn, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss))
            and isinstance(prediction, torch.Tensor)
            and isinstance(targets, torch.Tensor)
            and prediction.shape != targets.shape
        ):
            record(
                result,
                stage,
                "error",
                f"Output {list(prediction.shape)} and target {list(targets.shape)} differ. Broadcasting could compare each prediction with multiple targets instead of its paired target.",
            )
            return
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            loss = loss_fn(prediction, targets)
        for note in notes:
            record(result, stage, "warning", str(note.message))
        if (
            not isinstance(loss, torch.Tensor)
            or loss.ndim != 0
            or not loss.is_floating_point()
        ):
            record(
                result,
                stage,
                "error",
                f"This check needs a single floating-point loss for backward. The loss function returned {list(loss.shape) if isinstance(loss, torch.Tensor) else type(loss).__name__} ({getattr(loss, 'dtype', 'no tensor dtype')}).",
            )
            return
        if not torch.isfinite(loss):
            record(
                result,
                stage,
                "error",
                "Loss is NaN or infinite. The loss cannot measure a finite error for this batch, so backward was skipped.",
            )
            return
        if monitor is not None:
            monitor.batch.loss = float(loss.item())
        if not notes:
            record(result, stage, "pass", f"Finite scalar loss · {loss.item():.6g}")
        stage = "Gradients"
        if not trainable or not loss.requires_grad:
            record(
                result,
                stage,
                "error",
                "No trainable parameters."
                if not trainable
                else "The loss is detached and has no gradient history. Backward cannot trace it to the trainable weights.",
            )
            return
        loss.backward(inputs=tuple(trainable.values()))
        reached = 0
        for name, p in trainable.items():
            path = name.rpartition(".")[0]
            grad = p.grad
            if grad is None:
                record(
                    result,
                    stage,
                    "warning",
                    f"{name} received no gradient. The loss did not reach this parameter on this batch. This can happen when a branch is inactive.",
                    path,
                )
                continue
            reached += 1
            if grad.is_sparse:
                grad = grad.coalesce().values()
            if not torch.isfinite(grad).all():
                record(
                    result,
                    stage,
                    "error",
                    f"{name} has NaN or infinite gradients. The gradient has no finite update direction for at least one element.",
                    path,
                )
            elif not torch.count_nonzero(grad):
                record(
                    result,
                    stage,
                    "warning",
                    f"{name} has an all-zero gradient on this batch. Backward reached the parameter but the loss supplied no gradient signal for it.",
                    path,
                )
        if not reached:
            record(
                result,
                stage,
                "error",
                "The loss reaches no trainable model parameters.",
            )
        if not any(c.stage == stage for c in result.checks):
            record(
                result,
                stage,
                "pass",
                f"Finite nonzero gradients for {reached} parameter tensors.",
            )
        if not dry_run or any(c.status == "error" for c in result.checks):
            return
        stage = "Step"
        if monitor is not None:
            monitor.before_step(trainable)
        optimizer.step()
        if monitor is not None:
            monitor.after_step(trainable)
        for name, p in trainable.items():
            if not torch.isfinite(p).all():
                record(
                    result,
                    stage,
                    "error",
                    f"{name} became non-finite. The copied update produced NaN or infinity in the weights.",
                    name.rpartition(".")[0],
                )
        if not any(c.stage == stage for c in result.checks):
            record(
                result,
                stage,
                "pass",
                "One copied optimizer step completed with finite trainable weights.",
            )
    except Exception as exc:  # noqa: BLE001 - trusted user training code boundary
        record(result, stage, "error", f"{type(exc).__name__}: {exc}")
