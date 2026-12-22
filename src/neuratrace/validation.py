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
            record(result, stage, "skipped", "Blocked by an earlier check.")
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
        record(
            result,
            "Optimizer",
            "error",
            f"{len(foreign)} parameter(s) belong outside this model. Check the optimizer binding.",
        )
    for name, p in params.items():
        path = name.rpartition(".")[0]
        if p.requires_grad and not ids[id(p)]:
            record(
                result,
                "Optimizer",
                "error",
                f"{name} is trainable but absent from the optimizer. Add it or freeze it.",
                path,
            )
        if ids[id(p)] > 1:
            record(
                result,
                "Optimizer",
                "error",
                f"{name} occurs more than once. Remove duplicate entries.",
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
                    f"Group {i} has zero learning rate. Check the schedule.",
                )
    if not result.checks:
        record(
            result,
            "Optimizer",
            "pass",
            f"{len(groups)} group(s) cover the trainable parameters.",
        )


def check_batch(
    model, result: Result, args, named, targets, loss_fn, optimizer, dry_run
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
                "Set dry_run=True with an optimizer to test an update.",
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
                "Model output contains NaN or infinity. Check input scaling and numerical operations.",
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
                    f"Class index outside 0–{classes - 1}. Check label encoding and the classifier width.",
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
                f"Output {list(prediction.shape)} and target {list(targets.shape)} differ. Match their shapes to avoid broadcasting.",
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
                "Return one real scalar loss. Reduce per-example losses before backward.",
            )
            return
        if not torch.isfinite(loss):
            record(
                result,
                stage,
                "error",
                "Loss is NaN or infinite. Check targets, scaling and the loss domain.",
            )
            return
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
                else "Loss is detached. Check detach(), no_grad() and tensor conversions.",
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
                    f"{name} received no gradient. Check unused branches and detached tensors.",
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
                    f"{name} has NaN or infinite gradients. Check unstable operations.",
                    path,
                )
            elif not torch.count_nonzero(grad):
                record(
                    result,
                    stage,
                    "warning",
                    f"{name} has an all-zero gradient on this batch. Try another batch.",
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
        optimizer.step()
        for name, p in trainable.items():
            if not torch.isfinite(p).all():
                record(
                    result,
                    stage,
                    "error",
                    f"{name} became non-finite. Check the learning rate and optimizer state.",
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
