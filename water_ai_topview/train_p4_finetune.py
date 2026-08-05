from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import train_distill_v3_w05_relu6 as base


ROOT = Path(__file__).resolve().parent


def load_student_checkpoint(model: torch.nn.Module, path: Path) -> None:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unsupported checkpoint payload: {path}")
    state = payload
    for key in ("student_state_dict", "model_state_dict", "state_dict", "model"):
        if isinstance(payload.get(key), dict):
            state = payload[key]
            break
    model.load_state_dict(state, strict=True)


def class_weights(dataset: base.ReviewedNpyDataset, power: float, device: torch.device) -> torch.Tensor:
    counts = np.bincount([label for _, label in dataset.samples], minlength=base.NUM_CLASSES).astype(np.float32)
    weights = np.power(counts.mean() / np.maximum(counts, 1.0), power)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    weights: torch.Tensor,
    reg_weight: float,
    grad_clip: float,
    device: torch.device,
) -> tuple[float, float, float, float]:
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_reg = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = base.make_student_input(x.to(device, non_blocking=True).float())
        y = y.to(device, non_blocking=True)
        logits, reg = model(x)
        soft_targets = base.SOFT_CLASS_PROBS[y].to(device)
        ce_per_sample = -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1)
        sample_weights = weights[y]
        ce = (ce_per_sample * sample_weights).sum() / sample_weights.sum()
        reg_per_sample = F.mse_loss(reg, base.REG_TARGETS[y].to(device), reduction="none")
        reg_loss = (reg_per_sample * sample_weights).sum() / sample_weights.sum()
        loss = ce + reg_weight * reg_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = x.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_ce += float(ce.item()) * batch_size
        total_reg += float(reg_loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch_size
    return total_loss / total, total_ce / total, total_reg / total, correct / total


def result_dict(result: base.EvalResult) -> dict[str, object]:
    return {
        "loss": result.loss,
        "raw_acc": result.raw_acc,
        "deploy_acc": result.deploy_acc,
        "false_continue": result.false_continue,
        "false_stop": result.false_stop,
        "raw_conf_mat": result.raw_conf_mat.tolist(),
        "deploy_conf_mat": result.deploy_conf_mat.tolist(),
    }


def better_p4_eval(
    current: base.EvalResult,
    current_old: base.EvalResult,
    best: base.EvalResult | None,
    min_old_deploy_acc: float,
) -> bool:
    if current_old.deploy_acc < min_old_deploy_acc:
        return False
    if best is None:
        return True
    current_key = (
        current.deploy_acc,
        current.raw_acc,
        -current.false_continue,
        -current.false_stop,
        current.abnormal_recall,
        current.half_recall,
        current.full_recall,
        -current.loss,
    )
    best_key = (
        best.deploy_acc,
        best.raw_acc,
        -best.false_continue,
        -best.false_stop,
        best.abnormal_recall,
        best.half_recall,
        best.full_recall,
        -best.loss,
    )
    return current_key > best_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the stable V3 student for the fixed P4 camera domain.")
    parser.add_argument("--train-root", type=Path, default=ROOT / "processed" / "p4_combined_train_28_18")
    parser.add_argument("--val-root", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "val")
    parser.add_argument("--old-val-root", type=Path, default=ROOT / "processed_dataset_v3_selected_test_keep")
    parser.add_argument("--init-ckpt", type=Path, default=ROOT / "workspace" / "best_v3_w05_origline_plus_newdata_tuned.pth")
    parser.add_argument("--output-ckpt", type=Path, default=ROOT / "workspace" / "best_v3_w05_p4_fixed_roi_28_18_float.pth")
    parser.add_argument("--output-onnx", type=Path, default=ROOT / "workspace" / "v3_w05_p4_fixed_roi_28_18_float.onnx")
    parser.add_argument("--report", type=Path, default=ROOT / "workspace" / "train_log_v3_w05_p4_fixed_roi_28_18.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--reg-weight", type=float, default=0.15)
    parser.add_argument("--class-balance-power", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--min-old-deploy-acc", type=float, default=0.96)
    parser.add_argument("--seed", type=int, default=430)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = base.DEVICE

    train_ds = base.ReviewedNpyDataset(args.train_root, augment=True)
    val_ds = base.ReviewedNpyDataset(args.val_root, augment=False)
    old_val_ds = base.ReviewedNpyDataset(args.old_val_root, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    old_val_loader = DataLoader(old_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = base.V3SmallReLU6Student(num_classes=base.NUM_CLASSES, width_mult=base.WIDTH_MULT).to(device)
    load_student_checkpoint(model, args.init_ckpt)
    weights = class_weights(train_ds, args.class_balance_power, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    eval_wrapper = base.Distiller(model, torch.nn.Identity()).to(device)

    best_result: base.EvalResult | None = None
    best_old_result: base.EvalResult | None = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, object]] = []

    print(f"Device: {device}")
    print(f"Train/val/old-val: {len(train_ds)}/{len(val_ds)}/{len(old_val_ds)}")
    print(f"Class weights: {[round(float(value), 4) for value in weights.cpu()]}")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_ce, train_reg, train_acc = train_epoch(
            model, train_loader, optimizer, weights, args.reg_weight, args.grad_clip, device
        )
        p4_result = base.evaluate(eval_wrapper, val_loader)
        old_result = base.evaluate(eval_wrapper, old_val_loader)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ce": train_ce,
            "train_reg": train_reg,
            "train_acc": train_acc,
            "p4_val": result_dict(p4_result),
            "old_val": result_dict(old_result),
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"| p4_raw={p4_result.raw_acc:.4f} p4_deploy={p4_result.deploy_acc:.4f} "
            f"fc={p4_result.false_continue} fs={p4_result.false_stop} "
            f"| old_raw={old_result.raw_acc:.4f} old_deploy={old_result.deploy_acc:.4f}"
        )
        print(base.summarize_confusion_matrix(p4_result.deploy_conf_mat))

        if better_p4_eval(p4_result, old_result, best_result, args.min_old_deploy_acc):
            best_result = p4_result
            best_old_result = old_result
            best_epoch = epoch
            bad_epochs = 0
            args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "student_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "epoch": epoch,
                    "p4_val": result_dict(p4_result),
                    "old_val": result_dict(old_result),
                    "train_root": str(args.train_root.resolve()),
                    "val_root": str(args.val_root.resolve()),
                    "init_ckpt": str(args.init_ckpt.resolve()),
                },
                args.output_ckpt,
            )
        else:
            bad_epochs += 1
        if epoch >= args.min_epochs and bad_epochs >= args.patience:
            print("Early stopping triggered.")
            break

    if best_result is None or best_old_result is None:
        raise RuntimeError("Fine-tuning produced no checkpoint")
    load_student_checkpoint(model, args.output_ckpt)
    base.export_student_onnx(model, args.output_onnx)
    report = {
        "best_epoch": best_epoch,
        "best_p4_val": result_dict(best_result),
        "best_old_val": result_dict(best_old_result),
        "checkpoint": str(args.output_ckpt.resolve()),
        "onnx": str(args.output_onnx.resolve()),
        "config": vars(args),
        "history": history,
    }
    report["config"] = {key: str(value) if isinstance(value, Path) else value for key, value in report["config"].items()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Best epoch: {best_epoch}; P4 deploy={best_result.deploy_acc:.4f}; old deploy={best_old_result.deploy_acc:.4f}")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
