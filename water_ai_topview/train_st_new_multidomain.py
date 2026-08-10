from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import train_distill_v3_w05_relu6 as base
from train_p4_finetune import load_student_checkpoint, result_dict


ROOT = Path(__file__).resolve().parent
DOMAIN_IDS = {"legacy": 0, "p4": 1, "new": 2, "extension": 3}
DOMAIN_TARGETS = {"legacy": 0.25, "p4": 0.15, "new": 0.45, "extension": 0.15}


class MultiDomainDataset(Dataset):
    def __init__(self, roots: dict[str, Path], augment: bool):
        self.samples: list[tuple[Path, int, str]] = []
        self.augment = augment
        self.rng = np.random.default_rng(20260809)
        for domain, root in roots.items():
            if domain not in DOMAIN_IDS:
                raise ValueError(domain)
            dataset = base.ReviewedNpyDataset(root, augment=False)
            self.samples.extend((path, label, domain) for path, label in dataset.samples)
        if not self.samples:
            raise RuntimeError("Multi-domain training set is empty")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, domain = self.samples[index]
        array = np.load(path).astype(np.float32)
        if array.ndim == 2:
            array = array[None, :, :]
        elif array.ndim == 3 and array.shape[-1] == 1:
            array = np.transpose(array, (2, 0, 1))
        if array.shape != (1, 224, 224):
            raise RuntimeError(f"Unexpected tensor shape {array.shape}: {path}")
        array = np.clip(array, 0.0, 1.0)
        if self.augment:
            array = base._apply_online_augment(array, self.rng, label)
        return (
            torch.from_numpy(array),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(DOMAIN_IDS[domain], dtype=torch.long),
        )


def configure_augmentation() -> None:
    base.AUG_GAMMA = 0.12
    base.AUG_BRIGHTNESS = 0.08
    base.AUG_CONTRAST = 0.08
    base.AUG_ROTATE = 1.5
    base.AUG_SHIFT = 2.0
    base.AUG_BLUR_P = 0.10
    base.AUG_NOISE_P = 0.10
    base.AUG_OCCLUDE_P = 0.08
    base.AUG_OCCLUDE_ON_NORMAL = False
    base.AUG_REFLECTION_P = 0.30


def sampler_for(
    dataset: MultiDomainDataset,
    epoch_samples: int,
    seed: int,
    domain_targets: dict[str, float],
) -> WeightedRandomSampler:
    counts: dict[tuple[str, int], int] = Counter((domain, label) for _, label, domain in dataset.samples)
    class_counts = {
        domain: sum(1 for (sample_domain, _label), count in counts.items() if sample_domain == domain and count > 0)
        for domain in domain_targets
    }
    weights = [
        domain_targets[domain] / (class_counts[domain] * counts[(domain, label)])
        for _, label, domain in dataset.samples
    ]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=epoch_samples,
        replacement=True,
        generator=generator,
    )


def freeze_batch_norm(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False


def evaluate_model(model: torch.nn.Module, root: Path, batch_size: int, workers: int) -> base.EvalResult:
    dataset = base.ReviewedNpyDataset(root, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    wrapper = base.Distiller(model, torch.nn.Identity()).to(base.DEVICE)
    return base.evaluate(wrapper, loader)


def better_candidate(
    new_result: base.EvalResult,
    extension_result: base.EvalResult,
    legacy_result: base.EvalResult,
    p4_result: base.EvalResult,
    best_new: base.EvalResult | None,
    best_extension: base.EvalResult | None,
    min_legacy: float,
    min_p4: float,
    min_extension: float,
) -> bool:
    if (legacy_result.deploy_acc < min_legacy or p4_result.deploy_acc < min_p4
            or extension_result.deploy_acc < min_extension):
        return False
    if best_new is None or best_extension is None:
        return True
    current = (
        new_result.deploy_acc,
        extension_result.deploy_acc,
        -new_result.false_continue,
        new_result.abnormal_recall,
        new_result.full_recall,
        new_result.half_recall,
        -new_result.false_stop,
        new_result.raw_acc,
        -new_result.loss,
    )
    best = (
        best_new.deploy_acc,
        best_extension.deploy_acc,
        -best_new.false_continue,
        best_new.abnormal_recall,
        best_new.full_recall,
        best_new.half_recall,
        -best_new.false_stop,
        best_new.raw_acc,
        -best_new.loss,
    )
    return current > best


def train_epoch(
    model: torch.nn.Module,
    anchor: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    reg_weight: float,
    stability_weight: float,
    temperature: float,
    grad_clip: float,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = defaultdict(float)
    count = 0
    for inputs, labels, domains in loader:
        inputs = inputs.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True)
        domains = domains.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits, regression = model(inputs)
            soft_targets = base.SOFT_CLASS_PROBS.to(device)[labels]
            ce = -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            reg = F.mse_loss(regression, base.REG_TARGETS.to(device)[labels])
            stable_mask = (domains != DOMAIN_IDS["new"]) & (domains != DOMAIN_IDS["extension"])
            if stable_mask.any() and stability_weight > 0:
                with torch.no_grad():
                    anchor_logits, anchor_reg = anchor(inputs[stable_mask])
                stability_cls = F.kl_div(
                    F.log_softmax(logits[stable_mask] / temperature, dim=1),
                    F.softmax(anchor_logits / temperature, dim=1),
                    reduction="batchmean",
                ) * (temperature**2)
                stability_reg = F.mse_loss(regression[stable_mask], anchor_reg)
            else:
                stability_cls = logits.new_zeros(())
                stability_reg = logits.new_zeros(())
            loss = ce + reg_weight * reg + stability_weight * (stability_cls + 0.25 * stability_reg)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch = inputs.shape[0]
        count += batch
        totals["loss"] += float(loss.detach()) * batch
        totals["ce"] += float(ce.detach()) * batch
        totals["reg"] += float(reg.detach()) * batch
        totals["stability_cls"] += float(stability_cls.detach()) * batch
        totals["stability_reg"] += float(stability_reg.detach()) * batch
        totals["accuracy"] += int((logits.argmax(dim=1) == labels).sum())
    return {name: value / count for name, value in totals.items()}


def load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    for key in ("student_state_dict", "model_state_dict", "state_dict", "model"):
        if isinstance(payload, dict) and isinstance(payload.get(key), dict):
            return payload[key]
    if isinstance(payload, dict) and payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload
    raise RuntimeError(f"Unsupported checkpoint: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the water-level student for the new ST domain.")
    parser.add_argument("--legacy-train", type=Path, default=ROOT / "processed_dataset_v3_selected_train_plus_newdata")
    parser.add_argument("--p4-train", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "train")
    parser.add_argument("--new-train", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2" / "train")
    parser.add_argument("--extension-train", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2_cup_extension" / "train")
    parser.add_argument("--new-val", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2" / "val")
    parser.add_argument("--new-external", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2" / "external_test")
    parser.add_argument("--extension-val", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2_cup_extension" / "val")
    parser.add_argument("--extension-external", type=Path, default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2_cup_extension" / "external_test")
    parser.add_argument("--legacy-val", type=Path, default=ROOT / "processed_dataset_v3_selected_test_keep")
    parser.add_argument("--p4-val", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "val")
    parser.add_argument("--p4-external", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "external_test")
    parser.add_argument("--init-ckpt", type=Path, default=ROOT / "workspace" / "best_v3_w05_p4_fixed_roi_28_18_float.pth")
    parser.add_argument("--output-ckpt", type=Path, default=ROOT / "workspace" / "best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v2_float.pth")
    parser.add_argument("--output-onnx", type=Path, default=ROOT / "workspace" / "waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v2_float.onnx")
    parser.add_argument("--report", type=Path, default=ROOT / "eval_reports" / "st_new_roi_x50_y-1" / "float_training_report.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epoch-samples", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--reg-weight", type=float, default=0.15)
    parser.add_argument("--stability-weight", type=float, default=0.12)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--freeze-bn-epoch", type=int, default=3)
    parser.add_argument("--min-legacy-acc", type=float, default=0.95)
    parser.add_argument("--min-p4-acc", type=float, default=0.90)
    parser.add_argument("--min-extension-acc", type=float, default=0.80)
    parser.add_argument("--legacy-target", type=float, default=DOMAIN_TARGETS["legacy"])
    parser.add_argument("--p4-target", type=float, default=DOMAIN_TARGETS["p4"])
    parser.add_argument("--new-target", type=float, default=DOMAIN_TARGETS["new"])
    parser.add_argument("--extension-target", type=float, default=DOMAIN_TARGETS["extension"])
    parser.add_argument("--seed", type=int, default=20260809)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    configure_augmentation()
    device = base.DEVICE
    domain_targets = {
        "legacy": args.legacy_target,
        "p4": args.p4_target,
        "new": args.new_target,
        "extension": args.extension_target,
    }
    target_sum = sum(domain_targets.values())
    if target_sum <= 0.0 or any(value <= 0.0 for value in domain_targets.values()):
        raise ValueError(f"Domain targets must be positive: {domain_targets}")
    domain_targets = {name: value / target_sum for name, value in domain_targets.items()}
    train_dataset = MultiDomainDataset(
        {"legacy": args.legacy_train, "p4": args.p4_train, "new": args.new_train,
         "extension": args.extension_train},
        augment=True,
    )
    sampler = sampler_for(train_dataset, args.epoch_samples, args.seed, domain_targets)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    model = base.V3SmallReLU6Student(num_classes=base.NUM_CLASSES, width_mult=base.WIDTH_MULT).to(device)
    load_student_checkpoint(model, args.init_ckpt)
    anchor = base.V3SmallReLU6Student(num_classes=base.NUM_CLASSES, width_mult=base.WIDTH_MULT).to(device)
    anchor.load_state_dict(model.state_dict(), strict=True)
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.08)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    baseline = {
        "new_val": result_dict(evaluate_model(model, args.new_val, args.batch_size, args.workers)),
        "extension_val": result_dict(evaluate_model(model, args.extension_val, args.batch_size, args.workers)),
        "legacy_val": result_dict(evaluate_model(model, args.legacy_val, args.batch_size, args.workers)),
        "p4_val": result_dict(evaluate_model(model, args.p4_val, args.batch_size, args.workers)),
    }
    print(f"Device: {device}; train samples={len(train_dataset)}; sampled per epoch={args.epoch_samples}")
    print(f"Baseline new/extension/legacy/P4 deploy: {baseline['new_val']['deploy_acc']:.4f}/"
          f"{baseline['extension_val']['deploy_acc']:.4f}/{baseline['legacy_val']['deploy_acc']:.4f}/"
          f"{baseline['p4_val']['deploy_acc']:.4f}")

    history: list[dict[str, object]] = []
    best_new: base.EvalResult | None = None
    best_extension: base.EvalResult | None = None
    best_legacy: base.EvalResult | None = None
    best_p4: base.EvalResult | None = None
    best_epoch = 0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        if epoch >= args.freeze_bn_epoch:
            freeze_batch_norm(model)
        train_metrics = train_epoch(
            model,
            anchor,
            train_loader,
            optimizer,
            scaler,
            args.reg_weight,
            args.stability_weight,
            args.temperature,
            args.grad_clip,
            device,
        )
        scheduler.step()
        new_result = evaluate_model(model, args.new_val, args.batch_size, args.workers)
        extension_result = evaluate_model(model, args.extension_val, args.batch_size, args.workers)
        legacy_result = evaluate_model(model, args.legacy_val, args.batch_size, args.workers)
        p4_result = evaluate_model(model, args.p4_val, args.batch_size, args.workers)
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "new_val": result_dict(new_result),
            "extension_val": result_dict(extension_result),
            "legacy_val": result_dict(legacy_result),
            "p4_val": result_dict(p4_result),
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} loss={train_metrics['loss']:.4f} train={train_metrics['accuracy']:.4f} "
            f"| new raw/deploy={new_result.raw_acc:.4f}/{new_result.deploy_acc:.4f} fc={new_result.false_continue} fs={new_result.false_stop} "
            f"| extension={extension_result.deploy_acc:.4f} "
            f"| legacy={legacy_result.deploy_acc:.4f} p4={p4_result.deploy_acc:.4f}"
        )
        print(base.summarize_confusion_matrix(new_result.deploy_conf_mat))
        print("extension conf_mat rows=true cols=pred")
        print(base.summarize_confusion_matrix(extension_result.deploy_conf_mat))
        if better_candidate(
            new_result,
            extension_result,
            legacy_result,
            p4_result,
            best_new,
            best_extension,
            args.min_legacy_acc,
            args.min_p4_acc,
            args.min_extension_acc,
        ):
            best_new, best_extension, best_legacy, best_p4 = new_result, extension_result, legacy_result, p4_result
            best_epoch = epoch
            stale = 0
            args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "student_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "epoch": epoch,
                    "new_val": result_dict(new_result),
                    "extension_val": result_dict(extension_result),
                    "legacy_val": result_dict(legacy_result),
                    "p4_val": result_dict(p4_result),
                    "init_ckpt": str(args.init_ckpt.resolve()),
                    "domain_targets": domain_targets,
                },
                args.output_ckpt,
            )
        else:
            stale += 1
        if epoch >= args.min_epochs and stale >= args.patience:
            print("Early stopping triggered.")
            break

    if best_new is None or best_extension is None or best_legacy is None or best_p4 is None:
        raise RuntimeError(
            "No checkpoint satisfied regression constraints; refusing to export or open external tests."
        )
    model.load_state_dict(load_checkpoint_state(args.output_ckpt), strict=True)
    model.to(device).eval()
    final_sets = {
        "new_val": result_dict(evaluate_model(model, args.new_val, args.batch_size, args.workers)),
        "new_external": result_dict(evaluate_model(model, args.new_external, args.batch_size, args.workers)),
        "extension_val": result_dict(evaluate_model(model, args.extension_val, args.batch_size, args.workers)),
        "extension_external": result_dict(evaluate_model(model, args.extension_external, args.batch_size, args.workers)),
        "legacy_val": result_dict(evaluate_model(model, args.legacy_val, args.batch_size, args.workers)),
        "p4_val": result_dict(evaluate_model(model, args.p4_val, args.batch_size, args.workers)),
        "p4_external": result_dict(evaluate_model(model, args.p4_external, args.batch_size, args.workers)),
    }
    base.export_student_onnx(model.cpu(), args.output_onnx)
    report = {
        "best_epoch": best_epoch,
        "baseline": baseline,
        "best": {
            "new_val": result_dict(best_new),
            "extension_val": result_dict(best_extension),
            "legacy_val": result_dict(best_legacy),
            "p4_val": result_dict(best_p4),
        },
        "final_sets": final_sets,
        "checkpoint": str(args.output_ckpt.resolve()),
        "onnx": str(args.output_onnx.resolve()),
        "domain_targets": domain_targets,
        "config": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Best epoch {best_epoch}; final deploy new-val/new-ext/extension-val/extension-ext/legacy/P4/P4-ext="
        f"{final_sets['new_val']['deploy_acc']:.4f}/{final_sets['new_external']['deploy_acc']:.4f}/"
        f"{final_sets['extension_val']['deploy_acc']:.4f}/{final_sets['extension_external']['deploy_acc']:.4f}/"
        f"{final_sets['legacy_val']['deploy_acc']:.4f}/{final_sets['p4_val']['deploy_acc']:.4f}/"
        f"{final_sets['p4_external']['deploy_acc']:.4f}"
    )
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
