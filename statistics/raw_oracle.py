#!/usr/bin/env python3
"""Compute score-ranked raw Oracle@K for a 3EED grounding checkpoint.

This is an inference-only utility. It intentionally constructs the dual branch
without the frozen DINO teacher because RGB supervision is unused at inference.
Teacher-only projector weights in a training checkpoint are ignored.
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import BeaUTyDETR  # noqa: E402
from src.joint_det_dataset import Joint3DDataset  # noqa: E402
from utils.eval_det import iou3d_rotated_vs_aligned  # noqa: E402


DEFAULT_KS = (1, 2, 3, 5, 10, 20, 50, 256)
DEFAULT_THRESHOLDS = (0.25, 0.50)
PLATFORMS = ("quad", "drone", "waymo")
MODES = ("contrastive", "soft_token")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute raw Oracle@K for the final 3EED decoder output."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--architecture",
        choices=("original", "exp_f"),
        default="exp_f",
        help="Model graph matching the checkpoint.",
    )
    parser.add_argument("--data_root", default="data/3eed")
    parser.add_argument("--split_dir", default="data/3eed/splits")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--inference_batch_size",
        type=int,
        default=None,
        help="Optional GPU micro-batch size; DataLoader batching stays unchanged.",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS)
    )
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of validation samples for a smoke test.",
    )
    return parser.parse_args()


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def build_dataset(args):
    selected = {name: 1 for name in PLATFORMS}
    return Joint3DDataset(
        dataset_dict=selected,
        test_dataset=selected,
        split="val",
        use_color=True,
        use_height=False,
        overfit=False,
        data_path=args.data_root,
        split_dir=args.split_dir,
        detect_intermediate=True,
        use_multiview=False,
        butd=False,
        butd_gt=False,
        butd_cls=False,
        augment_det=False,
        debug=False,
        use_dino_teacher=False,
    )


def build_model(architecture):
    # The frozen DINO teacher is always omitted because it is unused during
    # inference. Experiment F still retains its learned dual branch.
    use_dual_branch = architecture == "exp_f"
    return BeaUTyDETR(
        num_class=256,
        num_obj_class=485,
        input_feature_dim=3,
        num_queries=256,
        num_decoder_layers=6,
        self_position_embedding="loc_learned",
        contrastive_align_loss=True,
        butd=False,
        self_attend=True,
        use_dual_branch=use_dual_branch,
        use_dino_teacher=False,
        dino_layers=(12,),
        dino_sampling="bilinear",
    )


def load_model_checkpoint(model, checkpoint_path):
    load_kwargs = {"map_location": "cpu"}
    if "mmap" in torch.load.__code__.co_varnames:
        load_kwargs["mmap"] = True
    checkpoint = torch.load(checkpoint_path, **load_kwargs)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    state_dict = {
        key[len("module.") :] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    model_state = model.state_dict()
    ignored = []
    compatible = {}
    for key, value in state_dict.items():
        if key not in model_state:
            if key.startswith("dual_branch.projector."):
                ignored.append(key)
                continue
            raise RuntimeError(f"Unexpected checkpoint key: {key}")
        if model_state[key].shape != value.shape:
            raise RuntimeError(
                f"Shape mismatch for {key}: checkpoint={tuple(value.shape)}, "
                f"model={tuple(model_state[key].shape)}"
            )
        compatible[key] = value

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    allowed_missing = [
        key
        for key in missing
        if key.startswith("dual_branch.projector.")
        or key.startswith("dual_branch.dino.")
    ]
    invalid_missing = [key for key in missing if key not in allowed_missing]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={invalid_missing[:20]}, "
            f"unexpected={unexpected[:20]}"
        )
    return checkpoint.get("epoch"), len(ignored)


def target_scores(end_points, positive_map):
    target_map = positive_map[:, 0]

    query_tokens = torch.matmul(
        end_points["last_proj_queries"],
        end_points["proj_tokens"].transpose(-1, -2),
    )
    contrastive_probs = (query_tokens / 0.07).softmax(dim=-1)
    contrastive_map = target_map[:, : contrastive_probs.shape[-1]]
    contrastive_scores = (
        contrastive_probs * contrastive_map.unsqueeze(1)
    ).sum(dim=-1)

    soft_probs = end_points["last_sem_cls_scores"].softmax(dim=-1)
    soft_map = target_map[:, : soft_probs.shape[-1]]
    soft_scores = (soft_probs * soft_map.unsqueeze(1)).sum(dim=-1)
    return {
        "contrastive": contrastive_scores,
        "soft_token": soft_scores,
    }


def empty_counts(ks, thresholds):
    hits = defaultdict(int)
    totals = defaultdict(int)
    for mode in MODES:
        for dimension in ("overall",) + PLATFORMS:
            for threshold in thresholds:
                for k in ks:
                    hits[(mode, dimension, threshold, k)] = 0
                    totals[(mode, dimension, threshold, k)] = 0
    return hits, totals


def update_counts(
    hits,
    totals,
    scores_by_mode,
    pred_boxes,
    gt_boxes,
    platforms,
    ks,
    thresholds,
):
    for batch_index, platform in enumerate(platforms):
        ious, _ = iou3d_rotated_vs_aligned(
            gt_boxes[batch_index, :1],
            pred_boxes[batch_index],
        )
        ious = ious[0]
        for mode, scores in scores_by_mode.items():
            order = scores[batch_index].argsort(descending=True)
            ranked_ious = ious.index_select(0, order)
            for dimension in ("overall", platform):
                for threshold in thresholds:
                    correct = ranked_ious > threshold
                    for k in ks:
                        key = (mode, dimension, threshold, k)
                        hits[key] += int(correct[:k].any().item())
                        totals[key] += 1


def serialise_results(hits, totals, ks, thresholds):
    result = {}
    for mode in MODES:
        result[mode] = {}
        for dimension in ("overall",) + PLATFORMS:
            result[mode][dimension] = {}
            for threshold in thresholds:
                threshold_key = f"{threshold:.2f}"
                result[mode][dimension][threshold_key] = {}
                for k in ks:
                    key = (mode, dimension, threshold, k)
                    total = totals[key]
                    result[mode][dimension][threshold_key][str(k)] = {
                        "hits": hits[key],
                        "total": total,
                        "accuracy": hits[key] / total if total else None,
                    }
    return result


def write_csv(path, results, ks, thresholds):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["mode", "dimension", "iou_threshold", "k", "hits", "total", "accuracy"]
        )
        for mode in MODES:
            for dimension in ("overall",) + PLATFORMS:
                for threshold in thresholds:
                    values = results[mode][dimension][f"{threshold:.2f}"]
                    for k in ks:
                        item = values[str(k)]
                        writer.writerow(
                            [
                                mode,
                                dimension,
                                f"{threshold:.2f}",
                                k,
                                item["hits"],
                                item["total"],
                                item["accuracy"],
                            ]
                        )


def print_tables(results, ks, thresholds, mode="contrastive"):
    print(f"\nRaw Oracle results ({mode}, last_ decoder)")
    for threshold in thresholds:
        print(f"\nIoU > {threshold:.2f}")
        header = ["dimension"] + [f"K={k}" for k in ks]
        print(" | ".join(header))
        print(" | ".join(["---"] * len(header)))
        for dimension in ("overall",) + PLATFORMS:
            values = results[mode][dimension][f"{threshold:.2f}"]
            row = [dimension]
            for k in ks:
                accuracy = values[str(k)]["accuracy"]
                row.append("n/a" if accuracy is None else f"{100.0 * accuracy:.2f}%")
            print(" | ".join(row))


def slice_batch(batch, start, end):
    """Slice batched fields while preserving scalar/shared metadata."""
    batch_size = len(batch["dataset_name"])
    sliced = {}
    for key, value in batch.items():
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and value.shape[0] == batch_size
        ):
            sliced[key] = value[start:end]
        elif isinstance(value, (list, tuple)) and len(value) == batch_size:
            sliced[key] = value[start:end]
        else:
            sliced[key] = value
    return sliced


def main():
    args = parse_args()
    args.ks = sorted(set(args.ks))
    args.thresholds = sorted(set(args.thresholds))
    if args.inference_batch_size is None:
        args.inference_batch_size = args.batch_size
    if not 1 <= args.inference_batch_size <= args.batch_size:
        raise ValueError("--inference_batch_size must be in [1, --batch_size]")
    if args.ks[0] < 1 or args.ks[-1] > 256:
        raise ValueError("All K values must be in [1, 256]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint_path = Path(args.checkpoint).resolve()
    if args.output_dir is None:
        output_dir = checkpoint_path.parent / "raw_oracle"
    else:
        output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    dataset = build_dataset(args)
    generator = torch.Generator()
    generator.manual_seed(0)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        pin_memory=args.device.startswith("cuda"),
        drop_last=False,
        generator=generator,
    )

    model = build_model(args.architecture)
    epoch, ignored_keys = load_model_checkpoint(model, checkpoint_path)
    device = torch.device(args.device)
    model.to(device)
    model.eval()
    print(
        f"Loaded {checkpoint_path} (epoch={epoch}); "
        f"ignored {ignored_keys} teacher-only projector keys"
    )
    print(f"Validation samples: {len(dataset)}")

    hits, totals = empty_counts(args.ks, args.thresholds)
    processed = 0
    with torch.inference_mode():
        for loader_batch in loader:
            loader_batch_size = len(loader_batch["dataset_name"])
            for start in range(0, loader_batch_size, args.inference_batch_size):
                batch = slice_batch(
                    loader_batch,
                    start,
                    min(start + args.inference_batch_size, loader_batch_size),
                )
                point_clouds = batch["point_clouds"].to(
                    device, dtype=torch.float32, non_blocking=True
                )
                end_points = model(
                    {
                        "point_clouds": point_clouds,
                        "text": batch["utterances"],
                    }
                )
                pred_boxes = torch.cat(
                    [end_points["last_center"], end_points["last_pred_size"]],
                    dim=-1,
                )
                scores = target_scores(
                    end_points,
                    batch["positive_map"].to(device, dtype=torch.float32),
                )
                # The IoU implementation is CPU based. Transfer each complete
                # tensor once instead of synchronizing for every candidate.
                scores_cpu = {
                    mode: values.detach().cpu()
                    for mode, values in scores.items()
                }
                update_counts(
                    hits,
                    totals,
                    scores_cpu,
                    pred_boxes.detach().cpu(),
                    batch["gt_bboxes"].to(dtype=torch.float32),
                    batch["dataset_name"],
                    args.ks,
                    args.thresholds,
                )
                micro_batch_size = len(batch["dataset_name"])
                processed += micro_batch_size
                if processed % args.print_freq < micro_batch_size:
                    print(
                        f"Processed {processed}/{len(dataset)} samples", flush=True
                    )
                if args.limit is not None and processed >= args.limit:
                    break
            if args.limit is not None and processed >= args.limit:
                break

    results = serialise_results(hits, totals, args.ks, args.thresholds)
    payload = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": epoch,
        "architecture": args.architecture,
        "prefix": "last_",
        "raw_oracle_definition": "score-ranked candidates; success if any of top-K has IoU > threshold",
        "ks": args.ks,
        "thresholds": args.thresholds,
        "data_loader_batch_size": args.batch_size,
        "inference_batch_size": args.inference_batch_size,
        "processed_samples": processed,
        "results": results,
    }
    json_path = output_dir / "raw_oracle.json"
    csv_path = output_dir / "raw_oracle.csv"
    with open(json_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    write_csv(csv_path, results, args.ks, args.thresholds)
    print_tables(results, args.ks, args.thresholds, mode="contrastive")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


if __name__ == "__main__":
    main()
