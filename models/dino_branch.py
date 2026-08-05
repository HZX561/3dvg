# ------------------------------------------------------------------------
# 3EED: Ground Everything Everywhere in 3D
# Geometry / Semantic Dual-Branch with a frozen DINO image teacher.
#
# This module is designed to be a *pluggable* component inserted between
# the Point Transformer backbone (Point_Backbone_V2) and the Bi-Encoder.
#
#   Point Cloud -> pretrained Point_Backbone_V2 -> seed_features (B,288,1024)
#                                           |
#                    +----------------------+--------------------+
#                    |                                           |
#              GeometryBranch                            SemanticBranch
#              (feature + xyz)                           (DINO-distilled)
#                    |                                           |
#                    +------------- concat Fusion ---------------+
#                                           |
#                                  enhanced feature
#
# The SemanticBranch is distilled against a *frozen* DINO ViT.  Point-to-
# pixel correspondences are built from the registered RGB image + camera
# intrinsics/extrinsics that ship with the 3EED dataset.  DINO alignment
# is gated per-sample by `proj_valid`: samples whose point-cloud->image
# projection cannot be verified automatically skip the DINO alignment loss
# while keeping the rest of the pipeline intact.
#
# DINO never participates at inference time and is always frozen.
# ------------------------------------------------------------------------
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# DINO image normalization (ImageNet stats, as used by the HF ViTImageProcessor)
DINO_IMAGE_MEAN = (0.485, 0.456, 0.406)
DINO_IMAGE_STD = (0.229, 0.224, 0.225)
DINO_IMAGE_SIZE = 224
DINO_PATCH_SIZE = 16
DINO_GRID = DINO_IMAGE_SIZE // DINO_PATCH_SIZE  # 14
DINO_NUM_PATCHES = DINO_GRID * DINO_GRID  # 196

DINO_MODEL_NAME = os.environ.get("DINO_MODEL_NAME", "facebook/dino-vitb16")


def extract_patch_tokens(tokens, num_register_tokens=0,
                         expected_num_patches=DINO_NUM_PATCHES):
    """Remove CLS/register tokens and return spatial patch tokens only.

    Hugging Face DINO ViT outputs are ordered as CLS, optional register
    tokens, then spatial patch tokens. DINO ViT-B/16 has no registers,
    whereas DINOv3-B/16 has four. Keeping this logic config-driven avoids
    silently shifting point-to-patch correspondences when changing teachers.
    """
    if tokens.ndim != 3:
        raise ValueError(
            f"Expected DINO tokens with shape (B,T,D), got {tuple(tokens.shape)}"
        )
    num_register_tokens = int(num_register_tokens or 0)
    first_patch = 1 + num_register_tokens
    expected_tokens = first_patch + int(expected_num_patches)
    if tokens.shape[1] != expected_tokens:
        raise ValueError(
            "Unexpected DINO token count: got {}, expected {} "
            "(1 CLS + {} register + {} patch tokens)".format(
                tokens.shape[1], expected_tokens, num_register_tokens,
                expected_num_patches,
            )
        )
    return tokens[:, first_patch:, :]


# ===========================================================================
# Point-cloud -> image projection helpers
# ===========================================================================
def _normalize_image_hw(image_size):
    """Return image size as (height, width), accepting the legacy scalar."""
    if isinstance(image_size, int):
        return int(image_size), int(image_size)
    if len(image_size) != 2:
        raise ValueError(f"Expected image size (height, width), got {image_size}")
    return int(image_size[0]), int(image_size[1])


@torch.no_grad()
def project_points_to_image(
    xyz,
    extrinsic,
    intrinsic,
    img_size=DINO_IMAGE_SIZE,
    patch=DINO_PATCH_SIZE,
    depth_thr=0.1,
    boundary_margin=0,
    return_uv_depth=False,
):
    """Project 3D points into a DINO image and its rectangular patch grid."""
    image_h, image_w = _normalize_image_hw(img_size)
    if image_h % patch != 0 or image_w % patch != 0:
        raise ValueError(
            f"Image size {(image_h, image_w)} must be divisible by patch {patch}"
        )
    if boundary_margin < 0 or 2 * boundary_margin >= min(image_h, image_w):
        raise ValueError(f"Invalid image boundary margin: {boundary_margin}")

    dev = xyz.device
    K = intrinsic.to(dev).float()
    R = extrinsic.to(dev).float()[:, :3, :3]
    t = extrinsic.to(dev).float()[:, :3, 3]

    cam = torch.einsum("bij,bnj->bni", R, xyz) + t.unsqueeze(1)
    depth = cam[..., 2]
    projected = torch.einsum("bij,bnj->bni", K, cam)
    depth_safe = torch.where(
        depth.abs() < 1e-6, torch.full_like(depth, 1e-6), depth
    )
    uv = projected[..., :2] / depth_safe.unsqueeze(-1)
    u, v = uv.unbind(dim=-1)

    margin = float(boundary_margin)
    valid = (
        (u >= margin)
        & (u < image_w - margin)
        & (v >= margin)
        & (v < image_h - margin)
        & (depth > depth_thr)
    )

    grid_h = image_h // patch
    grid_w = image_w // patch
    col = torch.clamp((u / patch).long(), 0, grid_w - 1)
    row = torch.clamp((v / patch).long(), 0, grid_h - 1)
    patch_idx = row * grid_w + col
    patch_idx = torch.where(valid, patch_idx, torch.zeros_like(patch_idx))

    if return_uv_depth:
        return patch_idx, valid, uv, depth
    return patch_idx, valid


@torch.no_grad()
def gather_patch_tokens_to_points(patch_tokens, patch_idx, valid):
    """Gather one hard-assigned DINO patch token for each projected point."""
    dim = patch_tokens.shape[-1]
    gathered = torch.gather(
        patch_tokens, 1, patch_idx.unsqueeze(-1).expand(-1, -1, dim)
    )
    return gathered * valid.unsqueeze(-1).to(gathered.dtype)


def patch_tokens_to_feature_map(
    patch_tokens, image_size, patch_size=DINO_PATCH_SIZE
):
    """Restore a dynamic rectangular patch-token grid as (B,C,H_patch,W_patch)."""
    image_h, image_w = _normalize_image_hw(image_size)
    grid_h = image_h // patch_size
    grid_w = image_w // patch_size
    batch, num_patches, dim = patch_tokens.shape
    if num_patches != grid_h * grid_w:
        raise ValueError(
            f"Got {num_patches} patch tokens, expected {grid_h * grid_w} "
            f"for image {(image_h, image_w)}"
        )
    return (
        patch_tokens.view(batch, grid_h, grid_w, dim)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


@torch.no_grad()
def bilinear_sample_patch_tokens(
    patch_tokens,
    uv,
    valid,
    image_size,
    patch_size=DINO_PATCH_SIZE,
):
    """Bilinearly sample a rectangular patch-token grid at continuous pixels."""
    image_h, image_w = _normalize_image_hw(image_size)
    grid_h = image_h // patch_size
    grid_w = image_w // patch_size
    feature_map = patch_tokens_to_feature_map(
        patch_tokens, (image_h, image_w), patch_size
    )
    # With align_corners=False, 2*u/W-1 maps patch centres
    # (u=patch/2, 3*patch/2, ...) exactly to token centres.
    sample_grid = torch.stack(
        (
            2.0 * uv[..., 0] / float(image_w) - 1.0,
            2.0 * uv[..., 1] / float(image_h) - 1.0,
        ),
        dim=-1,
    ).unsqueeze(2)
    sampled = F.grid_sample(
        feature_map,
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    sampled = sampled.squeeze(-1).transpose(1, 2).contiguous()
    return sampled * valid.unsqueeze(-1).to(sampled.dtype)


@torch.no_grad()
def sparse_zbuffer_visibility(
    seed_uv,
    seed_depth,
    seed_valid,
    dense_xyz,
    extrinsic,
    intrinsic,
    image_size,
    depth_thr=0.1,
    abs_tolerance=0.3,
    rel_tolerance=0.03,
    radius=1,
):
    """Filter camera-occluded seeds using a sparse LiDAR pseudo-depth image.

    The input point cloud is projected to the image and reduced by minimum
    camera depth per pixel. A small neighbourhood compensates for sparse LiDAR
    sampling and minor calibration error. Seeds without any nearby depth
    observation are retained instead of being discarded blindly.
    """
    image_h, image_w = _normalize_image_hw(image_size)
    _, dense_valid, dense_uv, dense_depth = project_points_to_image(
        dense_xyz,
        extrinsic,
        intrinsic,
        img_size=(image_h, image_w),
        patch=DINO_PATCH_SIZE,
        depth_thr=depth_thr,
        boundary_margin=0,
        return_uv_depth=True,
    )

    batch = dense_xyz.shape[0]
    dense_x = dense_uv[..., 0].floor().long().clamp(0, image_w - 1)
    dense_y = dense_uv[..., 1].floor().long().clamp(0, image_h - 1)
    dense_index = dense_y * image_w + dense_x
    source_depth = torch.where(
        dense_valid, dense_depth, torch.full_like(dense_depth, float("inf"))
    )
    depth_buffer = dense_depth.new_full(
        (batch, image_h * image_w), float("inf")
    )
    depth_buffer.scatter_reduce_(
        1, dense_index, source_depth, reduce="amin", include_self=True
    )
    depth_image = depth_buffer.view(batch, 1, image_h, image_w)

    if radius > 0:
        kernel = 2 * int(radius) + 1
        depth_image = -F.max_pool2d(
            -depth_image, kernel_size=kernel, stride=1, padding=int(radius)
        )

    seed_x = seed_uv[..., 0].floor().long().clamp(0, image_w - 1)
    seed_y = seed_uv[..., 1].floor().long().clamp(0, image_h - 1)
    seed_index = seed_y * image_w + seed_x
    reference_depth = torch.gather(
        depth_image.flatten(1), 1, seed_index
    )
    has_reference = torch.isfinite(reference_depth)
    tolerance = torch.maximum(
        reference_depth.new_full(reference_depth.shape, float(abs_tolerance)),
        reference_depth * float(rel_tolerance),
    )
    depth_consistent = seed_depth <= reference_depth + tolerance
    return seed_valid & (~has_reference | depth_consistent)


# ===========================================================================
# Frozen DINO image encoder (teacher)
# ===========================================================================
class FrozenDINOEncoder(nn.Module):
    """Frozen DINO teacher returning concatenated spatial tokens from selected blocks."""

    def __init__(
        self,
        model_name=DINO_MODEL_NAME,
        hidden_size=None,
        image_height=DINO_IMAGE_SIZE,
        image_width=DINO_IMAGE_SIZE,
        layers=(6, 9, 12),
    ):
        super().__init__()
        self.model_name = model_name
        self.hidden_size = int(hidden_size) if hidden_size is not None else None
        self.image_size = (int(image_height), int(image_width))
        self.requested_layers = tuple(int(layer) for layer in layers)
        self.layers = None
        self.num_hidden_layers = None
        self.patch_size = DINO_PATCH_SIZE
        self.num_register_tokens = 0
        self._backbone = None
        self._loaded = False
        self._ensure_loaded()

    @property
    def output_dim(self):
        return self.hidden_size * len(self.layers)

    def _ensure_loaded(self):
        if self._loaded:
            return
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(self.model_name)
        config = backbone.config
        actual_hidden_size = int(config.hidden_size)
        if self.hidden_size is not None and actual_hidden_size != self.hidden_size:
            raise ValueError(
                f"DINO hidden size is {actual_hidden_size}, expected {self.hidden_size}"
            )
        self.hidden_size = actual_hidden_size
        self.num_hidden_layers = int(config.num_hidden_layers)
        if not self.requested_layers:
            raise ValueError("At least one DINO block must be selected")
        if len(set(self.requested_layers)) != len(self.requested_layers):
            raise ValueError(f"Duplicate DINO block indices: {self.requested_layers}")
        invalid_layers = [
            layer for layer in self.requested_layers
            if layer < 1 or layer > self.num_hidden_layers
        ]
        if invalid_layers:
            raise ValueError(
                f"DINO block indices {invalid_layers} are outside "
                f"[1, {self.num_hidden_layers}]"
            )
        self.layers = self.requested_layers

        native_size = int(getattr(config, "image_size", DINO_IMAGE_SIZE))
        self.patch_size = int(getattr(config, "patch_size", DINO_PATCH_SIZE))
        requested_is_native = self.image_size == (native_size, native_size)
        if not requested_is_native and getattr(config, "model_type", "") != "dinov3_vit":
            raise ValueError(
                "Rectangular/non-native teacher input is enabled only for "
                f"DINOv3; model_type={getattr(config, 'model_type', None)!r}"
            )
        if (
            self.image_size[0] % self.patch_size != 0
            or self.image_size[1] % self.patch_size != 0
        ):
            raise ValueError(
                f"DINO image size {self.image_size} must be divisible by "
                f"patch size {self.patch_size}"
            )
        self.num_register_tokens = int(
            getattr(config, "num_register_tokens", 0) or 0
        )
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        self._backbone = backbone
        self._loaded = True

    def train(self, mode=True):
        super().train(mode)
        if self._backbone is not None:
            self._backbone.eval()
        return self

    def forward(self, image):
        self._ensure_loaded()
        actual_size = tuple(int(v) for v in image.shape[-2:])
        if actual_size != self.image_size:
            raise ValueError(
                f"DINO input has size {actual_size}, expected {self.image_size}"
            )
        self._backbone = self._backbone.to(image.device)
        self._backbone.eval()
        with torch.no_grad():
            outputs = self._backbone(
                pixel_values=image, output_hidden_states=True
            )

        expected_patches = (
            self.image_size[0] // self.patch_size
        ) * (self.image_size[1] // self.patch_size)
        selected_patch_tokens = []
        final_norm = getattr(
            self._backbone, "norm", getattr(self._backbone, "layernorm", None)
        )
        for layer in self.layers:
            if layer == self.num_hidden_layers:
                tokens = outputs.last_hidden_state
            else:
                tokens = outputs.hidden_states[layer]
                if final_norm is not None:
                    tokens = final_norm(tokens)
            selected_patch_tokens.append(
                extract_patch_tokens(
                    tokens,
                    num_register_tokens=self.num_register_tokens,
                    expected_num_patches=expected_patches,
                )
            )
        return torch.cat(selected_patch_tokens, dim=-1)


# ===========================================================================
# Geometry / Semantic branches
# ===========================================================================
class GeometryBranch(nn.Module):
    """Refine pretrained point features with the old xyz-aware geometry path."""

    def __init__(self, dim=288):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(dim)
        self.xyz_embed = nn.Sequential(
            nn.Conv1d(4, dim, kernel_size=1),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, feat, xyz):
        centered = xyz - xyz.mean(dim=1, keepdim=True)
        scale = centered.norm(dim=-1).amax(dim=1, keepdim=True).clamp_min(1e-6)
        centered = centered / scale.unsqueeze(-1)
        radius = centered.norm(dim=-1, keepdim=True)
        geom = torch.cat([centered, radius], dim=-1).transpose(1, 2).contiguous()
        x = feat + self.xyz_embed(geom)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + feat)



class SemanticBranch(nn.Module):
    """Project point features into the DINO semantic space (trainable)."""

    def __init__(self, in_dim=288, out_dim=768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, feat):
        # feat: (B, in_dim, N) -> (B, N, out_dim)
        return self.mlp(feat.transpose(1, 2))


class FeatureProjector(nn.Module):
    """Project the SemanticBranch output to a normalized DINO-aligned space.

    A small trainable head whose output is aligned (cosine) to the frozen DINO
    patch tokens gathered at each seed point.
    """

    def __init__(self, in_dim=768, out_dim=None):
        super().__init__()
        out_dim = int(out_dim or in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, sem_feat):
        return self.proj(sem_feat)


class FeatureFusion(nn.Module):
    """Fuse the old geometry and semantic branches with a concat MLP."""

    def __init__(self, geom_dim=288, sem_dim=768, out_dim=288):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(geom_dim + sem_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, geom_feat, sem_feat):
        geom_tokens = geom_feat.transpose(1, 2)
        fused = self.fuse(torch.cat([geom_tokens, sem_feat], dim=-1))
        return fused.transpose(1, 2).contiguous()


# ===========================================================================
# Feature-level alignment loss
# ===========================================================================
@torch.no_grad()
def aggregate_multiview_point_features(
    point_features,
    valid,
    patch_idx,
    sample_indices,
    batch_size,
    num_patches,
):
    """Average all visible view features per seed without view-count bias.

    Patch balancing is first computed independently in each camera view. The
    resulting point weights and occupied-patch denominators are then summed
    per sample. With one valid view this is exactly the previous single-view
    objective.
    """
    num_pairs, num_seeds, feature_dim = point_features.shape
    device = point_features.device
    sample_indices = sample_indices.to(device=device, dtype=torch.long)
    mask = valid.to(dtype=point_features.dtype)

    feature_sum = point_features.new_zeros((batch_size, num_seeds, feature_dim))
    feature_sum.index_add_(0, sample_indices, point_features * mask.unsqueeze(-1))
    view_count = point_features.new_zeros((batch_size, num_seeds))
    view_count.index_add_(0, sample_indices, mask)
    aggregated = feature_sum / view_count.clamp_min(1.0).unsqueeze(-1)
    aggregated_valid = view_count > 0

    safe_patch_idx = patch_idx.clamp(0, int(num_patches) - 1)
    patch_counts = mask.new_zeros((num_pairs, int(num_patches)))
    patch_counts.scatter_add_(1, safe_patch_idx, mask)
    point_patch_count = torch.gather(patch_counts, 1, safe_patch_idx)
    pair_point_weight = mask / point_patch_count.clamp_min(1.0)

    point_weight = mask.new_zeros((batch_size, num_seeds))
    point_weight.index_add_(0, sample_indices, pair_point_weight)
    occupied_patch_count = (patch_counts > 0).sum(dim=1).to(mask.dtype)
    sample_denominator = mask.new_zeros(batch_size)
    sample_denominator.index_add_(0, sample_indices, occupied_patch_count)

    return (
        aggregated,
        aggregated_valid,
        point_weight,
        sample_denominator,
        view_count,
    )


class FeatureAlignmentLoss(nn.Module):
    """Cosine alignment with sample-equal and patch-balanced weighting."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        student_feat,
        teacher_feat,
        valid,
        patch_idx=None,
        num_patches=None,
        point_weights=None,
        sample_denominator=None,
    ):
        s = F.normalize(student_feat, p=2, dim=-1)
        t = F.normalize(teacher_feat, p=2, dim=-1)
        cos = (s * t).sum(dim=-1)
        mask = valid.float()

        if point_weights is not None or sample_denominator is not None:
            if point_weights is None or sample_denominator is None:
                raise ValueError(
                    "point_weights and sample_denominator must be provided together"
                )
            weights = point_weights.to(mask.dtype) * mask
            denominator = sample_denominator.to(mask.dtype)
        elif patch_idx is None:
            weights = mask
            denominator = mask.sum(dim=1)
        else:
            num_patches = int(num_patches or DINO_NUM_PATCHES)
            patch_idx = patch_idx.clamp(0, num_patches - 1)
            patch_counts = mask.new_zeros((mask.shape[0], num_patches))
            patch_counts.scatter_add_(1, patch_idx, mask)
            point_patch_count = torch.gather(patch_counts, 1, patch_idx)
            weights = mask / point_patch_count.clamp_min(1.0)
            denominator = (patch_counts > 0).sum(dim=1).to(mask.dtype)

        valid_samples = denominator > 0
        if not bool(valid_samples.any()):
            return student_feat.new_zeros(())
        loss_per_sample = ((1.0 - cos) * weights).sum(dim=1)
        loss_per_sample = loss_per_sample / denominator.clamp_min(1.0)
        return loss_per_sample[valid_samples].mean()


# ===========================================================================
# Top-level pluggable dual-branch module
# ===========================================================================
class GeometrySemanticDualBranch(nn.Module):
    """Old geometry/semantic concat fusion with a frozen DINO teacher.

    The released 3EED point backbone is warm-started as before. Its seed
    features are refined by the old xyz-aware GeometryBranch and concatenated
    with DINO-distilled semantic features inside FeatureFusion. The fused
    output replaces the original seed feature. DINO is training-only.
    """

    def __init__(
        self,
        point_dim=288,
        dino_dim=768,
        dino_model=DINO_MODEL_NAME,
        use_dino=True,
        dino_layers=(6, 9, 12),
        dino_image_width=DINO_IMAGE_SIZE,
        dino_image_height=DINO_IMAGE_SIZE,
        dino_sampling="bilinear",
        dino_visibility="none",
        dino_boundary_margin=0,
        dino_depth_abs_tol=0.3,
        dino_depth_rel_tol=0.03,
        dino_depth_radius=1,
    ):
        super().__init__()
        if dino_sampling not in ("hard", "bilinear"):
            raise ValueError(f"Unsupported DINO sampling mode: {dino_sampling}")
        if dino_visibility not in ("none", "zbuffer"):
            raise ValueError(f"Unsupported DINO visibility mode: {dino_visibility}")

        self.point_dim = point_dim
        self.use_dino = use_dino
        self.image_size = (int(dino_image_height), int(dino_image_width))
        self.num_patches = (
            self.image_size[0] // DINO_PATCH_SIZE
        ) * (self.image_size[1] // DINO_PATCH_SIZE)
        self.sampling = dino_sampling
        self.visibility = dino_visibility
        self.boundary_margin = int(dino_boundary_margin)
        self.depth_abs_tol = float(dino_depth_abs_tol)
        self.depth_rel_tol = float(dino_depth_rel_tol)
        self.depth_radius = int(dino_depth_radius)

        if dino_dim is None:
            raise ValueError("dino_dim is required for the old Fusion architecture")
        self.dino_dim = int(dino_dim)
        self.teacher_dim = self.dino_dim * len(tuple(dino_layers))

        # Preserve the old experiment initialization order so seed 0 gives the
        # same GeometryBranch/SemanticBranch/Projector/Fusion initialization.
        self.geometry_branch = GeometryBranch(point_dim)
        self.semantic_branch = SemanticBranch(point_dim, self.dino_dim)
        self.projector = (
            FeatureProjector(self.dino_dim, self.teacher_dim) if use_dino else None
        )
        self.fusion = FeatureFusion(point_dim, self.dino_dim, point_dim)
        self.align_loss = FeatureAlignmentLoss() if use_dino else None

        if self.use_dino:
            self.dino = FrozenDINOEncoder(
                dino_model,
                self.dino_dim,
                image_height=self.image_size[0],
                image_width=self.image_size[1],
                layers=dino_layers,
            )
            if self.dino.output_dim != self.teacher_dim:
                raise ValueError(
                    f"DINO output dim {self.dino.output_dim} does not match "
                    f"expected {self.teacher_dim}"
                )
        else:
            self.dino = None

    def forward(
        self,
        seed_feat,
        seed_xyz,
        dense_xyz=None,
        image=None,
        extrinsic=None,
        intrinsic=None,
        proj_valid=None,
        image_view_valid=None,
        dataset_id=None,
        training=False,
    ):
        """Run old concat fusion; use RGB/DINO only as a training teacher."""
        geom_feat = self.geometry_branch(seed_feat, seed_xyz)
        sem_feat = self.semantic_branch(seed_feat)
        enhanced_feat = self.fusion(geom_feat, sem_feat)

        zero = seed_feat.new_zeros(())
        if self.projector is not None:
            zero = zero + sum(
                (parameter.sum() * 0.0 for parameter in self.projector.parameters()),
                zero,
            )
        zero_count = seed_feat.new_zeros(())
        empty_stats = {}
        if (not self.use_dino) or self.dino is None or not training:
            return enhanced_feat, zero, zero_count, empty_stats
        if image is None or extrinsic is None or intrinsic is None:
            return enhanced_feat, zero, zero_count, empty_stats

        # Backward compatibility for old single-view batches.
        if image.ndim == 4:
            image = image.unsqueeze(1)
            extrinsic = extrinsic.unsqueeze(1)
            intrinsic = intrinsic.unsqueeze(1)
        if image.ndim != 5 or extrinsic.ndim != 4 or intrinsic.ndim != 4:
            raise ValueError(
                "Expected image/ext/K as (B,V,3,H,W)/(B,V,4,4)/(B,V,3,3)"
            )

        batch_size, num_views = image.shape[:2]
        device = seed_feat.device
        if image_view_valid is None:
            if proj_valid is None:
                image_view_valid = torch.ones(
                    (batch_size, num_views), dtype=torch.bool, device=device
                )
            else:
                image_view_valid = proj_valid.to(device).bool().view(batch_size, 1)
        else:
            image_view_valid = image_view_valid.to(device).bool()
        if image_view_valid.shape != (batch_size, num_views):
            raise ValueError(
                f"image_view_valid has shape {tuple(image_view_valid.shape)}, "
                f"expected {(batch_size, num_views)}"
            )
        if proj_valid is not None:
            image_view_valid = image_view_valid & proj_valid.to(device).bool().view(
                batch_size, 1
            )
        if not bool(image_view_valid.any()):
            return enhanced_feat, zero, zero_count, empty_stats

        pair_indices = torch.nonzero(image_view_valid, as_tuple=False)
        pair_samples = pair_indices[:, 0]
        pair_views = pair_indices[:, 1]
        image_valid = image[pair_samples, pair_views]
        xyz_valid = seed_xyz.index_select(0, pair_samples)
        ext_valid = extrinsic[pair_samples, pair_views]
        int_valid = intrinsic[pair_samples, pair_views]
        dense_valid = (
            dense_xyz.index_select(0, pair_samples)[..., :3]
            if dense_xyz is not None
            else None
        )

        # All valid camera images share one frozen-teacher batch.
        patch_tokens = self.dino(image_valid)
        patch_idx, inside, uv, depth = project_points_to_image(
            xyz_valid,
            ext_valid,
            int_valid,
            img_size=self.image_size,
            patch=DINO_PATCH_SIZE,
            boundary_margin=self.boundary_margin,
            return_uv_depth=True,
        )
        valid = inside
        if self.visibility == "zbuffer":
            if dense_valid is None:
                raise ValueError(
                    "dino_visibility=zbuffer requires the dense input point cloud"
                )
            valid = sparse_zbuffer_visibility(
                uv,
                depth,
                inside,
                dense_valid,
                ext_valid,
                int_valid,
                image_size=self.image_size,
                abs_tolerance=self.depth_abs_tol,
                rel_tolerance=self.depth_rel_tol,
                radius=self.depth_radius,
            )

        if self.sampling == "bilinear":
            point_teacher = bilinear_sample_patch_tokens(
                patch_tokens,
                uv,
                valid,
                image_size=self.image_size,
                patch_size=DINO_PATCH_SIZE,
            )
        else:
            point_teacher = gather_patch_tokens_to_points(
                patch_tokens, patch_idx, valid
            )

        (
            teacher,
            teacher_valid,
            point_weights,
            sample_denominator,
            seed_view_count,
        ) = aggregate_multiview_point_features(
            point_teacher.detach(),
            valid,
            patch_idx,
            pair_samples,
            batch_size,
            self.num_patches,
        )
        student = self.projector(sem_feat)
        align_loss = self.align_loss(
            student,
            teacher,
            teacher_valid,
            point_weights=point_weights,
            sample_denominator=sample_denominator,
        )

        valid_seed_count = teacher_valid.float().sum(dim=1)
        available_view_count = image_view_valid.float().sum(dim=1)
        align_count = valid_seed_count.sum()
        stats = {
            "dino_valid_seed_count": valid_seed_count.mean().detach(),
            "dino_valid_seed_ratio": teacher_valid.float().mean().detach(),
            "dino_zero_projection_ratio": (valid_seed_count == 0).float().mean().detach(),
            "dino_available_view_count": available_view_count.mean().detach(),
            "dino_occupied_view_patch_count": sample_denominator.mean().detach(),
            "dino_multiview_seed_ratio": (
                (seed_view_count >= 2).float().sum()
                / teacher_valid.float().sum().clamp_min(1.0)
            ).detach(),
        }
        if dataset_id is not None:
            dataset_id = dataset_id.to(device).long()
            waymo_mask = dataset_id == 2
            if bool(waymo_mask.any()):
                stats["dino_waymo_view_count"] = available_view_count[
                    waymo_mask
                ].mean().detach()
                stats["dino_waymo_valid_seed_ratio"] = teacher_valid[
                    waymo_mask
                ].float().mean().detach()
                waymo_valid = teacher_valid[waymo_mask]
                stats["dino_waymo_multiview_seed_ratio"] = (
                    (seed_view_count[waymo_mask] >= 2).float().sum()
                    / waymo_valid.float().sum().clamp_min(1.0)
                ).detach()

        return enhanced_feat, align_loss, align_count, stats
