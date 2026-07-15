# ------------------------------------------------------------------------
# 3EED: Ground Everything Everywhere in 3D
# Geometry / Semantic Dual-Branch with a frozen DINO image teacher.
#
# This module is designed to be a *pluggable* component inserted between
# the Point Transformer backbone (Point_Backbone_V2) and the Bi-Encoder.
#
#   Point Cloud -> Point_Backbone_V2 -> seed_features (B,288,1024)
#                                           |
#                              GeometryBranch + SemanticBranch
#                                           |
#                                     FeatureFusion -> (B,288,1024)  (dim preserved)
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


# ===========================================================================
# Point-cloud -> image projection helpers
# ===========================================================================
@torch.no_grad()
def project_points_to_image(xyz, extrinsic, intrinsic, img_size=DINO_IMAGE_SIZE,
                            patch=DINO_PATCH_SIZE, depth_thr=0.1):
    """Project 3D points onto the (resized) image plane and map to patch grid.

    Args:
        xyz:        (B, N, 3) point coordinates in the lidar/world frame
                    that ``extrinsic`` expects.
        extrinsic:  (B, 4, 4) world -> camera transform.
        intrinsic:  (B, 3, 3) camera intrinsic for the *original* image.
        img_size:   the image is assumed to be resized to (img_size, img_size);
                    ``intrinsic`` is rescaled accordingly inside this function.
        patch:      ViT patch size in pixels.
        depth_thr:  points closer than this (in camera z) are dropped.

    Returns:
        patch_idx:  (B, N) long tensor in [0, num_patches-1].
        valid:      (B, N) bool tensor of points that project inside the
                    image and have positive depth.
    """
    B, N, _ = xyz.shape
    dev = xyz.device

    # Rescale intrinsic to the resized image.  Assume the original image has
    # size (W0, H0); we don't know it here, so we rely on the caller passing
    # an intrinsic that is *already* rescaled to img_size (the dataset does
    # this).  We just make sure it is (B,3,3) float on the right device.
    K = intrinsic.to(dev).float()                       # (B,3,3)
    R = extrinsic.to(dev).float()[:, :3, :3]            # (B,3,3)
    t = extrinsic.to(dev).float()[:, :3, 3]             # (B,3)

    # cam = R @ p + t   ->   (B, N, 3)
    cam = torch.einsum("bij,bnj->bni", R, xyz) + t.unsqueeze(1)
    depth = cam[..., 2]                                  # (B,N)

    # uv = K @ cam / depth
    cam_hom = cam                                        # (B,N,3)
    uv = torch.einsum("bij,bnj->bni", K, cam_hom)       # (B,N,3)
    depth_safe = torch.where(depth.abs() < 1e-6, torch.full_like(depth, 1e-6), depth)
    uv = uv / depth_safe.unsqueeze(-1)                   # (B,N,3)
    u = uv[..., 0]
    v = uv[..., 1]

    inside = (u >= 0) & (u < img_size) & (v >= 0) & (v < img_size) & (depth > depth_thr)

    # patch index (row-major: patch = row * grid + col)
    grid = img_size // patch
    col = torch.clamp((u / patch).long(), 0, grid - 1)
    row = torch.clamp((v / patch).long(), 0, grid - 1)
    patch_idx = row * grid + col                         # (B,N) in [0, num_patches-1]

    patch_idx = torch.where(inside, patch_idx, torch.zeros_like(patch_idx))
    return patch_idx, inside


@torch.no_grad()
def gather_patch_tokens_to_points(patch_tokens, patch_idx, valid):
    """Gather per-point DINO patch tokens.

    Args:
        patch_tokens: (B, num_patches, D) DINO patch features (CLS removed).
        patch_idx:    (B, N) long tensor of patch index per point.
        valid:        (B, N) bool tensor.

    Returns:
        point_feat: (B, N, D) gathered features (zero where invalid).
    """
    B, N = patch_idx.shape
    D = patch_tokens.shape[-1]
    gathered = torch.gather(
        patch_tokens, 1, patch_idx.unsqueeze(-1).expand(-1, -1, D)
    )                                                    # (B,N,D)
    gathered = gathered * valid.unsqueeze(-1).float()
    return gathered


# ===========================================================================
# Frozen DINO image encoder (teacher)
# ===========================================================================
class FrozenDINOEncoder(nn.Module):
    """A frozen ViT DINO teacher that maps an RGB image to patch tokens.

    Returns patch tokens of shape (B, num_patches, hidden) with the CLS token
    removed.  The module is always in eval mode and never updates its params.
    """

    def __init__(self, model_name=DINO_MODEL_NAME, hidden_size=768):
        super().__init__()
        self.model_name = model_name
        self.hidden_size = hidden_size
        self._backbone = None
        self._loaded = False
        self._ensure_loaded()

    def _ensure_loaded(self):
        if self._loaded:
            return
        from transformers import ViTModel
        backbone = ViTModel.from_pretrained(
            self.model_name, add_pooling_layer=False
        )
        # Freeze everything.
        for p in backbone.parameters():
            p.requires_grad = False
        self._backbone = backbone
        self._loaded = True
        if backbone.config.hidden_size != self.hidden_size:
            raise ValueError(
                f"DINO hidden size is {backbone.config.hidden_size}, expected {self.hidden_size}"
            )

    def train(self, mode=True):
        # DINO is *always* in eval mode regardless of the parent module's mode.
        super().train(mode)
        if self._backbone is not None:
            self._backbone.eval()
        return self

    def forward(self, image):
        """image: (B, 3, 224, 224) normalized with DINO mean/std."""
        self._ensure_loaded()
        dev = image.device
        self._backbone = self._backbone.to(dev)
        self._backbone.eval()
        with torch.no_grad():
            out = self._backbone(pixel_values=image)
            tokens = out.last_hidden_state  # (B, 1+num_patches, D)
        # drop CLS token -> (B, num_patches, D)
        patch_tokens = tokens[:, 1:, :]
        return patch_tokens


# ===========================================================================
# Geometry / Semantic branches
# ===========================================================================
class GeometryBranch(nn.Module):
    """Refine the point features along the *geometric* axis.

    Two conv1d blocks with residual connection; output dim == input dim so it
    can be fused without changing downstream dims.
    """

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
        # feat: (B, dim, N)  (channel-first, matches 3EED convention)
        # Centered xyz plus radial distance provides explicit position/shape
        # information while keeping this branch lightweight and independent.
        centered = xyz - xyz.mean(dim=1, keepdim=True)
        scale = centered.norm(dim=-1).amax(dim=1, keepdim=True).clamp_min(1e-6)
        centered = centered / scale.unsqueeze(-1)
        radius = centered.norm(dim=-1, keepdim=True)
        geom = torch.cat([centered, radius], dim=-1).transpose(1, 2).contiguous()
        identity = feat
        x = feat + self.xyz_embed(geom)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + identity)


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

    def __init__(self, dim=768):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, sem_feat):
        return self.proj(sem_feat)


class FeatureFusion(nn.Module):
    """Fuse geometry and semantic branches back to the original point dim."""

    def __init__(self, geom_dim=288, sem_dim=768, out_dim=288):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(geom_dim + sem_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, geom_feat, sem_feat):
        # geom_feat: (B, geom_dim, N); sem_feat: (B, N, sem_dim)
        geom_t = geom_feat.transpose(1, 2)            # (B, N, geom_dim)
        cat = torch.cat([geom_t, sem_feat], dim=-1)   # (B, N, geom_dim+sem_dim)
        fused = self.fuse(cat)                        # (B, N, out_dim)
        return fused.transpose(1, 2).contiguous()     # (B, out_dim, N)


# ===========================================================================
# Feature-level alignment loss
# ===========================================================================
class FeatureAlignmentLoss(nn.Module):
    """Cosine-similarity alignment loss masked by valid correspondences."""

    def __init__(self):
        super().__init__()

    def forward(self, student_feat, teacher_feat, valid, patch_idx=None):
        """
        Args:
            student_feat: (B, N, D) trainable projected semantic features.
            teacher_feat: (B, N, D) frozen DINO patch features gathered per point.
            valid:        (B, N) bool mask (proj_valid & point-inside-image).
            patch_idx:    optional (B, N) DINO patch index. When provided,
                          every occupied image patch receives equal weight,
                          regardless of LiDAR point density.
        Returns:
            scalar loss (0 if no valid points).
        """
        s = F.normalize(student_feat, p=2, dim=-1)
        t = F.normalize(teacher_feat, p=2, dim=-1)
        cos = (s * t).sum(dim=-1)                       # (B,N)
        mask = valid.float()
        if patch_idx is None:
            weights = mask
            denominator = mask.sum(dim=1)
        else:
            patch_idx = patch_idx.clamp(0, DINO_NUM_PATCHES - 1)
            patch_counts = mask.new_zeros((mask.shape[0], DINO_NUM_PATCHES))
            patch_counts.scatter_add_(1, patch_idx, mask)
            point_patch_count = torch.gather(patch_counts, 1, patch_idx)
            weights = mask / point_patch_count.clamp_min(1.0)
            denominator = (patch_counts > 0).sum(dim=1).to(mask.dtype)
        valid_samples = denominator > 0
        if not bool(valid_samples.any()):
            return student_feat.new_zeros(())
        loss = (1.0 - cos) * mask
        loss_per_sample = (loss * weights).sum(dim=1) / denominator.clamp_min(1.0)
        return loss_per_sample[valid_samples].mean()


# ===========================================================================
# Top-level pluggable dual-branch module
# ===========================================================================
class GeometrySemanticDualBranch(nn.Module):
    """Geometry/Semantic dual-branch with a pluggable frozen DINO teacher.

    Behavior:
      * GeometryBranch and SemanticBranch always run and produce fused
        features of the same dimension as the input -> downstream is unchanged.
      * The DINO alignment path is **pluggable**: it only runs when the caller
        supplies a valid RGB image AND at least one sample in the batch has
        ``proj_valid=True``.  Otherwise the alignment loss is 0 and DINO is
        never touched (no params, no forward).  This makes the module safe to
        use on samples whose point-cloud->image projection cannot be verified.

    Args:
        point_dim:    backbone feature dim (288 for 3EED).
        dino_dim:     DINO hidden size (768 for ViT-B/16).
        dino_model:   HF model id for the frozen teacher.
        use_dino:     master switch.  If False, DINO is never loaded and the
                      module behaves as a pure geometry+semantic fusion.
    """

    def __init__(self, point_dim=288, dino_dim=768, dino_model=DINO_MODEL_NAME,
                 use_dino=True):
        super().__init__()
        self.point_dim = point_dim
        self.dino_dim = dino_dim
        self.use_dino = use_dino

        self.geometry_branch = GeometryBranch(point_dim)
        self.semantic_branch = SemanticBranch(point_dim, dino_dim)
        self.projector = FeatureProjector(dino_dim) if use_dino else None
        self.fusion = FeatureFusion(point_dim, dino_dim, point_dim)
        self.align_loss = FeatureAlignmentLoss() if use_dino else None

        if self.use_dino:
            self.dino = FrozenDINOEncoder(dino_model, dino_dim)
        else:
            self.dino = None

    def forward(self, seed_feat, seed_xyz, image=None, extrinsic=None,
                intrinsic=None, proj_valid=None, training=False):
        """Run the dual branch.

        Args:
            seed_feat:  (B, point_dim, N) backbone features (channel-first).
            seed_xyz:   (B, N, 3) seed point coords.
            image:      (B, 3, 224, 224) normalized RGB, or None.
            extrinsic:  (B, 4, 4) or None.
            intrinsic:  (B, 3, 3) or None (already rescaled to 224).
            proj_valid: (B,) bool per-sample projection validity, or None.
            training:   whether we are in training mode (controls DINO path).

        Returns:
            fused_feat: (B, point_dim, N) enhanced features (replaces fp2_features).
            align_loss: scalar tensor (0 if DINO path skipped).
            align_count: scalar tensor (#valid points used for alignment).
        """
        geom_feat = self.geometry_branch(seed_feat, seed_xyz)  # (B, P, N)
        sem_feat = self.semantic_branch(seed_feat)             # (B, N, D)
        fused_feat = self.fusion(geom_feat, sem_feat)           # (B, P, N)

        # ----- Pluggable DINO alignment path -------------------------------
        zero = seed_feat.new_zeros(())
        # When DINO is enabled but a whole batch has no valid projection, keep
        # the projector in the autograd graph with a zero gradient. This keeps
        # DDP reduction consistent without find_unused_parameters=True.
        if self.projector is not None:
            zero = zero + sum((p.sum() * 0.0 for p in self.projector.parameters()), zero)
        zero_cnt = seed_feat.new_zeros(())
        if (not self.use_dino) or self.dino is None or not training:
            return fused_feat, zero, zero_cnt
        if image is None or extrinsic is None or intrinsic is None:
            return fused_feat, zero, zero_cnt
        if proj_valid is None or not bool(proj_valid.any()):
            return fused_feat, zero, zero_cnt

        # Encode only samples with verified calibration. This avoids spending
        # teacher compute on invalid samples in a mixed batch.
        proj_valid = proj_valid.to(seed_feat.device).bool()    # (B,)
        valid_idx = torch.nonzero(proj_valid, as_tuple=False).flatten()
        image = image.index_select(0, valid_idx)
        xyz_valid = seed_xyz.index_select(0, valid_idx)
        ext_valid = extrinsic.index_select(0, valid_idx)
        int_valid = intrinsic.index_select(0, valid_idx)
        sem_valid = sem_feat.index_select(0, valid_idx)
        patch_tokens = self.dino(image)

        # Point -> patch correspondence.
        patch_idx, inside = project_points_to_image(
            xyz_valid, ext_valid, int_valid,
            img_size=DINO_IMAGE_SIZE, patch=DINO_PATCH_SIZE,
        )                                                      # (B,N),(B,N)
        point_teacher = gather_patch_tokens_to_points(
            patch_tokens, patch_idx, inside
        )                                                      # (B,N,D)

        # Per-sample validity -> per-point mask.
        valid = inside

        # Student projection into DINO space.
        student = self.projector(sem_valid)                    # (Bv,N,D)
        align_loss = self.align_loss(
            student, point_teacher.detach(), valid, patch_idx=patch_idx
        )
        align_count = valid.float().sum()
        return fused_feat, align_loss, align_count
