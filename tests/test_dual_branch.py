import numpy as np
import torch
from PIL import Image
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.dino_branch import (
    FeatureAlignmentLoss,
    FeatureProjector,
    GeometrySemanticDualBranch,
    project_points_to_image,
)
from src.joint_det_dataset import Joint3DDataset
from utils.transform_waymo import (
    front_view_rotation,
    waymo_front_view_to_opencv_extrinsic,
    waymo_raw_to_opencv_extrinsic,
)


def test_dual_branch_preserves_output_shape_and_gradients():
    module = GeometrySemanticDualBranch(point_dim=16, dino_dim=32, use_dino=False)
    feat = torch.randn(2, 16, 64, requires_grad=True)
    xyz = torch.randn(2, 64, 3)

    fused, loss, count = module(feat, xyz, training=True)

    assert fused.shape == feat.shape
    assert torch.isfinite(fused).all()
    assert loss.item() == 0.0
    assert count.item() == 0.0
    fused.sum().backward()
    assert feat.grad is not None
    assert all(p.grad is not None for p in module.fusion.parameters())


def test_projection_maps_points_to_expected_patch():
    xyz = torch.tensor([[[0.0, 0.0, 2.0], [10.0, 0.0, 1.0]]])
    extrinsic = torch.eye(4).unsqueeze(0)
    intrinsic = torch.tensor([[[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]]])

    patch_idx, valid = project_points_to_image(xyz, extrinsic, intrinsic)

    assert valid.tolist() == [[True, False]]
    assert patch_idx[0, 0].item() == 7 * 14 + 7


def test_alignment_loss_averages_samples_before_batch():
    student = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]],
        requires_grad=True,
    )
    teacher = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]]
    )
    valid = torch.tensor([[True, False], [True, True]])

    loss = FeatureAlignmentLoss()(student, teacher, valid)

    # First sample loss=0, second sample loss=1; batch mean=0.5.
    torch.testing.assert_close(loss, torch.tensor(0.5))
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_alignment_loss_balances_occupied_patches():
    # Three perfectly aligned points occupy patch 0; one orthogonal point
    # occupies patch 1. Patch-balanced loss is therefore (0 + 1) / 2.
    student = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]],
        requires_grad=True,
    )
    teacher = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]
    )
    valid = torch.ones(1, 4, dtype=torch.bool)
    patch_idx = torch.tensor([[0, 0, 0, 1]])

    loss = FeatureAlignmentLoss()(student, teacher, valid, patch_idx=patch_idx)

    torch.testing.assert_close(loss, torch.tensor(0.5))
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_invalid_batch_keeps_projector_in_autograd_graph():
    module = GeometrySemanticDualBranch(point_dim=16, dino_dim=32, use_dino=False)
    # Avoid loading a real teacher: this test exercises the early invalid-batch
    # path that must still mark projector parameters as used for DDP.
    module.use_dino = True
    module.projector = FeatureProjector(32)
    module.align_loss = FeatureAlignmentLoss()
    module.dino = torch.nn.Identity()
    feat = torch.randn(2, 16, 32, requires_grad=True)
    xyz = torch.randn(2, 32, 3)

    fused, loss, _ = module(
        feat,
        xyz,
        image=torch.randn(2, 3, 224, 224),
        extrinsic=torch.eye(4).repeat(2, 1, 1),
        intrinsic=torch.eye(3).repeat(2, 1, 1),
        proj_valid=torch.zeros(2, dtype=torch.bool),
        training=True,
    )
    (fused.sum() + loss).backward()

    assert all(p.grad is not None for p in module.projector.parameters())
    assert all(p.grad.count_nonzero().item() == 0 for p in module.projector.parameters())


def test_drone_extrinsic_accepts_network_shifted_coordinates(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (224, 224), color=(128, 128, 128)).save(image_path)
    intrinsic = np.array(
        [[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    anno = {
        "dataset": "drone",
        "image_path": str(image_path),
        "image_extrinsic": np.eye(4, dtype=np.float32),
        "image_intrinsic": intrinsic,
        "bbox_2d_proj": [100.0, 100.0, 124.0, 124.0],
    }
    dataset = Joint3DDataset.__new__(Joint3DDataset)

    result = dataset._build_dino_inputs(anno, [0.0, 0.0, 10.0, 1.0, 1.0, 1.0, 0.0])
    network_center = torch.tensor([[[0.0, 0.0, 11.8]]])
    patch_idx, valid = project_points_to_image(
        network_center,
        result["image_extrinsic"].unsqueeze(0),
        result["image_intrinsic_224"].unsqueeze(0),
    )

    assert result["proj_valid"].item()
    assert valid.item()
    assert patch_idx.item() == 7 * 14 + 7


def test_waymo_front_view_extrinsic_matches_raw_projection():
    camera_to_vehicle = np.eye(4, dtype=np.float32)
    raw_point = np.array([10.0, -2.0, 1.0, 1.0], dtype=np.float32)
    raw_to_camera = waymo_raw_to_opencv_extrinsic(camera_to_vehicle)
    for view in ("F", "FL", "FR", "SL", "SR"):
        front_point = np.r_[front_view_rotation(view) @ raw_point[:3], 1.0]
        front_to_camera = waymo_front_view_to_opencv_extrinsic(camera_to_vehicle, view)
        np.testing.assert_allclose(
            front_to_camera @ front_point,
            raw_to_camera @ raw_point,
            atol=1e-5,
        )


def test_waymo_teacher_uses_converted_calibration(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (224, 224), color=(128, 128, 128)).save(image_path)
    anno = {
        "dataset": "waymo",
        "scan_id": "sequence/0000_0",
        "image_path": str(image_path),
        "image_extrinsic": np.eye(4, dtype=np.float32),
        "image_intrinsic": np.array(
            [[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "bbox_2d_proj": [100.0, 100.0, 124.0, 124.0],
    }
    dataset = Joint3DDataset.__new__(Joint3DDataset)

    # Raw Waymo x is camera-forward; it becomes OpenCV positive z.
    result = dataset._build_dino_inputs(anno, [10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])

    assert result["proj_valid"].item()
    assert result["image"].count_nonzero().item() > 0


if __name__ == "__main__":
    test_dual_branch_preserves_output_shape_and_gradients()
    test_projection_maps_points_to_expected_patch()
    test_alignment_loss_averages_samples_before_batch()
    test_alignment_loss_balances_occupied_patches()
    test_invalid_batch_keeps_projector_in_autograd_graph()
    test_waymo_front_view_extrinsic_matches_raw_projection()
    with TemporaryDirectory() as directory:
        test_drone_extrinsic_accepts_network_shifted_coordinates(Path(directory))
    with TemporaryDirectory() as directory:
        test_waymo_teacher_uses_converted_calibration(Path(directory))
    print("dual-branch checks passed")
