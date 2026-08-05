import json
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
    aggregate_multiview_point_features,
    bilinear_sample_patch_tokens,
    extract_patch_tokens,
    patch_tokens_to_feature_map,
    project_points_to_image,
    sparse_zbuffer_visibility,
)
from src.joint_det_dataset import Joint3DDataset
from utils.transform_waymo import (
    front_view_rotation,
    waymo_front_view_to_opencv_extrinsic,
    waymo_raw_to_opencv_extrinsic,
)


def test_old_geometry_concat_fusion_has_expected_shape_and_gradients():
    module = GeometrySemanticDualBranch(point_dim=16, dino_dim=32, use_dino=False)
    feat = torch.randn(2, 16, 64, requires_grad=True)
    xyz = torch.randn(2, 64, 3)

    enhanced, loss, count, stats = module(feat, xyz, training=True)

    assert enhanced.shape == feat.shape
    assert torch.isfinite(enhanced).all()
    assert hasattr(module, "geometry_branch")
    assert hasattr(module, "fusion")
    assert not torch.allclose(enhanced, feat)
    assert loss.item() == 0.0
    assert count.item() == 0.0
    assert stats == {}
    enhanced.sum().backward()
    assert feat.grad is not None
    assert all(p.grad is not None for p in module.geometry_branch.parameters())
    assert all(p.grad is not None for p in module.semantic_branch.parameters())
    assert all(p.grad is not None for p in module.fusion.parameters())


def test_patch_tokens_restore_dynamic_spatial_grid():
    tokens = torch.arange(1 * 6 * 4, dtype=torch.float32).view(1, 6, 4)

    feature_map = patch_tokens_to_feature_map(
        tokens, image_size=(32, 48), patch_size=16
    )

    assert feature_map.shape == (1, 4, 2, 3)
    torch.testing.assert_close(feature_map[:, :, 0, 0], tokens[:, 0, :])
    torch.testing.assert_close(feature_map[:, :, 1, 2], tokens[:, 5, :])


def test_multilayer_projector_matches_concatenated_teacher_dimension():
    projector = FeatureProjector(in_dim=32, out_dim=96)
    student = projector(torch.randn(2, 7, 32))
    assert student.shape == (2, 7, 96)


def test_projection_maps_points_to_expected_patch():
    xyz = torch.tensor([[[0.0, 0.0, 2.0], [10.0, 0.0, 1.0]]])
    extrinsic = torch.eye(4).unsqueeze(0)
    intrinsic = torch.tensor([[[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]]])

    patch_idx, valid = project_points_to_image(xyz, extrinsic, intrinsic)

    assert valid.tolist() == [[True, False]]
    assert patch_idx[0, 0].item() == 7 * 14 + 7


def test_rectangular_projection_maps_to_dynamic_patch_grid():
    xyz = torch.tensor([[[0.0, 0.0, 2.0]]])
    extrinsic = torch.eye(4).unsqueeze(0)
    intrinsic = torch.tensor(
        [[[100.0, 0.0, 160.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]]]
    )

    patch_idx, valid = project_points_to_image(
        xyz, extrinsic, intrinsic, img_size=(224, 320)
    )

    assert valid.item()
    assert patch_idx.item() == 7 * 20 + 10


def test_bilinear_sampling_uses_continuous_pixel_coordinates():
    patch_tokens = torch.tensor([[[0.0], [2.0], [4.0], [6.0]]])
    uv = torch.tensor([[[8.0, 8.0], [16.0, 8.0], [16.0, 16.0]]])
    valid = torch.ones(1, 3, dtype=torch.bool)

    sampled = bilinear_sample_patch_tokens(
        patch_tokens, uv, valid, image_size=(32, 32)
    )

    torch.testing.assert_close(
        sampled.squeeze(-1), torch.tensor([[0.0, 1.0, 3.0]])
    )


def test_sparse_zbuffer_rejects_farther_point_at_same_pixel():
    seed_uv = torch.tensor([[[16.0, 16.0], [16.0, 16.0]]])
    seed_depth = torch.tensor([[2.0, 5.0]])
    seed_valid = torch.ones(1, 2, dtype=torch.bool)
    dense_xyz = torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 5.0]]])
    extrinsic = torch.eye(4).unsqueeze(0)
    intrinsic = torch.tensor(
        [[[10.0, 0.0, 16.0], [0.0, 10.0, 16.0], [0.0, 0.0, 1.0]]]
    )

    visible = sparse_zbuffer_visibility(
        seed_uv,
        seed_depth,
        seed_valid,
        dense_xyz,
        extrinsic,
        intrinsic,
        image_size=(32, 32),
        abs_tolerance=0.1,
        rel_tolerance=0.0,
        radius=0,
    )

    assert visible.tolist() == [[True, False]]


def test_letterbox_updates_intrinsic_and_preserves_aspect(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (1280, 800), color=(128, 128, 128)).save(image_path)
    dataset = Joint3DDataset.__new__(Joint3DDataset)
    dataset.dino_image_width = 320
    dataset.dino_image_height = 224
    dataset.dino_keep_aspect = True
    anno = {
        "dataset": "quad",
        "image_path": str(image_path),
        "image_extrinsic": np.eye(4, dtype=np.float32),
        "image_intrinsic": np.array(
            [[1000.0, 0.0, 640.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "bbox_2d_proj": [600.0, 350.0, 680.0, 450.0],
    }

    result = dataset._build_dino_inputs(
        anno, [0.0, 0.0, 10.0, 1.0, 1.0, 1.0, 0.0]
    )

    assert result["image"].shape == (3, 224, 320)
    expected = torch.tensor(
        [[250.0, 0.0, 160.0], [0.0, 250.0, 112.0], [0.0, 0.0, 1.0]]
    )
    torch.testing.assert_close(result["image_intrinsic_dino"], expected)


def test_patch_token_extraction_without_registers():
    tokens = torch.arange(197, dtype=torch.float32).view(1, 197, 1)

    patches = extract_patch_tokens(tokens, num_register_tokens=0)

    assert patches.shape == (1, 196, 1)
    assert patches[0, 0, 0].item() == 1
    assert patches[0, -1, 0].item() == 196


def test_patch_token_extraction_excludes_dinov3_registers():
    tokens = torch.arange(201, dtype=torch.float32).view(1, 201, 1)

    patches = extract_patch_tokens(tokens, num_register_tokens=4)

    assert patches.shape == (1, 196, 1)
    assert patches[0, 0, 0].item() == 5
    assert patches[0, -1, 0].item() == 200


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

    fused, loss, _, _ = module(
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



def test_single_view_aggregation_matches_previous_patch_balanced_loss():
    student = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]], requires_grad=True
    )
    point_teacher = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]
    )
    valid = torch.ones(1, 3, dtype=torch.bool)
    patch_idx = torch.tensor([[0, 0, 1]])
    old_loss = FeatureAlignmentLoss()(
        student, point_teacher, valid, patch_idx=patch_idx, num_patches=2
    )
    teacher, teacher_valid, weights, denominator, _ = (
        aggregate_multiview_point_features(
            point_teacher, valid, patch_idx, torch.tensor([0]), 1, 2
        )
    )
    new_loss = FeatureAlignmentLoss()(
        student,
        teacher,
        teacher_valid,
        point_weights=weights,
        sample_denominator=denominator,
    )
    torch.testing.assert_close(new_loss, old_loss)


def test_multiview_aggregation_averages_each_seed_once():
    point_teacher = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ]
    )
    valid = torch.tensor([[True, True], [True, False]])
    patch_idx = torch.tensor([[0, 1], [1, 0]])
    teacher, teacher_valid, _, denominator, view_count = (
        aggregate_multiview_point_features(
            point_teacher, valid, patch_idx, torch.tensor([0, 0]), 1, 2
        )
    )
    torch.testing.assert_close(
        teacher,
        torch.tensor([[[0.5, 0.5], [0.0, 1.0]]]),
    )
    assert teacher_valid.tolist() == [[True, True]]
    torch.testing.assert_close(view_count, torch.tensor([[2.0, 1.0]]))
    torch.testing.assert_close(denominator, torch.tensor([3.0]))



def test_multiview_training_forward_counts_unique_seeds():
    class FakeDINO(torch.nn.Module):
        def forward(self, image):
            return torch.ones(
                image.shape[0], 196, 32, dtype=image.dtype, device=image.device
            )

    module = GeometrySemanticDualBranch(
        point_dim=16, dino_dim=32, use_dino=False
    )
    module.use_dino = True
    module.dino = FakeDINO()
    module.projector = FeatureProjector(32, 32)
    module.align_loss = FeatureAlignmentLoss()
    feat = torch.randn(2, 16, 4, requires_grad=True)
    xyz = torch.tensor(
        [
            [[0.0, 0.0, 2.0]] * 4,
            [[0.0, 0.0, 2.0]] * 4,
        ]
    )
    image = torch.zeros(2, 3, 3, 224, 224)
    extrinsic = torch.eye(4).repeat(2, 3, 1, 1)
    intrinsic = torch.tensor(
        [[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]]
    ).repeat(2, 3, 1, 1)
    view_valid = torch.tensor(
        [[True, True, False], [True, False, False]]
    )

    enhanced, loss, count, stats = module(
        feat,
        xyz,
        image=image,
        extrinsic=extrinsic,
        intrinsic=intrinsic,
        proj_valid=torch.ones(2, dtype=torch.bool),
        image_view_valid=view_valid,
        dataset_id=torch.tensor([2, 0]),
        training=True,
    )

    assert enhanced.shape == feat.shape
    assert torch.isfinite(loss)
    assert count.item() == 8.0
    torch.testing.assert_close(
        stats["dino_available_view_count"], torch.tensor(1.5)
    )
    torch.testing.assert_close(
        stats["dino_multiview_seed_ratio"], torch.tensor(0.5)
    )
    (enhanced.sum() + loss).backward()
    assert feat.grad is not None


def test_waymo_multiview_loader_uses_current_point_frame(tmp_path):
    sequence_dir = tmp_path / "waymo" / "sequence"
    current_dir = sequence_dir / "0007_1"
    sibling_dir = sequence_dir / "0007_0"
    current_dir.mkdir(parents=True)
    sibling_dir.mkdir(parents=True)
    for frame_dir in (current_dir, sibling_dir):
        Image.new("RGB", (224, 224), color=(128, 128, 128)).save(
            frame_dir / "image.jpg"
        )

    sibling_ext = np.eye(4, dtype=np.float32)
    sibling_ext[0, 3] = 2.0
    intrinsic = np.array(
        [[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    (sibling_dir / "meta_info.json").write_text(
        json.dumps(
            {
                "image_extrinsic": sibling_ext.tolist(),
                "image_intrinsic": intrinsic.tolist(),
            }
        )
    )
    (current_dir / "meta_info.json").write_text("{}")

    current_ext = np.eye(4, dtype=np.float32)
    anno = {
        "dataset": "waymo",
        "scan_id": "sequence/0007_1",
        "meta_path": str(current_dir / "meta_info.json"),
        "image_path": str(current_dir / "image.jpg"),
        "image_extrinsic": current_ext,
        "image_intrinsic": intrinsic,
        "bbox_2d_proj": [0, 0, 0, 0],
    }
    dataset = Joint3DDataset.__new__(Joint3DDataset)
    result = dataset._build_dino_multiview_inputs(
        anno, [10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    )

    assert result["image"].shape == (5, 3, 224, 224)
    assert result["image_view_valid"].tolist() == [True, True, False, False, False]
    expected = waymo_front_view_to_opencv_extrinsic(sibling_ext, "FL")
    torch.testing.assert_close(
        result["image_extrinsic"][0], torch.from_numpy(expected)
    )


if __name__ == "__main__":
    test_old_geometry_concat_fusion_has_expected_shape_and_gradients()
    test_patch_tokens_restore_dynamic_spatial_grid()
    test_multilayer_projector_matches_concatenated_teacher_dimension()
    test_projection_maps_points_to_expected_patch()
    test_rectangular_projection_maps_to_dynamic_patch_grid()
    test_bilinear_sampling_uses_continuous_pixel_coordinates()
    test_sparse_zbuffer_rejects_farther_point_at_same_pixel()
    test_patch_token_extraction_without_registers()
    test_patch_token_extraction_excludes_dinov3_registers()
    test_alignment_loss_averages_samples_before_batch()
    test_alignment_loss_balances_occupied_patches()
    test_single_view_aggregation_matches_previous_patch_balanced_loss()
    test_multiview_aggregation_averages_each_seed_once()
    test_multiview_training_forward_counts_unique_seeds()
    test_invalid_batch_keeps_projector_in_autograd_graph()
    test_waymo_front_view_extrinsic_matches_raw_projection()
    with TemporaryDirectory() as directory:
        test_drone_extrinsic_accepts_network_shifted_coordinates(Path(directory))
    with TemporaryDirectory() as directory:
        test_waymo_teacher_uses_converted_calibration(Path(directory))
        test_waymo_multiview_loader_uses_current_point_frame(Path(directory))
        test_letterbox_updates_intrinsic_and_preserves_aspect(Path(directory))
    print("dual-branch checks passed")
