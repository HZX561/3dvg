#!/bin/bash
# Verify point-cloud -> image projection for the 3EED datasets.
#
# Renders lidar points onto the registered RGB image and saves the overlay to
# vis_debug/, and prints per-dataset proj_valid statistics.  Run this BEFORE
# training with --use_dino_teacher to confirm which datasets have a reliable
# point-cloud->image correspondence. Waymo camera->vehicle calibration and
# camera axes are converted before validation.
#
# Usage:  bash scripts/verify_projection.sh [NUM_SAMPLES_PER_DATASET]

set -e

N=${1:-5}
DATA_ROOT=${DATA_ROOT:-data/3eed}
SPLIT_DIR=${SPLIT_DIR:-data/3eed/splits}
PY=${PYTHON:-/home/kangshuhao/miniconda3/envs/3eed/bin/python}

mkdir -p vis_debug

$PY - "$N" "$DATA_ROOT" "$SPLIT_DIR" <<'PYEOF'
import sys, os, json, glob, numpy as np, cv2
from PIL import Image
from utils.transform_waymo import waymo_raw_to_opencv_extrinsic

N = int(sys.argv[1])
DATA_ROOT = sys.argv[2]
SPLIT_DIR = sys.argv[3]
OUT = "vis_debug"
os.makedirs(OUT, exist_ok=True)

DINO = 224

def load_frame(frame_path, dataset):
    img = os.path.join(frame_path, "image.jpg")
    lid = os.path.join(frame_path, "lidar.npy" if dataset == "waymo" else "lidar.bin")
    meta = os.path.join(frame_path, "meta_info.json")
    with open(meta) as f:
        m = json.load(f)
    img_pil = Image.open(img).convert("RGB")
    W0, H0 = img_pil.size
    arr = np.fromfile(lid, dtype=np.float32).reshape(-1, 4) if lid.endswith(".bin") else np.load(lid)
    xyz = arr[:, :3]
    ext = np.array(m["image_extrinsic"])
    K = np.array(m["image_intrinsic"])
    if K.shape == (3, 4):
        K = K[:3, :3]
    return img_pil, W0, H0, xyz, ext, K, m

def proj_stats(dataset):
    frames = []
    for seq_dir in [dataset]:
        seqs = []
        split_file = os.path.join(SPLIT_DIR, f"{dataset}_train.txt")
        if not os.path.exists(split_file):
            print(f"[skip] no split {split_file}"); return 0, 0
        with open(split_file) as f:
            seqs = [l.rstrip() for l in f]
        for sq in seqs[:5]:
            base = os.path.join(DATA_ROOT, dataset, sq)
            if not os.path.isdir(base):
                continue
            frames += [os.path.join(dataset, sq, d) for d in os.listdir(base) if os.path.isdir(os.path.join(DATA_ROOT, dataset, sq, d))][:2]
    ok = 0
    tot = 0
    for i, fr in enumerate(frames[:N]):
        fp = os.path.join(DATA_ROOT, fr)
        try:
            img, W0, H0, xyz, ext, K, m = load_frame(fp, dataset)
        except Exception as e:
            print(f"  err {fr}: {e}"); continue
        tot += 1
        if dataset == "waymo":
            ext = waymo_raw_to_opencv_extrinsic(ext)
        gi = m["ground_info"][0]
        b2 = np.array(gi.get("bbox_2d_proj", [0,0,0,0]))
        # bbox center check
        c = np.array(gi["bbox_3d"][:3])
        cam = ext[:3,:3] @ c + ext[:3,3]
        if cam[2] > 0.1:
            uv = K @ cam; uv = uv[:2]/cam[2]
            center_ok = bool(b2[0] <= uv[0] <= b2[2] and b2[1] <= uv[1] <= b2[3])
        else:
            center_ok = False
        # render lidar
        cam_all = (ext[:3,:3] @ xyz.T).T + ext[:3,3]
        depth = cam_all[:,2]
        uv_all = (K @ cam_all.T).T
        d_safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        uv_all = uv_all[:,:2] / d_safe[:,None]
        inimg = (uv_all[:,0]>=0)&(uv_all[:,0]<W0)&(uv_all[:,1]>=0)&(uv_all[:,1]<H0)&(depth>0.1)
        canvas = np.array(img_pil) if False else np.array(img)
        for p in uv_all[inimg].astype(int):
            if 0 <= p[0] < W0 and 0 <= p[1] < H0:
                cv2.circle(canvas, (int(p[0]), int(p[1])), 1, (0,255,0), -1)
        cv2.rectangle(canvas, (int(b2[0]),int(b2[1])), (int(b2[2]),int(b2[3])), (0,0,255), 3)
        cv2.imwrite(f"{OUT}/{dataset}_{i}.jpg", canvas[:,:,::-1])
        ok += int(center_ok)
        print(f"  {dataset} {fr}: center_ok={center_ok}, lidar_in_img={int(inimg.sum())}/{len(xyz)}")
    return ok, tot

print("="*60)
for ds in ("quad", "drone", "waymo"):
    print(f"\n[{ds}]")
    ok, tot = proj_stats(ds)
    print(f"  -> proj_valid: {ok}/{tot}")
PYEOF
echo "Done. See vis_debug/ for overlays."
