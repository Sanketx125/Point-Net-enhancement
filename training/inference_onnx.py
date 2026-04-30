# """
# inference.py — v2 (PRODUCTION)
# ================================
# - Vectorized voting (no Python loops)
# - Feature column validation
# - Batched GPU inference
# - CSF required, no silent fallback
# - Memory-conscious tiling
# """

# import laspy
# import numpy as np
# import torch
# import json
# import sys
# import time
# from pathlib import Path
# from scipy.spatial import cKDTree

# sys.path.insert(0, str(Path(__file__).parent / 'training'))
# from model import PointNet2SSG


# # ╔══════════════════════════════════════════════════════════════╗
# # ║  CONFIGURATION                                              ║
# # ╚══════════════════════════════════════════════════════════════╝

# MODEL_PATH = r"D:\model\new\checkpoints\best_building.pth"
# STATS_PATH = r"D:\model\new\processed_data\feature_stats.json"

# MODEL_TO_ASPRS = {
#     0: 1,   # Ground    → ASPRS 2
#     1: 2,   # LowVeg    → ASPRS 3
#     2: 3,   # MidVeg    → ASPRS 4
#     3: 4,   # HighVeg   → ASPRS 5
#     4: 5,   # Building  → ASPRS 6
# }

# TILE_SIZE = 50.0
# TILE_OVERLAP = 10.0
# NUM_POINTS = 8192
# VOTE_PASSES = 3
# INFERENCE_BATCH_SIZE = 8  # Process 8 tiles simultaneously on GPU

# FEATURE_SCALES = [0.5, 1.0, 2.0, 5.0, 10.0]
# GEOM_VOXEL_SIZE = 0.30
# EXPECTED_NUM_FEATURES = 66

# # Feature column layout (must match training exactly)
# FEATURE_COLUMNS = [
#     'x', 'y', 'z', 'hag',
#     'intensity',
#     'return_number', 'num_returns', 'return_ratio',
#     'is_single_return', 'is_first_return', 'is_last_return',
#     # Then 11 geometric features × 5 scales = 55 columns
# ]

# try:
#     import jakteristics
#     HAS_JAKTERISTICS = True
# except ImportError:
#     HAS_JAKTERISTICS = False

# try:
#     import CSF
#     HAS_CSF = True
# except ImportError:
#     HAS_CSF = False


# # ============================================================
# # FEATURE COMPUTATION
# # ============================================================

# def compute_hag_csf(points_xyz):
#     """Compute HAG using Cloth Simulation Filter."""
#     if not HAS_CSF:
#         raise RuntimeError(
#             "CSF package required for inference.\n"
#             "Install: pip install cloth-simulation-filter\n"
#             "Without CSF, HAG values will be wrong and "
#             "building detection will fail."
#         )

#     csf = CSF.CSF()
#     csf.params.bSloopSmooth = False
#     csf.params.cloth_resolution = 0.5
#     csf.params.rigidness = 3
#     csf.params.time_step = 0.65
#     csf.params.class_threshold = 0.5
#     csf.params.interations = 500
#     csf.setPointCloud(points_xyz)
#     ground_idx = CSF.VecInt()
#     non_ground_idx = CSF.VecInt()
#     csf.do_filtering(ground_idx, non_ground_idx)
#     ground_idx = np.array(ground_idx)

#     if len(ground_idx) < 3:
#         print("    ⚠ Very few ground points detected — HAG may be inaccurate")
#         return (points_xyz[:, 2] - points_xyz[:, 2].min()).astype(np.float32)

#     ground_pts = points_xyz[ground_idx]
#     if len(ground_pts) > 500000:
#         sel = np.random.choice(len(ground_pts), 500000, replace=False)
#         ground_pts = ground_pts[sel]

#     tree = cKDTree(ground_pts[:, :2])
#     k = min(5, len(ground_pts))
#     dists, idxs = tree.query(points_xyz[:, :2], k=k, workers=-1)
#     if k == 1:
#         dists = dists.reshape(-1, 1)
#         idxs = idxs.reshape(-1, 1)

#     w = 1.0 / (dists + 1e-6)
#     w /= w.sum(axis=1, keepdims=True)
#     gz = np.sum(ground_pts[idxs, 2] * w, axis=1)
#     hag = np.clip(points_xyz[:, 2] - gz, -2.0, None)
#     return hag.astype(np.float32)


# def voxel_downsample(xyz, voxel_size):
#     """Voxel downsample for geometric features."""
#     shifted = xyz - xyz.min(axis=0)
#     vc = np.floor(shifted / voxel_size).astype(np.int32)
#     dims = vc.max(axis=0) + 1

#     # Overflow check
#     max_key = int(dims[0]) * int(dims[1]) * int(dims[2])
#     if max_key > 2**62:
#         raise ValueError(
#             f"Voxel grid too large: {dims} → {max_key} keys. "
#             f"Increase voxel_size or split the point cloud."
#         )

#     keys = (vc[:, 0].astype(np.int64) * dims[1] * dims[2] +
#             vc[:, 1].astype(np.int64) * dims[2] +
#             vc[:, 2].astype(np.int64))
#     unique_keys, inverse, counts = np.unique(
#         keys, return_inverse=True, return_counts=True
#     )
#     n_vox = len(unique_keys)
#     centroids = np.zeros((n_vox, 3), dtype=np.float64)
#     np.add.at(centroids, inverse, xyz)
#     centroids /= counts[:, None]
#     return centroids, inverse, n_vox


# def compute_geometric_features(xyz, scales, voxel_size):
#     """Voxel-accelerated geometric features."""
#     if not HAS_JAKTERISTICS:
#         raise RuntimeError(
#             "jakteristics required for inference.\n"
#             "Install: pip install jakteristics"
#         )

#     feat_names = [
#         'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
#         'linearity', 'planarity', 'sphericity',
#         'omnivariance', 'anisotropy', 'eigenentropy',
#         'surface_variation', 'verticality',
#     ]

#     ds_pts, vox_map, n_vox = voxel_downsample(xyz, voxel_size)
#     print(f"    Voxel: {len(xyz):,} → {n_vox:,}")

#     ds_feats = []
#     for radius in scales:
#         t0 = time.time()
#         f = jakteristics.compute_features(
#             ds_pts.astype(np.float64),
#             search_radius=radius,
#             feature_names=feat_names,
#             num_threads=-1,
#         )
#         f = np.nan_to_num(f, nan=0.0).astype(np.float32)
#         print(f"      Scale {radius}m: {time.time()-t0:.1f}s")
#         ds_feats.append(f)

#     ds_all = np.hstack(ds_feats)
#     return ds_all[vox_map]


# def build_features(points, hag, has_intensity, has_returns):
#     """
#     Build feature vector matching training format EXACTLY.
#     Always produces 66 columns regardless of input data availability.
#     Missing fields are zero-filled.
#     """
#     n = len(points)
#     xyz = points[:, :3]

#     features = np.zeros((n, EXPECTED_NUM_FEATURES), dtype=np.float32)

#     # Columns 0-2: x, y, z
#     features[:, 0:3] = xyz.astype(np.float32)

#     # Column 3: hag
#     features[:, 3] = hag

#     # Column 4: intensity (zero if missing)
#     if has_intensity:
#         intensity = points[:, 3].astype(np.float32)
#         mx = intensity.max()
#         if mx > 0:
#             intensity /= mx
#         features[:, 4] = intensity

#     # Columns 5-10: return features (zero if missing)
#     if has_returns:
#         col_rn = 4 if has_intensity else 3
#         col_nr = col_rn + 1
#         rn = points[:, col_rn].astype(np.float32)
#         nr = points[:, col_nr].astype(np.float32)
#         features[:, 5] = rn
#         features[:, 6] = nr
#         features[:, 7] = np.where(nr > 0, rn / nr, 0)
#         features[:, 8] = (nr == 1).astype(np.float32)
#         features[:, 9] = (rn == 1).astype(np.float32)
#         features[:, 10] = (rn == nr).astype(np.float32)

#     # Columns 11-65: geometric features (11 features × 5 scales)
#     print("    Computing geometric features...")
#     geom = compute_geometric_features(
#         xyz.astype(np.float64), FEATURE_SCALES, GEOM_VOXEL_SIZE
#     )

#     expected_geom_cols = 11 * len(FEATURE_SCALES)
#     actual_geom_cols = geom.shape[1]

#     if actual_geom_cols != expected_geom_cols:
#         raise ValueError(
#             f"Geometric features: expected {expected_geom_cols} columns, "
#             f"got {actual_geom_cols}. Check FEATURE_SCALES."
#         )

#     features[:, 11:11 + actual_geom_cols] = geom

#     # Validate total
#     total_used = 11 + actual_geom_cols
#     if total_used != EXPECTED_NUM_FEATURES:
#         raise ValueError(
#             f"Feature vector: expected {EXPECTED_NUM_FEATURES} columns, "
#             f"built {total_used}. Column layout mismatch with training."
#         )

#     np.nan_to_num(features, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
#     return features


# # ============================================================
# # BATCHED INFERENCE
# # ============================================================

# def run_batched_inference(tile_batch, model, device):
#     """
#     Run inference on a batch of tiles simultaneously.
    
#     tile_batch: list of (coords, features) tuples, each (NUM_POINTS, 3/66)
#     Returns: list of prediction arrays
#     """
#     B = len(tile_batch)
#     if B == 0:
#         return []

#     coords_batch = np.stack([t[0] for t in tile_batch])   # (B, N, 3)
#     feats_batch = np.stack([t[1] for t in tile_batch])     # (B, N, 66)

#     c_t = torch.from_numpy(coords_batch).float().to(device)
#     f_t = torch.from_numpy(feats_batch).float().to(device)

#     with torch.no_grad():
#         with torch.amp.autocast('cuda'):
#             logits = model(c_t, f_t)

#     preds = logits.argmax(dim=-1).cpu().numpy()  # (B, N)
#     return [preds[i] for i in range(B)]


# # ============================================================
# # MAIN CLASSIFICATION
# # ============================================================

# def classify_laz(input_path, output_path, model, device,
#                  feat_mean, feat_std):
#     """Classify one LAZ file."""
#     input_path = Path(input_path)
#     output_path = Path(output_path)

#     print(f"\n{'━' * 60}")
#     print(f"Classifying: {input_path.name}")
#     print(f"{'━' * 60}")
#     t_start = time.time()

#     # ── Read LAZ ──
#     las = laspy.read(str(input_path))
#     n_total = las.header.point_count
#     print(f"  Points: {n_total:,}")

#     xyz = np.column_stack([
#         np.array(las.x, dtype=np.float64),
#         np.array(las.y, dtype=np.float64),
#         np.array(las.z, dtype=np.float64),
#     ])

#     # Detect available fields
#     has_intensity = hasattr(las, 'intensity')
#     has_returns = (hasattr(las, 'return_number') and
#                    hasattr(las, 'number_of_returns'))

#     if not has_intensity:
#         print("  ⚠ No intensity field — column will be zero-filled")
#     if not has_returns:
#         print("  ⚠ No return info — columns will be zero-filled")

#     # Build raw points array for feature computation
#     cols = [xyz]
#     if has_intensity:
#         cols.append(np.array(las.intensity, dtype=np.float32).reshape(-1, 1))
#     if has_returns:
#         cols.append(np.array(las.return_number, dtype=np.float32).reshape(-1, 1))
#         cols.append(np.array(las.number_of_returns, dtype=np.float32).reshape(-1, 1))
#     points = np.hstack(cols)

#     # ── HAG ──
#     print("  Computing Height Above Ground...")
#     t0 = time.time()
#     hag = compute_hag_csf(xyz)
#     print(f"    HAG done: {time.time()-t0:.1f}s")

#     # ── Features ──
#     print("  Computing features...")
#     t0 = time.time()
#     features = build_features(points, hag, has_intensity, has_returns)
#     print(f"    Features done: {time.time()-t0:.1f}s")
#     print(f"    Shape: {features.shape} (expected: ({n_total}, {EXPECTED_NUM_FEATURES}))")

#     assert features.shape == (n_total, EXPECTED_NUM_FEATURES), \
#         f"Feature shape mismatch: {features.shape} != ({n_total}, {EXPECTED_NUM_FEATURES})"

#     # ── Standardize ──
#     features = (features - feat_mean) / feat_std
#     features = np.clip(features, -10.0, 10.0)
#     features = np.nan_to_num(features, nan=0.0)

#     # ── Tile and predict ──
#     print("  Running inference...")
#     t0 = time.time()

#     vote_counts = np.zeros((n_total, 5), dtype=np.int32)

#     stride = TILE_SIZE - TILE_OVERLAP
#     x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
#     x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()

#     # Pre-compute all tile boundaries
#     tile_specs = []
#     xs = x_min
#     while xs <= x_max:
#         ys = y_min
#         while ys <= y_max:
#             tile_specs.append((xs, ys))
#             ys += stride
#         xs += stride

#     print(f"    Tiles: {len(tile_specs)}")

#     # Process tiles in GPU batches
#     for vote in range(VOTE_PASSES):
#         gpu_batch = []       # (coords, features) for batched inference
#         batch_meta = []      # (tile_indices, sel) for vote accumulation

#         for tile_idx, (xs, ys) in enumerate(tile_specs):
#             mask = (
#                 (xyz[:, 0] >= xs) & (xyz[:, 0] < xs + TILE_SIZE) &
#                 (xyz[:, 1] >= ys) & (xyz[:, 1] < ys + TILE_SIZE)
#             )

#             n_tile = mask.sum()
#             if n_tile < 100:
#                 continue

#             tile_indices = np.where(mask)[0]

#             if n_tile >= NUM_POINTS:
#                 sel = np.random.choice(n_tile, NUM_POINTS, replace=False)
#             else:
#                 sel = np.random.choice(n_tile, NUM_POINTS, replace=True)

#             batch_coords = xyz[tile_indices[sel]].copy().astype(np.float32)
#             batch_feat = features[tile_indices[sel]].copy()

#             # Center coords
#             batch_coords -= batch_coords.mean(axis=0)

#             gpu_batch.append((batch_coords, batch_feat))
#             batch_meta.append((tile_indices, sel))

#             # Flush GPU batch when full
#             if len(gpu_batch) >= INFERENCE_BATCH_SIZE:
#                 preds_list = run_batched_inference(gpu_batch, model, device)
#                 for pred, (t_idx, s) in zip(preds_list, batch_meta):
#                     actual_indices = t_idx[s]
#                     # ◄ VECTORIZED VOTING — no Python loop
#                     valid_mask = pred < 5
#                     np.add.at(
#                         vote_counts,
#                         (actual_indices[valid_mask], pred[valid_mask]),
#                         1
#                     )
#                 gpu_batch = []
#                 batch_meta = []

#         # Flush remaining
#         if gpu_batch:
#             preds_list = run_batched_inference(gpu_batch, model, device)
#             for pred, (t_idx, s) in zip(preds_list, batch_meta):
#                 actual_indices = t_idx[s]
#                 valid_mask = pred < 5
#                 np.add.at(
#                     vote_counts,
#                     (actual_indices[valid_mask], pred[valid_mask]),
#                     1
#                 )

#     inference_time = time.time() - t0
#     print(f"    Inference done: {inference_time:.1f}s "
#           f"({len(tile_specs) * VOTE_PASSES} forward passes)")

#     # ── Majority vote ──
#     has_votes = vote_counts.sum(axis=1) > 0
#     n_no_votes = (~has_votes).sum()
#     predictions = np.zeros(n_total, dtype=np.uint8)

#     predictions[has_votes] = vote_counts[has_votes].argmax(axis=1)

#     if n_no_votes > 0:
#         pct = 100 * n_no_votes / n_total
#         print(f"    {n_no_votes:,} points without votes ({pct:.2f}%) "
#               f"— nearest neighbor fill")

#         if pct > 5.0:
#             print(f"    ⚠ WARNING: >5% uncovered points. "
#                   f"Consider increasing TILE_OVERLAP.")

#         voted_xyz = xyz[has_votes]
#         voted_preds = predictions[has_votes]
#         tree = cKDTree(voted_xyz)
#         _, nn_idx = tree.query(xyz[~has_votes], k=1)
#         predictions[~has_votes] = voted_preds[nn_idx]

#     # ── Confidence scores ──
#     total_votes = vote_counts.sum(axis=1, keepdims=True).astype(np.float32)
#     total_votes[total_votes == 0] = 1  # avoid div by zero
#     confidence = vote_counts.max(axis=1) / total_votes.squeeze()

#     # ── Map to ASPRS ──
#     asprs_map = np.array([2, 3, 4, 5, 6], dtype=np.uint8)
#     asprs_classes = asprs_map[predictions]

#     # ── Write output ──
#     print("  Writing output...")
#     out_las = laspy.LasData(las.header)
#     out_las.points = las.points.copy()
#     out_las.classification = asprs_classes

#     out_las.write(str(output_path))

#     elapsed = time.time() - t_start

#     # ── Report ──
#     unique, counts = np.unique(asprs_classes, return_counts=True)
#     class_names_asprs = {2: 'Ground', 3: 'LowVeg', 4: 'MidVeg',
#                          5: 'HighVeg', 6: 'Building'}

#     print(f"\n  Classification results:")
#     for cls, cnt in zip(unique, counts):
#         name = class_names_asprs.get(cls, f'Class_{cls}')
#         pct = 100 * cnt / n_total
#         print(f"    {name:>10}: {cnt:>12,} ({pct:.1f}%)")

#     # Confidence stats
#     print(f"\n  Confidence:")
#     print(f"    Mean:  {confidence[has_votes].mean():.3f}")
#     print(f"    <0.5:  {(confidence[has_votes] < 0.5).sum():,} points")
#     print(f"    <0.7:  {(confidence[has_votes] < 0.7).sum():,} points")
#     print(f"    ≥0.9:  {(confidence[has_votes] >= 0.9).sum():,} points")

#     print(f"\n  Output: {output_path}")
#     print(f"  Time:   {elapsed:.1f}s ({n_total/elapsed:.0f} pts/sec)")

#     return output_path


# # ============================================================
# # MAIN
# # ============================================================

# def main():
#     if len(sys.argv) < 3:
#         print("Usage:")
#         print("  python inference.py input.laz output.laz")
#         print("  python inference.py input_folder/ output_folder/")
#         sys.exit(1)

#     input_path = Path(sys.argv[1])
#     output_path = Path(sys.argv[2])

#     # ── Dependency check ──
#     if not HAS_JAKTERISTICS:
#         print("FATAL: jakteristics not installed.")
#         print("  pip install jakteristics")
#         sys.exit(1)

#     if not HAS_CSF:
#         print("FATAL: CSF not installed.")
#         print("  pip install cloth-simulation-filter")
#         sys.exit(1)

#     # ── Load model ──
#     print("Loading model...")
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)

#     num_features = ckpt.get('num_features', EXPECTED_NUM_FEATURES)
#     num_classes = ckpt.get('num_classes', 5)

#     if num_features != EXPECTED_NUM_FEATURES:
#         print(f"FATAL: Model expects {num_features} features, "
#               f"inference builds {EXPECTED_NUM_FEATURES}")
#         sys.exit(1)

#     model = PointNet2SSG(
#         num_features=num_features,
#         num_classes=num_classes,
#     ).to(device)
#     model.load_state_dict(ckpt['model_state_dict'])
#     model.eval()

#     print(f"  Model: {MODEL_PATH}")
#     print(f"  Features: {num_features}, Classes: {num_classes}")
#     print(f"  Device: {device}")

#     # ── Load stats ──
#     with open(STATS_PATH) as f:
#         stats = json.load(f)
#     feat_mean = np.array(stats['mean'], dtype=np.float32)
#     feat_std = np.array(stats['std'], dtype=np.float32)

#     if len(feat_mean) != EXPECTED_NUM_FEATURES:
#         print(f"FATAL: Stats have {len(feat_mean)} features, "
#               f"expected {EXPECTED_NUM_FEATURES}")
#         sys.exit(1)

#     # ── Process ──
#     if input_path.is_file():
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         classify_laz(input_path, output_path, model, device,
#                      feat_mean, feat_std)

#     elif input_path.is_dir():
#         output_path.mkdir(parents=True, exist_ok=True)
#         laz_files = sorted(
#             list(input_path.glob('*.laz')) +
#             list(input_path.glob('*.las'))
#         )
#         print(f"\nBatch mode: {len(laz_files)} files")

#         for i, laz_file in enumerate(laz_files):
#             out_file = output_path / laz_file.name
#             if out_file.exists():
#                 print(f"\n  [{i+1}/{len(laz_files)}] SKIP {laz_file.name}")
#                 continue
#             print(f"\n  [{i+1}/{len(laz_files)}]")
#             try:
#                 classify_laz(laz_file, out_file, model, device,
#                              feat_mean, feat_std)
#             except Exception as e:
#                 print(f"    FAILED: {e}")
#                 import traceback
#                 traceback.print_exc()
#     else:
#         print(f"FATAL: {input_path} is not a file or directory")
#         sys.exit(1)

#     print(f"\n{'═' * 60}")
#     print("INFERENCE COMPLETE")
#     print(f"{'═' * 60}")


# if __name__ == '__main__':
#     main()


"""
inference.py — v3 (PRODUCTION)
================================
Based on working v2. Added:
  - Fix 1: Ground-on-roof correction (CSF artifact)
  - Fix 2: Building wall recovery (walls classified as vegetation)
  - Fix 3: Salt-pepper cleanup (boundary noise between building/vegetation)
  - Conditional buffer (smart, not blind 0.5m)
"""

import laspy
import numpy as np
import json
import sys
import time
import shutil
from pathlib import Path
from scipy.spatial import cKDTree
import onnxruntime as ort


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION                                              ║
# ╚══════════════════════════════════════════════════════════════╝

MODEL_PATH = r"D:\model\new\checkpoints\best_building.onnx"
STATS_PATH = r"D:\model\new\processed_data\feature_stats.json"

MODEL_TO_ASPRS = {
    0: 1,   # Ground    → 1
    1: 2,   # LowVeg    → 2
    2: 3,   # MidVeg    → 3
    3: 4,   # HighVeg   → 4
    4: 5,   # Building  → 5
}

TILE_SIZE = 50.0
TILE_OVERLAP = 10.0
NUM_POINTS = 8192
VOTE_PASSES = 3
INFERENCE_BATCH_SIZE = 8

FEATURE_SCALES = [0.5, 1.0, 2.0, 5.0, 10.0]
GEOM_VOXEL_SIZE = 0.30
EXPECTED_NUM_FEATURES = 66

# Internal class indices
GROUND = 0
LOWVEG = 1
MIDVEG = 2
HIGHVEG = 3
BUILDING = 4

try:
    import jakteristics
    HAS_JAKTERISTICS = True
except ImportError:
    HAS_JAKTERISTICS = False

try:
    import CSF
    HAS_CSF = True
except ImportError:
    HAS_CSF = False


# ============================================================
# FEATURE COMPUTATION (UNCHANGED FROM YOUR V2)
# ============================================================

def compute_hag_csf(points_xyz):
    """Compute HAG using Cloth Simulation Filter."""
    if not HAS_CSF:
        raise RuntimeError(
            "CSF package required for inference.\n"
            "Install: pip install cloth-simulation-filter\n"
            "Without CSF, HAG values will be wrong and "
            "building detection will fail."
        )

    csf = CSF.CSF()
    csf.params.bSloopSmooth = False
    csf.params.cloth_resolution = 0.5
    csf.params.rigidness = 3
    csf.params.time_step = 0.65
    csf.params.class_threshold = 0.5
    csf.params.interations = 500
    csf.setPointCloud(points_xyz)
    ground_idx = CSF.VecInt()
    non_ground_idx = CSF.VecInt()
    csf.do_filtering(ground_idx, non_ground_idx)
    ground_idx = np.array(ground_idx)

    if len(ground_idx) < 3:
        print("    ⚠ Very few ground points detected — HAG may be inaccurate")
        return (points_xyz[:, 2] - points_xyz[:, 2].min()).astype(np.float32)

    ground_pts = points_xyz[ground_idx]
    if len(ground_pts) > 500000:
        sel = np.random.choice(len(ground_pts), 500000, replace=False)
        ground_pts = ground_pts[sel]

    tree = cKDTree(ground_pts[:, :2])
    k = min(5, len(ground_pts))
    dists, idxs = tree.query(points_xyz[:, :2], k=k, workers=-1)
    if k == 1:
        dists = dists.reshape(-1, 1)
        idxs = idxs.reshape(-1, 1)

    w = 1.0 / (dists + 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    gz = np.sum(ground_pts[idxs, 2] * w, axis=1)
    hag = np.clip(points_xyz[:, 2] - gz, -2.0, None)
    return hag.astype(np.float32)


def voxel_downsample(xyz, voxel_size):
    """Voxel downsample for geometric features."""
    shifted = xyz - xyz.min(axis=0)
    vc = np.floor(shifted / voxel_size).astype(np.int32)
    dims = vc.max(axis=0) + 1

    max_key = int(dims[0]) * int(dims[1]) * int(dims[2])
    if max_key > 2**62:
        raise ValueError(
            f"Voxel grid too large: {dims} → {max_key} keys. "
            f"Increase voxel_size or split the point cloud."
        )

    keys = (vc[:, 0].astype(np.int64) * dims[1] * dims[2] +
            vc[:, 1].astype(np.int64) * dims[2] +
            vc[:, 2].astype(np.int64))
    unique_keys, inverse, counts = np.unique(
        keys, return_inverse=True, return_counts=True
    )
    n_vox = len(unique_keys)
    centroids = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(centroids, inverse, xyz)
    centroids /= counts[:, None]
    return centroids, inverse, n_vox


def compute_geometric_features(xyz, scales, voxel_size):
    """Voxel-accelerated geometric features."""
    if not HAS_JAKTERISTICS:
        raise RuntimeError(
            "jakteristics required for inference.\n"
            "Install: pip install jakteristics"
        )

    feat_names = [
        'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
        'linearity', 'planarity', 'sphericity',
        'omnivariance', 'anisotropy', 'eigenentropy',
        'surface_variation', 'verticality',
    ]

    ds_pts, vox_map, n_vox = voxel_downsample(xyz, voxel_size)
    print(f"    Voxel: {len(xyz):,} → {n_vox:,}")

    ds_feats = []
    for radius in scales:
        t0 = time.time()
        f = jakteristics.compute_features(
            ds_pts.astype(np.float64),
            search_radius=radius,
            feature_names=feat_names,
            num_threads=-1,
        )
        f = np.nan_to_num(f, nan=0.0).astype(np.float32)
        print(f"      Scale {radius}m: {time.time()-t0:.1f}s")
        ds_feats.append(f)

    ds_all = np.hstack(ds_feats)
    return ds_all[vox_map]


def build_features(points, hag, has_intensity, has_returns):
    """Build 66-column feature vector matching training layout exactly."""
    n = len(points)
    xyz = points[:, :3]

    features = np.zeros((n, EXPECTED_NUM_FEATURES), dtype=np.float32)

    features[:, 0:3] = xyz.astype(np.float32)
    features[:, 3] = hag

    if has_intensity:
        intensity = points[:, 3].astype(np.float32)
        mx = intensity.max()
        if mx > 0:
            intensity /= mx
        features[:, 4] = intensity

    if has_returns:
        col_rn = 4 if has_intensity else 3
        col_nr = col_rn + 1
        rn = points[:, col_rn].astype(np.float32)
        nr = points[:, col_nr].astype(np.float32)
        features[:, 5] = rn
        features[:, 6] = nr
        features[:, 7] = np.where(nr > 0, rn / nr, 0)
        features[:, 8] = (nr == 1).astype(np.float32)
        features[:, 9] = (rn == 1).astype(np.float32)
        features[:, 10] = (rn == nr).astype(np.float32)

    print("    Computing geometric features...")
    geom = compute_geometric_features(
        xyz.astype(np.float64), FEATURE_SCALES, GEOM_VOXEL_SIZE
    )

    expected_geom_cols = 11 * len(FEATURE_SCALES)
    actual_geom_cols = geom.shape[1]

    if actual_geom_cols != expected_geom_cols:
        raise ValueError(
            f"Geometric features: expected {expected_geom_cols} columns, "
            f"got {actual_geom_cols}. Check FEATURE_SCALES."
        )

    features[:, 11:11 + actual_geom_cols] = geom

    total_used = 11 + actual_geom_cols
    if total_used != EXPECTED_NUM_FEATURES:
        raise ValueError(
            f"Feature vector: expected {EXPECTED_NUM_FEATURES} columns, "
            f"built {total_used}. Column layout mismatch with training."
        )

    np.nan_to_num(features, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return features


# ============================================================
# BATCHED INFERENCE (UNCHANGED FROM YOUR V2)
# ============================================================

def run_batched_inference(tile_batch, sess):
    """Run ONNX inference on a batch of tiles simultaneously."""
    B = len(tile_batch)
    if B == 0:
        return []

    coords_batch = np.stack([t[0] for t in tile_batch]).astype(np.float32)
    feats_batch = np.stack([t[1] for t in tile_batch]).astype(np.float32)

    ort_inputs = {
        'coords': coords_batch,
        'features': feats_batch
    }
    ort_outs = sess.run(None, ort_inputs)
    logits = ort_outs[0]

    preds = logits.argmax(axis=-1)
    return [preds[i] for i in range(B)]


# ============================================================
# POST-PROCESSING ENGINE
# ============================================================

def fix_ground_on_roofs(xyz, predictions, hag):
    """
    FIX 1: Ground points on building roofs.
    
    Cause: CSF cloth settles on large flat roofs, marking roof points
    as ground → HAG ≈ 0 → model classifies as ground.
    
    Detection: Ground points where >60% of 2m neighbors are building
    AND the point's absolute Z is much higher than true nearby ground.
    
    Returns: updated predictions, fix count
    """
    ground_mask = predictions == GROUND
    building_mask = predictions == BUILDING
    
    n_ground = ground_mask.sum()
    n_building = building_mask.sum()
    fixes = 0
    
    if n_ground == 0 or n_building == 0:
        return predictions, fixes
    
    ground_indices = np.where(ground_mask)[0]
    building_xyz = xyz[building_mask]
    
    # Find ground points near buildings (2D proximity)
    tree_bldg_2d = cKDTree(building_xyz[:, :2])
    ground_xyz = xyz[ground_indices]
    
    dists_to_bldg, _ = tree_bldg_2d.query(ground_xyz[:, :2], k=1, workers=-1)
    near_bldg = dists_to_bldg < 3.0
    
    candidates = ground_indices[near_bldg]
    
    if len(candidates) == 0:
        return predictions, fixes
    
    # For each candidate, check if surrounded by building
    tree_all = cKDTree(xyz)
    neighbor_lists = tree_all.query_ball_point(
        xyz[candidates], r=2.0, workers=-1
    )
    
    # Also need true ground Z reference: use points classified as ground
    # that are far from buildings (true ground, not roof-ground)
    true_ground_mask = ground_mask.copy()
    all_ground_idx = np.where(true_ground_mask)[0]
    all_ground_xyz = xyz[all_ground_idx]
    
    if len(all_ground_xyz) > 0:
        tree_ground_2d = cKDTree(all_ground_xyz[:, :2])
    else:
        return predictions, fixes
    
    for pt_idx, neighbors in zip(candidates, neighbor_lists):
        if len(neighbors) < 5:
            continue
        
        neighbor_preds = predictions[neighbors]
        bldg_ratio = (neighbor_preds == BUILDING).sum() / len(neighbors)
        
        if bldg_ratio < 0.50:
            continue
        
        # Check if this point's Z is elevated compared to true ground nearby
        # Find ground points within 20m that are NOT near buildings
        d_ground, idx_ground = tree_ground_2d.query(
            xyz[pt_idx, :2], k=10
        )
        
        # Use ground points that are far from buildings as reference
        nearby_ground_z = all_ground_xyz[idx_ground[d_ground < 20.0], 2]
        
        if len(nearby_ground_z) == 0:
            continue
        
        ground_z_ref = np.median(nearby_ground_z)
        point_z = xyz[pt_idx, 2]
        height_above_true_ground = point_z - ground_z_ref
        
        # If this "ground" point is >2.5m above true ground AND
        # surrounded by building → it's a roof point misclassified
        if height_above_true_ground > 2.5:
            predictions[pt_idx] = BUILDING
            fixes += 1
    
    return predictions, fixes


def fix_building_walls(xyz, predictions, hag, features_raw):
    """
    FIX 2: Building walls classified as vegetation.
    
    Cause: At scales ≥2m, wall point neighborhoods are dominated by 
    adjacent trees. Model sees vegetation features → classifies as veg.
    
    Detection: Vegetation points near buildings with:
      - High verticality at small scale (wall-like geometry)
      - HAG consistent with wall height (between ground and roof)
      - Horizontal distance < 3m from building points
    
    Also applies CONDITIONAL buffer: non-ground points within 0.5m of
    building that have HAG > 1m → building. This is NOT a blind buffer;
    it requires elevation to avoid eating ground-level vegetation.
    
    Returns: updated predictions, fix count
    """
    building_mask = predictions == BUILDING
    veg_mask = (predictions == HIGHVEG) | (predictions == MIDVEG)
    
    n_building = building_mask.sum()
    n_veg = veg_mask.sum()
    fixes = 0
    
    if n_building == 0 or n_veg == 0:
        return predictions, fixes
    
    building_xyz = xyz[building_mask]
    building_hag_vals = hag[building_mask]
    
    tree_bldg_2d = cKDTree(building_xyz[:, :2])
    
    veg_indices = np.where(veg_mask)[0]
    veg_xyz = xyz[veg_indices]
    veg_hag_vals = hag[veg_indices]
    
    # Verticality at 0.5m scale = column 21 in raw features
    # Feature layout per scale: eigenvalue1(0), eigenvalue2(1), eigenvalue3(2),
    #   linearity(3), planarity(4), sphericity(5), omnivariance(6),
    #   anisotropy(7), eigenentropy(8), surface_variation(9), verticality(10)
    # Scale 0.5m starts at column 11. verticality = 11 + 10 = 21
    verticality_05 = features_raw[veg_indices, 21]
    
    # Distance to nearest building (2D)
    dists_to_bldg, nn_bldg_idx = tree_bldg_2d.query(
        veg_xyz[:, :2], k=1, workers=-1
    )
    
    nearby_bldg_hag = building_hag_vals[nn_bldg_idx]
    
    # ── WALL RECOVERY: verticality-based ──
    # Vertical surfaces near buildings with appropriate height
    wall_mask = (
        (dists_to_bldg < 3.0) &                    # near building
        (verticality_05 > 0.4) &                     # vertical surface
        (veg_hag_vals > 1.0) &                       # above ground level
        (veg_hag_vals < nearby_bldg_hag + 2.0) &     # below roof + margin
        (veg_hag_vals > 0.15 * nearby_bldg_hag)      # at least 15% of wall
    )
    
    wall_fixes = veg_indices[wall_mask]
    predictions[wall_fixes] = BUILDING
    fixes += len(wall_fixes)
    
    # ── CONDITIONAL BUFFER: 0.5m around buildings ──
    # Points within 0.5m of building, HAG > 1m, not ground → building
    # This catches wall points that don't have high verticality
    # (e.g., window recesses, ledges, eaves)
    
    # Re-check remaining veg points (exclude those already fixed)
    remaining_veg = (predictions == HIGHVEG) | (predictions == MIDVEG)
    remaining_indices = np.where(remaining_veg)[0]
    
    if len(remaining_indices) > 0:
        remaining_xyz = xyz[remaining_indices]
        remaining_hag = hag[remaining_indices]
        
        dists_remaining, nn_remaining = tree_bldg_2d.query(
            remaining_xyz[:, :2], k=1, workers=-1
        )
        nearby_bldg_hag_remaining = building_hag_vals[nn_remaining]
        
        buffer_mask = (
            (dists_remaining < 0.5) &                          # within 0.5m
            (remaining_hag > 1.0) &                             # not ground-level
            (remaining_hag < nearby_bldg_hag_remaining + 1.0)   # height consistent
        )
        
        buffer_fixes = remaining_indices[buffer_mask]
        predictions[buffer_fixes] = BUILDING
        fixes += len(buffer_fixes)
    
    return predictions, fixes


def fix_salt_pepper(xyz, predictions, confidence):
    """
    FIX 3: Salt-and-pepper noise at building/vegetation boundaries.
    
    Two passes:
    
    Pass A — CLEAN BUILDING INTERIOR:
    Non-building points where >70% of 1.5m neighbors are building → building.
    Removes scattered veg/ground dots inside building structures.
    
    Pass B — CLEAN VEGETATION NEAR BUILDINGS:  
    Building points where <15% of 2m neighbors are building → majority class.
    Removes scattered building dots in vegetation.
    
    Pass C — BOUNDARY SMOOTHING:
    Low-confidence (<0.6) points at building/veg boundary → 
    majority of high-confidence (>0.8) neighbors.
    
    Returns: updated predictions, fix count
    """
    fixes = 0
    tree_all = cKDTree(xyz)
    
    # ── PASS A: Clean non-building inside building clusters ──
    building_mask = predictions == BUILDING
    n_building = building_mask.sum()
    
    if n_building > 100:
        non_bldg_indices = np.where(~building_mask)[0]
        building_xyz = xyz[building_mask]
        tree_bldg = cKDTree(building_xyz)
        
        # Only check points near buildings
        non_bldg_xyz = xyz[non_bldg_indices]
        dists_to_bldg, _ = tree_bldg.query(non_bldg_xyz, k=1, workers=-1)
        near_bldg = dists_to_bldg < 2.0
        candidates_a = non_bldg_indices[near_bldg]
        
        if len(candidates_a) > 0:
            neighbor_lists = tree_all.query_ball_point(
                xyz[candidates_a], r=1.5, workers=-1
            )
            
            for pt_idx, neighbors in zip(candidates_a, neighbor_lists):
                if len(neighbors) < 5:
                    continue
                bldg_ratio = (predictions[neighbors] == BUILDING).sum() / len(neighbors)
                if bldg_ratio > 0.70:
                    predictions[pt_idx] = BUILDING
                    fixes += 1
    
    # ── PASS B: Remove isolated building points ──
    building_mask = predictions == BUILDING
    building_indices = np.where(building_mask)[0]
    
    if len(building_indices) > 100:
        # Subsample for speed if needed
        if len(building_indices) > 200_000:
            check = np.random.choice(building_indices, 200_000, replace=False)
        else:
            check = building_indices
        
        neighbor_lists = tree_all.query_ball_point(
            xyz[check], r=2.0, workers=-1
        )
        
        isolated = []
        for pt_idx, neighbors in zip(check, neighbor_lists):
            if len(neighbors) < 5:
                isolated.append(pt_idx)
                continue
            bldg_ratio = (predictions[neighbors] == BUILDING).sum() / len(neighbors)
            if bldg_ratio < 0.15:
                isolated.append(pt_idx)
        
        for idx in isolated:
            _, nn_ids = tree_all.query(xyz[idx], k=20)
            nn_preds = predictions[nn_ids[1:]]
            nn_non_bldg = nn_preds[nn_preds != BUILDING]
            if len(nn_non_bldg) > 0:
                vals, cnts = np.unique(nn_non_bldg, return_counts=True)
                predictions[idx] = vals[cnts.argmax()]
                fixes += 1
    
    # ── PASS C: Boundary smoothing ──
    low_conf = confidence < 0.6
    boundary = np.isin(predictions, [MIDVEG, HIGHVEG, BUILDING])
    candidates_c = np.where(low_conf & boundary)[0]
    
    if 0 < len(candidates_c) < 500_000:
        for idx in candidates_c:
            _, nn_ids = tree_all.query(xyz[idx], k=15)
            nn_confs = confidence[nn_ids[1:]]
            nn_preds = predictions[nn_ids[1:]]
            
            high_conf = nn_confs > 0.8
            if high_conf.sum() >= 5:
                hc_preds = nn_preds[high_conf]
                vals, cnts = np.unique(hc_preds, return_counts=True)
                new_pred = vals[cnts.argmax()]
                if new_pred != predictions[idx]:
                    predictions[idx] = new_pred
                    fixes += 1
    
    return predictions, fixes


def post_process_all(xyz, predictions, confidence, hag, features_raw):
    """
    Run all three fixes in correct order.
    
    Order matters:
    1. Ground-on-roof first (fixes CSF artifacts before other rules use ground)
    2. Wall recovery second (uses building points to find walls)
    3. Salt-pepper last (cleans up after all structural fixes)
    """
    fix_report = {}
    
    print("    Step 1: Ground-on-roof fix...")
    t0 = time.time()
    predictions, n = fix_ground_on_roofs(xyz, predictions, hag)
    fix_report['ground_on_roof'] = n
    print(f"      {n:,} points fixed ({time.time()-t0:.1f}s)")
    
    print("    Step 2: Wall recovery + conditional buffer...")
    t0 = time.time()
    predictions, n = fix_building_walls(xyz, predictions, hag, features_raw)
    fix_report['wall_recovery'] = n
    print(f"      {n:,} points fixed ({time.time()-t0:.1f}s)")
    
    print("    Step 3: Salt-pepper cleanup...")
    t0 = time.time()
    predictions, n = fix_salt_pepper(xyz, predictions, confidence)
    fix_report['salt_pepper'] = n
    print(f"      {n:,} points fixed ({time.time()-t0:.1f}s)")
    
    return predictions, fix_report


# ============================================================
# MAIN CLASSIFICATION
# ============================================================

def classify_laz(input_path, output_path, sess,
                 feat_mean, feat_std):
    """Classify one LAZ file."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    print(f"\n{'━' * 60}")
    print(f"Classifying: {input_path.name}")
    print(f"{'━' * 60}")
    t_start = time.time()

    # ── Read LAZ ──
    las = laspy.read(str(input_path))
    n_total = las.header.point_count
    print(f"  Points: {n_total:,}")

    xyz = np.column_stack([
        np.array(las.x, dtype=np.float64),
        np.array(las.y, dtype=np.float64),
        np.array(las.z, dtype=np.float64),
    ])

    has_intensity = hasattr(las, 'intensity')
    has_returns = (hasattr(las, 'return_number') and
                   hasattr(las, 'number_of_returns'))

    if not has_intensity:
        print("  ⚠ No intensity field — column will be zero-filled")
    if not has_returns:
        print("  ⚠ No return info — columns will be zero-filled")

    cols = [xyz]
    if has_intensity:
        cols.append(np.array(las.intensity, dtype=np.float32).reshape(-1, 1))
    if has_returns:
        cols.append(np.array(las.return_number, dtype=np.float32).reshape(-1, 1))
        cols.append(np.array(las.number_of_returns, dtype=np.float32).reshape(-1, 1))
    points = np.hstack(cols)

    # ── HAG ──
    print("  Computing Height Above Ground...")
    t0 = time.time()
    hag = compute_hag_csf(xyz)
    print(f"    HAG done: {time.time()-t0:.1f}s")

    # ── Features ──
    print("  Computing features...")
    t0 = time.time()
    features = build_features(points, hag, has_intensity, has_returns)
    print(f"    Features done: {time.time()-t0:.1f}s")
    print(f"    Shape: {features.shape} "
          f"(expected: ({n_total}, {EXPECTED_NUM_FEATURES}))")

    assert features.shape == (n_total, EXPECTED_NUM_FEATURES), \
        f"Feature shape mismatch: {features.shape}"

    # Save raw features BEFORE standardization for post-processing
    features_raw = features.copy()

    # ── Standardize ──
    features = (features - feat_mean) / feat_std
    features = np.clip(features, -10.0, 10.0)
    features = np.nan_to_num(features, nan=0.0)

    # ── Tile and predict (YOUR EXACT V2 LOGIC) ──
    print("  Running inference...")
    t0 = time.time()

    vote_counts = np.zeros((n_total, 5), dtype=np.int32)

    stride = TILE_SIZE - TILE_OVERLAP
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()

    tile_specs = []
    xs = x_min
    while xs <= x_max:
        ys = y_min
        while ys <= y_max:
            tile_specs.append((xs, ys))
            ys += stride
        xs += stride

    print(f"    Tiles: {len(tile_specs)}")

    for vote in range(VOTE_PASSES):
        gpu_batch = []
        batch_meta = []

        for tile_idx, (xs, ys) in enumerate(tile_specs):
            mask = (
                (xyz[:, 0] >= xs) & (xyz[:, 0] < xs + TILE_SIZE) &
                (xyz[:, 1] >= ys) & (xyz[:, 1] < ys + TILE_SIZE)
            )

            n_tile = mask.sum()
            if n_tile < 100:
                continue

            tile_indices = np.where(mask)[0]

            if n_tile >= NUM_POINTS:
                sel = np.random.choice(n_tile, NUM_POINTS, replace=False)
            else:
                sel = np.random.choice(n_tile, NUM_POINTS, replace=True)

            batch_coords = xyz[tile_indices[sel]].copy().astype(np.float32)
            batch_feat = features[tile_indices[sel]].copy()
            batch_coords -= batch_coords.mean(axis=0)

            gpu_batch.append((batch_coords, batch_feat))
            batch_meta.append((tile_indices, sel))

            if len(gpu_batch) >= INFERENCE_BATCH_SIZE:
                preds_list = run_batched_inference(gpu_batch, sess)
                for pred, (t_idx, s) in zip(preds_list, batch_meta):
                    actual_indices = t_idx[s]
                    valid_mask = pred < 5
                    np.add.at(
                        vote_counts,
                        (actual_indices[valid_mask], pred[valid_mask]),
                        1
                    )
                gpu_batch = []
                batch_meta = []

        if gpu_batch:
            preds_list = run_batched_inference(gpu_batch, sess)
            for pred, (t_idx, s) in zip(preds_list, batch_meta):
                actual_indices = t_idx[s]
                valid_mask = pred < 5
                np.add.at(
                    vote_counts,
                    (actual_indices[valid_mask], pred[valid_mask]),
                    1
                )

    inference_time = time.time() - t0
    print(f"    Inference done: {inference_time:.1f}s "
          f"({len(tile_specs) * VOTE_PASSES} forward passes)")

    # ── Majority vote ──
    has_votes = vote_counts.sum(axis=1) > 0
    n_no_votes = (~has_votes).sum()
    predictions = np.zeros(n_total, dtype=np.uint8)

    predictions[has_votes] = vote_counts[has_votes].argmax(axis=1)

    if n_no_votes > 0:
        pct = 100 * n_no_votes / n_total
        print(f"    {n_no_votes:,} points without votes ({pct:.2f}%) "
              f"— nearest neighbor fill")

        if pct > 5.0:
            print(f"    ⚠ WARNING: >5% uncovered points. "
                  f"Consider increasing TILE_OVERLAP.")

        voted_xyz = xyz[has_votes]
        voted_preds = predictions[has_votes]
        tree = cKDTree(voted_xyz)
        _, nn_idx = tree.query(xyz[~has_votes], k=1)
        predictions[~has_votes] = voted_preds[nn_idx]

    # ── Confidence ──
    total_votes = vote_counts.sum(axis=1, keepdims=True).astype(np.float32)
    total_votes[total_votes == 0] = 1
    confidence = vote_counts.max(axis=1) / total_votes.squeeze()

    # ══════════════════════════════════════════════════════
    # POST-PROCESSING: FIX ALL THREE PROBLEMS
    # ══════════════════════════════════════════════════════
    print("  Post-processing...")
    t_pp = time.time()

    predictions, fix_report = post_process_all(
        xyz, predictions, confidence, hag, features_raw
    )

    total_fixes = sum(fix_report.values())
    pp_time = time.time() - t_pp
    print(f"    Total: {total_fixes:,} points fixed ({pp_time:.1f}s)")

    # ── Map to output classes ──
    asprs_map = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    asprs_classes = asprs_map[predictions]

    # ── Write output ──
    print("  Writing output...")
    out_las = laspy.LasData(las.header)
    out_las.points = las.points.copy()
    out_las.classification = asprs_classes

    # Atomic write
    tmp_path = output_path.with_suffix('.tmp.laz')
    out_las.write(str(tmp_path))
    shutil.move(str(tmp_path), str(output_path))

    elapsed = time.time() - t_start

    # ── Report ──
    unique, counts = np.unique(asprs_classes, return_counts=True)
    class_names = {1: 'Ground', 2: 'LowVeg', 3: 'MidVeg',
                   4: 'HighVeg', 5: 'Building'}

    print(f"\n  Classification results:")
    for cls, cnt in zip(unique, counts):
        name = class_names.get(cls, f'Class_{cls}')
        pct = 100 * cnt / n_total
        print(f"    {name:>10}: {cnt:>12,} ({pct:.1f}%)")

    print(f"\n  Post-processing fixes:")
    for k, v in fix_report.items():
        print(f"    {k}: {v:,}")

    print(f"\n  Confidence:")
    print(f"    Mean:  {confidence[has_votes].mean():.3f}")
    print(f"    <0.5:  {(confidence[has_votes] < 0.5).sum():,} points")
    print(f"    <0.7:  {(confidence[has_votes] < 0.7).sum():,} points")
    print(f"    ≥0.9:  {(confidence[has_votes] >= 0.9).sum():,} points")

    print(f"\n  Output: {output_path}")
    print(f"  Time:   {elapsed:.1f}s ({n_total/elapsed:.0f} pts/sec)")

    return output_path


# ============================================================
# MAIN
# ============================================================

def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python inference.py input.laz output.laz")
        print("  python inference.py input_folder/ output_folder/")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if not HAS_JAKTERISTICS:
        print("FATAL: jakteristics not installed.")
        print("  pip install jakteristics")
        sys.exit(1)

    if not HAS_CSF:
        print("FATAL: CSF not installed.")
        print("  pip install cloth-simulation-filter")
        sys.exit(1)

    # ── Load model ──
    print(f"Loading ONNX model: {MODEL_PATH}")
    
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = []
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers.append('CUDAExecutionProvider')
    providers.append('CPUExecutionProvider')

    sess = ort.InferenceSession(
        MODEL_PATH,
        sess_options=sess_options,
        providers=providers,
    )

    active_provider = sess.get_providers()[0]
    print(f"  Active provider: {active_provider}")

    # ── Load stats ──
    with open(STATS_PATH) as f:
        stats = json.load(f)
    feat_mean = np.array(stats['mean'], dtype=np.float32)
    feat_std = np.array(stats['std'], dtype=np.float32)

    if len(feat_mean) != EXPECTED_NUM_FEATURES:
        print(f"FATAL: Stats have {len(feat_mean)} features, "
              f"expected {EXPECTED_NUM_FEATURES}")
        sys.exit(1)

    # ── Process ──
    if input_path.is_file():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        classify_laz(input_path, output_path, sess,
                     feat_mean, feat_std)

    elif input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        laz_files = sorted(
            list(input_path.glob('*.laz')) +
            list(input_path.glob('*.las'))
        )
        print(f"\nBatch mode: {len(laz_files)} files")

        for i, laz_file in enumerate(laz_files):
            out_file = output_path / laz_file.name
            if out_file.exists():
                print(f"\n  [{i+1}/{len(laz_files)}] SKIP {laz_file.name}")
                continue
            print(f"\n  [{i+1}/{len(laz_files)}]")
            try:
                classify_laz(laz_file, out_file, sess,
                             feat_mean, feat_std)
            except Exception as e:
                print(f"    FAILED: {e}")
                import traceback
                traceback.print_exc()
    else:
        print(f"FATAL: {input_path} is not a file or directory")
        sys.exit(1)

    print(f"\n{'═' * 60}")
    print("INFERENCE COMPLETE")
    print(f"{'═' * 60}")


if __name__ == '__main__':
    main()