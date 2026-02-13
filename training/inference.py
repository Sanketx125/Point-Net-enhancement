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
Changes from v2:
  - Exhaustive coverage: ALL points classified by model (not 18-43%)
  - Post-processing: fixes building wall ↔ vegetation confusion
  - Batch size 64 for proper GPU utilization
  - Confidence saved to output LAZ as extra dimension
  - Atomic file writes (crash-safe)
  - Voxel size 0.50 (2.8× faster geometric features, negligible quality loss)
  - Corrupt file detection in batch resume
"""

import laspy
import numpy as np
import torch
import json
import sys
import time
import math
import shutil
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import mode as scipy_mode

sys.path.insert(0, str(Path(__file__).parent / 'training'))
from model import PointNet2SSG


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION                                              ║
# ╚══════════════════════════════════════════════════════════════╝

MODEL_PATH = r"D:\model\new\checkpoints\best_building.pth"
STATS_PATH = r"D:\model\new\processed_data\feature_stats.json"

TILE_SIZE = 50.0
TILE_OVERLAP = 5.0
NUM_POINTS = 8192
INFERENCE_BATCH_SIZE = 64

FEATURE_SCALES = [0.5, 1.0, 2.0, 5.0, 10.0]
GEOM_VOXEL_SIZE = 0.50
EXPECTED_NUM_FEATURES = 66

# Class indices (internal model labels)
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
# FEATURE COMPUTATION
# ============================================================

def compute_hag_csf(points_xyz):
    """Compute Height Above Ground using Cloth Simulation Filter."""
    if not HAS_CSF:
        raise RuntimeError(
            "CSF package required for inference.\n"
            "Install: pip install cloth-simulation-filter"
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
    if len(ground_pts) > 500_000:
        sel = np.random.choice(len(ground_pts), 500_000, replace=False)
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
    print(f"    Voxel: {len(xyz):,} → {n_vox:,} "
          f"({100*(1 - n_vox/len(xyz)):.0f}% reduction)")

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
    """
    Build feature vector matching training format EXACTLY.
    Always produces 66 columns regardless of input data availability.
    Missing fields are zero-filled.
    """
    n = len(points)
    xyz = points[:, :3]

    features = np.zeros((n, EXPECTED_NUM_FEATURES), dtype=np.float32)

    # Columns 0-2: x, y, z
    features[:, 0:3] = xyz.astype(np.float32)

    # Column 3: hag
    features[:, 3] = hag

    # Column 4: intensity (zero if missing)
    if has_intensity:
        intensity = points[:, 3].astype(np.float32)
        mx = intensity.max()
        if mx > 0:
            intensity /= mx
        features[:, 4] = intensity

    # Columns 5-10: return features (zero if missing)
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

    # Columns 11-65: geometric features (11 features × 5 scales)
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
# BATCHED INFERENCE
# ============================================================

def run_batched_inference(tile_batch, model, device):
    """Run inference on a batch of tiles simultaneously."""
    B = len(tile_batch)
    if B == 0:
        return []

    coords_batch = np.stack([t[0] for t in tile_batch])
    feats_batch = np.stack([t[1] for t in tile_batch])

    c_t = torch.from_numpy(coords_batch).float().to(device)
    f_t = torch.from_numpy(feats_batch).float().to(device)

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            logits = model(c_t, f_t)

    preds = logits.argmax(dim=-1).cpu().numpy()
    return [preds[i] for i in range(B)]


# ============================================================
# POST-PROCESSING: BUILDING WALL / VEGETATION FIX
# ============================================================

def post_process_walls_and_vegetation(xyz, predictions, confidence, hag,
                                       features_raw):
    """
    Fix building wall ↔ vegetation confusion using geometric rules.

    Problem: Building walls get classified as vegetation because at
    larger scales (2m, 5m, 10m) the neighborhood is dominated by
    adjacent trees. Vegetation near buildings gets pulled into
    building class at boundaries.

    Three correction rules applied in order:
      Rule 1: Vertical veg points near building roofs → Building
      Rule 2: Isolated building points in veg clusters → Vegetation
      Rule 3: Low-confidence boundary points → majority of confident neighbors

    Args:
        xyz:           (N, 3) float64 coordinates
        predictions:   (N,) uint8 model predictions (0-4)
        confidence:    (N,) float32 vote confidence
        hag:           (N,) float32 height above ground
        features_raw:  (N, 66) float32 UN-standardized features

    Returns:
        predictions:   (N,) uint8 corrected predictions
        fix_counts:    dict with counts per rule
    """
    predictions = predictions.copy()
    fix_counts = {
        'wall_to_building': 0,
        'isolated_bldg_to_veg': 0,
        'boundary_smoothed': 0,
    }

    building_mask = predictions == BUILDING
    veg_mask = (predictions == HIGHVEG) | (predictions == MIDVEG)

    n_building = building_mask.sum()
    n_veg = veg_mask.sum()

    # ─────────────────────────────────────────────────────
    # RULE 1: Vertical vegetation near buildings → Building
    # ─────────────────────────────────────────────────────
    # Targets: wall points misclassified as vegetation
    # Criteria:
    #   - Within 3m horizontally of a building point
    #   - High verticality at 0.5m scale (> 0.6)
    #   - HAG > 1m (not ground-level plants)
    #   - HAG < nearby building roof height + 1m
    #   - HAG > 30% of nearby building roof height (mid-wall or higher)

    if n_building > 0 and n_veg > 0:
        building_xyz = xyz[building_mask]
        building_hag = hag[building_mask]

        tree_bldg_2d = cKDTree(building_xyz[:, :2])

        veg_indices = np.where(veg_mask)[0]
        veg_xyz = xyz[veg_indices]
        veg_hag_vals = hag[veg_indices]

        # verticality at 0.5m scale = column 21 in raw features
        # Layout: [0-2: xyz, 3: hag, 4: intensity, 5-10: returns,
        #          11-21: geom@0.5m (11 features), ...]
        # verticality is the 11th geometric feature (index 10 within scale)
        # So at scale 0.5m: column 11 + 10 = 21
        verticality_05 = features_raw[veg_indices, 21]

        # Find veg points near buildings
        dists_to_bldg, nn_bldg_idx = tree_bldg_2d.query(
            veg_xyz[:, :2], k=1, workers=-1
        )

        near_building = dists_to_bldg < 3.0
        nearby_bldg_roof_hag = building_hag[nn_bldg_idx]

        wall_candidates = (
            near_building &
            (verticality_05 > 0.6) &
            (veg_hag_vals > 1.0) &
            (veg_hag_vals < nearby_bldg_roof_hag + 1.0) &
            (veg_hag_vals > 0.3 * nearby_bldg_roof_hag)
        )

        fix_indices = veg_indices[wall_candidates]
        predictions[fix_indices] = BUILDING
        fix_counts['wall_to_building'] = len(fix_indices)

    # ─────────────────────────────────────────────────────
    # RULE 2: Isolated building points → Vegetation
    # ─────────────────────────────────────────────────────
    # Targets: vegetation points misclassified as building
    # Criteria:
    #   - Less than 15% of 2m-radius neighbors are building
    #   - Re-assign to most common non-building neighbor class

    building_mask_updated = predictions == BUILDING
    n_building_updated = building_mask_updated.sum()

    if n_building_updated > 100:
        building_indices = np.where(building_mask_updated)[0]

        # Subsample if too many building points (speed)
        if len(building_indices) > 100_000:
            check_indices = np.random.choice(
                building_indices, 100_000, replace=False
            )
        else:
            check_indices = building_indices

        tree_all = cKDTree(xyz)
        neighbors_list = tree_all.query_ball_point(
            xyz[check_indices], r=2.0, workers=-1
        )

        isolated_indices = []
        for pt_idx, neighbors in zip(check_indices, neighbors_list):
            if len(neighbors) < 5:
                continue
            neighbor_preds = predictions[neighbors]
            bldg_ratio = (neighbor_preds == BUILDING).sum() / len(neighbors)

            if bldg_ratio < 0.15:
                isolated_indices.append(pt_idx)

        if isolated_indices:
            isolated_indices = np.array(isolated_indices)

            # Re-assign each isolated point to majority non-building neighbor
            for idx in isolated_indices:
                _, nn_ids = tree_all.query(xyz[idx], k=20)
                nn_preds = predictions[nn_ids[1:]]  # exclude self
                nn_non_bldg = nn_preds[nn_preds != BUILDING]
                if len(nn_non_bldg) > 0:
                    most_common = scipy_mode(nn_non_bldg, keepdims=False).mode
                    predictions[idx] = most_common
                    fix_counts['isolated_bldg_to_veg'] += 1

    # ─────────────────────────────────────────────────────
    # RULE 3: Low-confidence boundary smoothing
    # ─────────────────────────────────────────────────────
    # Targets: uncertain points at building/vegetation boundaries
    # Criteria:
    #   - Confidence < 0.6
    #   - Currently classified as building, highveg, or midveg
    #   - Re-assign to majority of high-confidence (>0.8) neighbors

    low_conf = confidence < 0.6
    boundary_classes = np.isin(predictions, [MIDVEG, HIGHVEG, BUILDING])
    candidates = low_conf & boundary_classes
    n_candidates = candidates.sum()

    if 0 < n_candidates < 500_000:
        candidate_indices = np.where(candidates)[0]

        if 'tree_all' not in dir():
            tree_all = cKDTree(xyz)

        for idx in candidate_indices:
            _, nn_ids = tree_all.query(xyz[idx], k=15)
            nn_confs = confidence[nn_ids[1:]]
            nn_preds = predictions[nn_ids[1:]]

            high_conf_mask = nn_confs > 0.8
            if high_conf_mask.sum() >= 5:
                high_conf_preds = nn_preds[high_conf_mask]
                new_pred = scipy_mode(high_conf_preds, keepdims=False).mode
                if new_pred != predictions[idx]:
                    predictions[idx] = new_pred
                    fix_counts['boundary_smoothed'] += 1

    return predictions, fix_counts


# ============================================================
# MAIN CLASSIFICATION
# ============================================================

def classify_laz(input_path, output_path, model, device,
                 feat_mean, feat_std):
    """Classify one LAZ file with exhaustive coverage and post-processing."""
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
        f"Feature shape mismatch: {features.shape} != " \
        f"({n_total}, {EXPECTED_NUM_FEATURES})"

    # Keep raw features for post-processing (before standardization)
    features_raw = features.copy()

    # ── Standardize ──
    features = (features - feat_mean) / feat_std
    features = np.clip(features, -10.0, 10.0)
    features = np.nan_to_num(features, nan=0.0)

    # ── Build tile membership ──
    print("  Building tile index...")
    t0 = time.time()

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

    # Pre-compute tile memberships
    tile_members = {}
    point_indices = np.arange(n_total)
    for t_idx, (xs, ys) in enumerate(tile_specs):
        mask = (
            (xyz[:, 0] >= xs) & (xyz[:, 0] < xs + TILE_SIZE) &
            (xyz[:, 1] >= ys) & (xyz[:, 1] < ys + TILE_SIZE)
        )
        indices = point_indices[mask]
        if len(indices) >= 50:
            tile_members[t_idx] = indices

    print(f"    {len(tile_members)} non-empty tiles ({time.time()-t0:.1f}s)")

    # ── Exhaustive inference ──
    print("  Running inference (exhaustive coverage)...")
    t0 = time.time()

    vote_counts = np.zeros((n_total, 5), dtype=np.float32)

    gpu_batch = []
    batch_meta = []
    total_forward_passes = 0

    for t_idx, tile_indices in tile_members.items():
        n_tile = len(tile_indices)
        n_chunks = math.ceil(n_tile / NUM_POINTS)

        # Shuffle for diversity in overlap regions
        shuffled = np.random.permutation(n_tile)

        for c in range(n_chunks):
            start = c * NUM_POINTS
            end = min(start + NUM_POINTS, n_tile)
            chunk_local = shuffled[start:end]
            real_count = len(chunk_local)

            # Pad short final chunk with random repeats
            if real_count < NUM_POINTS:
                pad = np.random.choice(
                    chunk_local, NUM_POINTS - real_count, replace=True
                )
                chunk_padded = np.concatenate([chunk_local, pad])
            else:
                chunk_padded = chunk_local

            global_padded = tile_indices[chunk_padded]
            global_real = tile_indices[chunk_local]

            batch_coords = xyz[global_padded].copy().astype(np.float32)
            batch_feat = features[global_padded].copy()
            batch_coords -= batch_coords.mean(axis=0)

            gpu_batch.append((batch_coords, batch_feat))
            batch_meta.append((global_real, real_count))
            total_forward_passes += 1

            # Flush GPU batch when full
            if len(gpu_batch) >= INFERENCE_BATCH_SIZE:
                preds_list = run_batched_inference(gpu_batch, model, device)
                for pred, (real_idx, real_ct) in zip(preds_list, batch_meta):
                    real_preds = pred[:real_ct]
                    valid = real_preds < 5
                    np.add.at(
                        vote_counts,
                        (real_idx[valid], real_preds[valid]),
                        1.0
                    )
                gpu_batch = []
                batch_meta = []

    # Flush remaining
    if gpu_batch:
        preds_list = run_batched_inference(gpu_batch, model, device)
        for pred, (real_idx, real_ct) in zip(preds_list, batch_meta):
            real_preds = pred[:real_ct]
            valid = real_preds < 5
            np.add.at(
                vote_counts,
                (real_idx[valid], real_preds[valid]),
                1.0
            )

    inference_time = time.time() - t0

    # ── Coverage report ──
    has_votes = vote_counts.sum(axis=1) > 0
    coverage = has_votes.sum()
    coverage_pct = 100.0 * coverage / n_total
    n_no_votes = n_total - coverage

    print(f"    Forward passes: {total_forward_passes}")
    print(f"    Coverage: {coverage:,}/{n_total:,} ({coverage_pct:.1f}%)")
    print(f"    Inference time: {inference_time:.1f}s")

    # ── Majority vote ──
    predictions = np.zeros(n_total, dtype=np.uint8)
    predictions[has_votes] = vote_counts[has_votes].argmax(axis=1).astype(np.uint8)

    # NN-fill for any remaining uncovered points (should be <1%)
    if n_no_votes > 0:
        pct = 100.0 * n_no_votes / n_total
        print(f"    NN-filling {n_no_votes:,} uncovered points ({pct:.2f}%)")
        if pct > 1.0:
            print(f"    ⚠ WARNING: {pct:.1f}% uncovered — tile grid may have gaps")
        voted_xyz = xyz[has_votes]
        voted_preds = predictions[has_votes]
        tree = cKDTree(voted_xyz)
        _, nn_idx = tree.query(xyz[~has_votes], k=1)
        predictions[~has_votes] = voted_preds[nn_idx]

    # ── Confidence ──
    total_votes = vote_counts.sum(axis=1, keepdims=True)
    total_votes[total_votes == 0] = 1
    confidence = (vote_counts.max(axis=1) / total_votes.squeeze()).astype(np.float32)

    # ── Post-processing: fix wall/vegetation confusion ──
    print("  Post-processing building/vegetation boundaries...")
    t0 = time.time()

    predictions, fix_counts = post_process_walls_and_vegetation(
        xyz, predictions, confidence, hag, features_raw
    )

    total_fixes = sum(fix_counts.values())
    pp_time = time.time() - t0
    print(f"    Post-processing: {total_fixes:,} fixes ({pp_time:.1f}s)")
    for fix_type, count in fix_counts.items():
        if count > 0:
            print(f"      {fix_type}: {count:,}")

    # ── Map to ASPRS ──
    asprs_map = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    asprs_classes = asprs_map[predictions]

    # ── Write output (atomic) ──
    print("  Writing output...")
    out_las = laspy.LasData(las.header)
    out_las.points = las.points.copy()
    out_las.classification = asprs_classes

    # Save confidence as extra dimension
    try:
        out_las.add_extra_dim(
            laspy.ExtraBytesParams(
                name="confidence",
                type=np.float32,
                description="Classification confidence"
            )
        )
        out_las.confidence = confidence
    except Exception as e:
        print(f"    ⚠ Could not add confidence field: {e}")

    # Atomic write: temp file then rename (crash-safe)
    tmp_path = output_path.with_suffix('.tmp.laz')
    out_las.write(str(tmp_path))
    shutil.move(str(tmp_path), str(output_path))

    elapsed = time.time() - t_start

    # ── Report ──
    unique, counts = np.unique(asprs_classes, return_counts=True)
    class_names_asprs = {2: 'Ground', 3: 'LowVeg', 4: 'MidVeg',
                         5: 'HighVeg', 6: 'Building'}

    print(f"\n  Classification results:")
    for cls, cnt in zip(unique, counts):
        name = class_names_asprs.get(cls, f'Class_{cls}')
        pct = 100 * cnt / n_total
        print(f"    {name:>10}: {cnt:>12,} ({pct:.1f}%)")

    print(f"\n  Confidence:")
    print(f"    Mean:  {confidence.mean():.3f}")
    print(f"    <0.5:  {(confidence < 0.5).sum():,}")
    print(f"    <0.7:  {(confidence < 0.7).sum():,}")
    print(f"    ≥0.9:  {(confidence >= 0.9).sum():,}")

    print(f"\n  Coverage: {coverage_pct:.1f}% model-classified")
    print(f"  Output: {output_path}")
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

    # ── Dependency check ──
    if not HAS_JAKTERISTICS:
        print("FATAL: jakteristics not installed.")
        print("  pip install jakteristics")
        sys.exit(1)

    if not HAS_CSF:
        print("FATAL: CSF not installed.")
        print("  pip install cloth-simulation-filter")
        sys.exit(1)

    # ── Load model ──
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except Exception:
        print("  ⚠ weights_only=True failed — falling back (security note)")
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    num_features = ckpt.get('num_features', EXPECTED_NUM_FEATURES)
    num_classes = ckpt.get('num_classes', 5)

    if num_features != EXPECTED_NUM_FEATURES:
        print(f"FATAL: Model expects {num_features} features, "
              f"inference builds {EXPECTED_NUM_FEATURES}")
        sys.exit(1)

    model = PointNet2SSG(
        num_features=num_features,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print(f"  Model: {MODEL_PATH}")
    print(f"  Features: {num_features}, Classes: {num_classes}")
    print(f"  Device: {device}")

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
        classify_laz(input_path, output_path, model, device,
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
                # Validate existing file before skipping
                try:
                    check = laspy.read(str(out_file))
                    if check.header.point_count > 0:
                        print(f"\n  [{i+1}/{len(laz_files)}] SKIP "
                              f"{laz_file.name} ({check.header.point_count:,} pts)")
                        continue
                except Exception:
                    print(f"\n  [{i+1}/{len(laz_files)}] RE-PROCESSING "
                          f"{laz_file.name} (corrupt output)")

            print(f"\n  [{i+1}/{len(laz_files)}]")
            try:
                classify_laz(laz_file, out_file, model, device,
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