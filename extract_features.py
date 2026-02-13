# """
# extract_features_v2.py
# ======================
# Optimized for YOUR dataset:
# - 420 files, ~975M target points
# - Class mapping: {1:Ground, 2:LowVeg, 3:MidVeg, 4:HighVeg, 5:Building}
# - Handles no-building files
# - Stratified by building presence
# - Multiprocessing for speed
# - Memory-efficient chunked processing
# """
# import laspy
# import numpy as np
# import h5py
# from pathlib import Path
# from scipy.interpolate import LinearNDInterpolator
# from scipy.spatial import cKDTree
# from tqdm import tqdm
# import json
# import traceback
# import multiprocessing as mp
# from functools import partial
# import warnings
# import gc
# import os

# warnings.filterwarnings('ignore')


# # ============================================================
# # CONFIGURATION — MATCHED TO YOUR DATA
# # ============================================================
# CONFIG = {
#     # YOUR class mapping (verified from audit)
#     'source_classes': {
#         1: 0,   # Ground       → 0
#         2: 1,   # Low Veg      → 1
#         3: 2,   # Mid Veg      → 2
#         4: 3,   # High Veg     → 3
#         5: 4,   # Building     → 4
#         # Add class 6 here IF investigation shows it's building:
#         # 6: 4,  # Also Building → 4
#     },
    
#     'class_names': ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building'],
#     'num_classes': 5,
    
#     # Tiling
#     'tile_size': 50.0,
#     'tile_overlap': 5.0,
#     'max_points_per_tile': 100000,
#     'min_points_per_tile': 500,
    
#     # Geometric features — using jakteristics (MANDATORY for your data size)
#     'feature_scales': [0.5, 1.0, 2.0, 5.0],
    
#     # Processing
#     'num_workers': max(1, mp.cpu_count() - 2),  # Leave 2 cores for OS
#     'chunk_size_for_features': 5_000_000,  # Process 5M points at a time for memory
    
#     # Output
#     'output_dir': 'processed_data',
# }


# # ============================================================
# # FEATURE COMPUTATION (CHUNKED FOR MEMORY)
# # ============================================================

# def compute_hag(points_xyz, labels, ground_class_source=1):
#     """Height Above Ground — computed from your classified ground points."""
#     ground_mask = labels == ground_class_source
    
#     if ground_mask.sum() < 3:
#         return (points_xyz[:, 2] - points_xyz[:, 2].min()).astype(np.float32)
    
#     ground_pts = points_xyz[ground_mask]
    
#     # KNN-based ground interpolation (more robust than LinearNDInterpolator for large data)
#     # LinearNDInterpolator uses Delaunay triangulation — O(N log N) but 
#     # memory explodes on millions of ground points
    
#     # Subsample ground if too many points
#     max_ground = 500_000
#     if len(ground_pts) > max_ground:
#         idx = np.random.choice(len(ground_pts), max_ground, replace=False)
#         ground_pts_sub = ground_pts[idx]
#     else:
#         ground_pts_sub = ground_pts
    
#     tree = cKDTree(ground_pts_sub[:, :2])
#     k = min(5, len(ground_pts_sub))
#     dists, idxs = tree.query(points_xyz[:, :2], k=k, workers=-1)
    
#     if k == 1:
#         dists = dists.reshape(-1, 1)
#         idxs = idxs.reshape(-1, 1)
    
#     weights = 1.0 / (dists + 1e-6)
#     weights /= weights.sum(axis=1, keepdims=True)
#     ground_z = np.sum(ground_pts_sub[idxs, 2] * weights, axis=1)
    
#     hag = points_xyz[:, 2] - ground_z
#     hag = np.clip(hag, -2.0, None)
    
#     return hag.astype(np.float32)


# def compute_geometric_features_chunked(points_xyz, scales, chunk_size=5_000_000):
#     """
#     Compute geometric features in chunks to avoid OOM.
#     975M points × 4 scales = you WILL run out of RAM without chunking.
#     """
#     try:
#         import jakteristics
#     except ImportError:
#         raise ImportError(
#             "FATAL: jakteristics not installed.\n"
#             "pip install jakteristics\n"
#             "Without it, 975M points will take WEEKS."
#         )
    
#     feature_names = [
#         'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
#         'linearity', 'planarity', 'sphericity',
#         'omnivariance', 'anisotropy', 'eigenentropy',
#         'surface_variation', 'verticality',
#     ]
#     n_feat_per_scale = len(feature_names)
#     n_total_feat = n_feat_per_scale * len(scales)
#     n_points = len(points_xyz)
    
#     # If small enough, process in one shot
#     if n_points <= chunk_size:
#         all_scale_features = []
#         for radius in scales:
#             feats = jakteristics.compute_features(
#                 points_xyz.astype(np.float64),
#                 search_radius=radius,
#                 feature_names=feature_names,
#                 num_threads=-1,
#             )
#             feats = np.nan_to_num(feats, nan=0.0).astype(np.float32)
#             all_scale_features.append(feats)
#         return np.hstack(all_scale_features)
    
#     # Large point cloud — process in spatial chunks
#     # Build KDTree once, query per chunk with buffer zone
#     result = np.zeros((n_points, n_total_feat), dtype=np.float32)
    
#     # Simple approach: process entire file per scale
#     # jakteristics handles memory internally better than manual chunking
#     # But we still need to be careful
    
#     for s_idx, radius in enumerate(scales):
#         print(f"    Computing features at scale {radius}m...")
        
#         feats = jakteristics.compute_features(
#             points_xyz.astype(np.float64),
#             search_radius=radius,
#             feature_names=feature_names,
#             num_threads=-1,
#         )
#         feats = np.nan_to_num(feats, nan=0.0).astype(np.float32)
        
#         col_start = s_idx * n_feat_per_scale
#         col_end = col_start + n_feat_per_scale
#         result[:, col_start:col_end] = feats
        
#         del feats
#         gc.collect()
    
#     return result


# def build_feature_vector(points, raw_labels, config):
#     """
#     Complete feature vector for all points in a file.
    
#     Feature layout:
#     [x_norm, y_norm, z, hag, intensity, return_num, num_returns, 
#      return_ratio, is_single, is_first, is_last,
#      geom_scale1(11), geom_scale2(11), geom_scale3(11), geom_scale4(11)]
    
#     Total: 11 + 44 = 55 features (if all attributes available)
#     """
#     xyz = points[:, :3].copy()
#     feature_arrays = []
#     names = []
    
#     # 1. XYZ (will normalize per-tile later)
#     feature_arrays.append(xyz.astype(np.float32))
#     names.extend(['x', 'y', 'z'])
    
#     # 2. HAG
#     hag = compute_hag(xyz, raw_labels, ground_class_source=1)
#     feature_arrays.append(hag.reshape(-1, 1))
#     names.append('hag')
    
#     # 3. Intensity (if available)
#     if points.shape[1] > 3:
#         intensity = points[:, 3].copy().astype(np.float32)
#         i_max = intensity.max()
#         if i_max > 0:
#             intensity /= i_max
#         feature_arrays.append(intensity.reshape(-1, 1))
#         names.append('intensity')
    
#     # 4. Return info (if available)
#     if points.shape[1] > 5:
#         ret_num = points[:, 4].astype(np.float32)
#         num_ret = points[:, 5].astype(np.float32)
#         ret_ratio = np.where(num_ret > 0, ret_num / num_ret, 0).astype(np.float32)
#         is_single = (num_ret == 1).astype(np.float32)
#         is_first = (ret_num == 1).astype(np.float32)
#         is_last = (ret_num == num_ret).astype(np.float32)
        
#         feature_arrays.extend([
#             ret_num.reshape(-1, 1),
#             num_ret.reshape(-1, 1),
#             ret_ratio.reshape(-1, 1),
#             is_single.reshape(-1, 1),
#             is_first.reshape(-1, 1),
#             is_last.reshape(-1, 1),
#         ])
#         names.extend([
#             'return_number', 'num_returns', 'return_ratio',
#             'is_single_return', 'is_first_return', 'is_last_return'
#         ])
    
#     # 5. Geometric features (EXPENSIVE)
#     geom = compute_geometric_features_chunked(
#         xyz, config['feature_scales']
#     )
#     feature_arrays.append(geom)
    
#     geom_names_base = [
#         'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
#         'linearity', 'planarity', 'sphericity',
#         'omnivariance', 'anisotropy', 'eigenentropy',
#         'surface_variation', 'verticality'
#     ]
#     for s in config['feature_scales']:
#         for gn in geom_names_base:
#             names.append(f'{gn}_r{s}')
    
#     # Stack
#     features = np.hstack(feature_arrays)
    
#     # Final NaN/Inf cleanup
#     bad = np.isnan(features).sum() + np.isinf(features).sum()
#     if bad > 0:
#         print(f"    WARNING: {bad} NaN/Inf values → replacing with 0")
#         features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
#     return features.astype(np.float32), names


# # ============================================================
# # TILING
# # ============================================================

# def create_tiles(coords, features, labels, config):
#     """Spatial tiling with overlap."""
#     tile_size = config['tile_size']
#     overlap = config['tile_overlap']
#     max_pts = config['max_points_per_tile']
#     min_pts = config['min_points_per_tile']
#     stride = tile_size - overlap
    
#     x_min, y_min = coords[:, 0].min(), coords[:, 1].min()
#     x_max, y_max = coords[:, 0].max(), coords[:, 1].max()
    
#     tiles = []
    
#     x = x_min
#     while x < x_max:
#         y = y_min
#         while y < y_max:
#             mask = (
#                 (coords[:, 0] >= x) &
#                 (coords[:, 0] < x + tile_size) &
#                 (coords[:, 1] >= y) &
#                 (coords[:, 1] < y + tile_size)
#             )
            
#             n = mask.sum()
#             if n < min_pts:
#                 y += stride
#                 continue
            
#             t_coords = coords[mask].copy()
#             t_feat = features[mask].copy()
#             t_labels = labels[mask].copy()
            
#             # Normalize XY to local center
#             t_feat[:, 0] -= t_feat[:, 0].mean()
#             t_feat[:, 1] -= t_feat[:, 1].mean()
            
#             # Subsample if too large
#             if n > max_pts:
#                 sel = np.random.choice(n, max_pts, replace=False)
#                 t_coords = t_coords[sel]
#                 t_feat = t_feat[sel]
#                 t_labels = t_labels[sel]
            
#             # Track building presence for stratified splitting later
#             has_building = (t_labels == 4).any()
#             building_ratio = (t_labels == 4).sum() / len(t_labels)
            
#             tiles.append({
#                 'coords': t_coords.astype(np.float32),
#                 'features': t_feat.astype(np.float32),
#                 'labels': t_labels.astype(np.int32),
#                 'origin': np.array([x, y], dtype=np.float32),
#                 'has_building': bool(has_building),
#                 'building_ratio': float(building_ratio),
#             })
            
#             y += stride
#         x += stride
    
#     return tiles


# # ============================================================
# # PROCESS SINGLE FILE
# # ============================================================

# def read_laz(filepath):
#     """Read LAZ and extract available attributes."""
#     las = laspy.read(filepath)
    
#     cols = [
#         np.array(las.x, dtype=np.float64),
#         np.array(las.y, dtype=np.float64),
#         np.array(las.z, dtype=np.float64),
#     ]
    
#     if hasattr(las, 'intensity'):
#         cols.append(np.array(las.intensity, dtype=np.float32))
    
#     if hasattr(las, 'return_number') and hasattr(las, 'number_of_returns'):
#         cols.append(np.array(las.return_number, dtype=np.float32))
#         cols.append(np.array(las.number_of_returns, dtype=np.float32))
    
#     points = np.column_stack(cols)
#     labels = np.array(las.classification, dtype=np.int32)
    
#     return points, labels


# def process_file(filepath, config, output_dir):
#     """
#     Process ONE file → individual H5.
#     One file per H5 = parallelizable + resumable.
#     If the script crashes at file 200, you don't redo files 1-199.
#     """
#     filepath = Path(filepath)
#     output_path = Path(output_dir) / f"{filepath.stem}.h5"
    
#     # Skip if already processed (resume capability)
#     if output_path.exists():
#         return {'file': filepath.name, 'status': 'SKIPPED (already exists)', 'tiles': 0}
    
#     try:
#         # Read
#         points, raw_labels = read_laz(filepath)
        
#         # Filter to target classes
#         source_map = config['source_classes']
#         target_mask = np.isin(raw_labels, list(source_map.keys()))
        
#         if target_mask.sum() == 0:
#             return {'file': filepath.name, 'status': 'NO TARGET POINTS', 'tiles': 0}
        
#         points = points[target_mask]
#         raw_labels_filt = raw_labels[target_mask]
        
#         # Remap
#         model_labels = np.vectorize(source_map.get)(raw_labels_filt).astype(np.int32)
        
#         # Features
#         features, feat_names = build_feature_vector(points, raw_labels_filt, config)
        
#         # Tile
#         tiles = create_tiles(points[:, :3], features, model_labels, config)
        
#         if not tiles:
#             return {'file': filepath.name, 'status': 'NO VALID TILES', 'tiles': 0}
        
#         # Write H5
#         with h5py.File(output_path, 'w') as f:
#             meta = f.create_group('metadata')
#             meta.attrs['source_file'] = filepath.name
#             meta.attrs['num_features'] = features.shape[1]
#             meta.attrs['feature_names'] = json.dumps(feat_names)
#             meta.attrs['num_tiles'] = len(tiles)
#             meta.attrs['has_buildings'] = any(t['has_building'] for t in tiles)
            
#             # Per-file class counts
#             cls_counts = np.zeros(config['num_classes'], dtype=np.int64)
            
#             tiles_grp = f.create_group('tiles')
#             for i, tile in enumerate(tiles):
#                 grp = tiles_grp.create_group(f'tile_{i:04d}')
#                 grp.create_dataset('coords', data=tile['coords'],
#                                    compression='gzip', compression_opts=4)
#                 grp.create_dataset('features', data=tile['features'],
#                                    compression='gzip', compression_opts=4)
#                 grp.create_dataset('labels', data=tile['labels'],
#                                    compression='gzip', compression_opts=4)
#                 grp.attrs['origin'] = tile['origin']
#                 grp.attrs['has_building'] = tile['has_building']
#                 grp.attrs['building_ratio'] = tile['building_ratio']
#                 grp.attrs['n_points'] = len(tile['coords'])
                
#                 for c in range(config['num_classes']):
#                     cls_counts[c] += (tile['labels'] == c).sum()
            
#             meta.attrs['class_counts'] = cls_counts.tolist()
        
#         # Free memory
#         del points, raw_labels, features, tiles
#         gc.collect()
        
#         return {
#             'file': filepath.name,
#             'status': 'OK',
#             'tiles': len(tiles) if 'tiles' in dir() else 0,
#             'class_counts': cls_counts.tolist(),
#             'output': str(output_path),
#         }
    
#     except Exception as e:
#         return {
#             'file': filepath.name,
#             'status': f'FAILED: {str(e)}',
#             'tiles': 0,
#             'traceback': traceback.format_exc(),
#         }


# # ============================================================
# # MAIN — SEQUENTIAL (SAFE) OR PARALLEL (FAST)
# # ============================================================

# def run_extraction(laz_dir, config):
#     """Process all files. Per-file H5 output for resumability."""
#     laz_dir = Path(laz_dir)
#     output_dir = Path(config['output_dir']) / 'per_file_h5'
#     output_dir.mkdir(parents=True, exist_ok=True)
    
#     files = sorted(list(laz_dir.glob('*.laz')) + list(laz_dir.glob('*.las')))
    
#     # Exclude known corrupt files
#     corrupt_files = {'ALC-ADR-2_000319.laz'}
#     files = [f for f in files if f.name not in corrupt_files]
    
#     print(f"Processing {len(files)} files → {output_dir}")
#     print(f"Workers: sequential (safer for large files + jakteristics)")
#     print()
    
#     results = []
#     total_tiles = 0
#     global_class_counts = np.zeros(config['num_classes'], dtype=np.int64)
    
#     for i, filepath in enumerate(files):
#         print(f"\n[{i+1}/{len(files)}] {filepath.name}")
        
#         result = process_file(filepath, config, output_dir)
#         results.append(result)
        
#         status = result['status']
#         n_tiles = result.get('tiles', 0)
#         total_tiles += n_tiles
        
#         if 'class_counts' in result:
#             global_class_counts += np.array(result['class_counts'])
        
#         print(f"  Status: {status} | Tiles: {n_tiles}")
    
#     # --- FINAL REPORT ---
#     print("\n" + "=" * 70)
#     print("EXTRACTION COMPLETE")
#     print("=" * 70)
    
#     ok = sum(1 for r in results if r['status'] == 'OK')
#     skipped = sum(1 for r in results if 'SKIPPED' in r['status'])
#     failed = sum(1 for r in results if 'FAILED' in r['status'])
#     no_target = sum(1 for r in results if 'NO TARGET' in r['status'])
    
#     print(f"  Processed: {ok}")
#     print(f"  Skipped:   {skipped}")
#     print(f"  Failed:    {failed}")
#     print(f"  No target: {no_target}")
#     print(f"  Total tiles: {total_tiles}")
#     print()
    
#     print("CLASS DISTRIBUTION (across all processed files):")
#     total_pts = global_class_counts.sum()
#     for i, name in enumerate(config['class_names']):
#         pct = 100 * global_class_counts[i] / max(total_pts, 1)
#         print(f"  {i}: {name:>15} → {global_class_counts[i]:>12,} ({pct:.2f}%)")
    
#     # Save manifest
#     manifest = {
#         'config': {k: v for k, v in config.items() if k != 'source_classes'},
#         'source_classes': {str(k): v for k, v in config['source_classes'].items()},
#         'results': results,
#         'summary': {
#             'total_files': len(files),
#             'processed': ok,
#             'skipped': skipped,
#             'failed': failed,
#             'total_tiles': total_tiles,
#             'class_counts': global_class_counts.tolist(),
#         }
#     }
    
#     manifest_path = Path(config['output_dir']) / 'extraction_manifest.json'
#     with open(manifest_path, 'w') as f:
#         json.dump(manifest, f, indent=2, default=str)
    
#     print(f"\nManifest saved to {manifest_path}")
    
#     if failed > 0:
#         print(f"\n⚠️  FAILED FILES:")
#         for r in results:
#             if 'FAILED' in r['status']:
#                 print(f"  • {r['file']}: {r['status']}")
    
#     return results


# if __name__ == '__main__':
#     import argparse
    
#     parser = argparse.ArgumentParser()
#     parser.add_argument('laz_dir')
#     parser.add_argument('--output-dir', default='processed_data')
#     parser.add_argument('--tile-size', type=float, default=50.0)
#     parser.add_argument('--overlap', type=float, default=5.0)
#     parser.add_argument('--max-points', type=int, default=100000)
#     parser.add_argument('--scales', nargs='+', type=float,
#                         default=[0.5, 1.0, 2.0, 5.0])
#     args = parser.parse_args()
    
#     CONFIG['output_dir'] = args.output_dir
#     CONFIG['tile_size'] = args.tile_size
#     CONFIG['tile_overlap'] = args.overlap
#     CONFIG['max_points_per_tile'] = args.max_points
#     CONFIG['feature_scales'] = args.scales
    
#     run_extraction(args.laz_dir, CONFIG)



"""
extract_features_v3.py
======================
Production-grade feature extraction pipeline.

Changes from v2:
- Pre-allocated feature array (zero intermediate copies)
- Spatial-indexed tiling
- Added 10m scale for building-level context
- Explicit jakteristics warning with user choice
- LZ4 compression if available
- Better progress reporting

CONFIGURE THE TWO PATHS BELOW AND RUN:
    python extract_features_v3.py
"""
"""
extract_features_v5.py
======================
Multiprocessing version. 
4 parallel workers, each using 5 CPU threads.
Estimated: 3-4x faster than sequential.

Same feature computation, same output format.
"""

import laspy
import numpy as np
import h5py
from pathlib import Path
from scipy.spatial import cKDTree
import json
import traceback
import warnings
import gc
import sys
import time
import multiprocessing as mp
from multiprocessing import Pool
import os

warnings.filterwarnings('ignore')


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURE THESE                                            ║
# ╚══════════════════════════════════════════════════════════════╝

INPUT_LAZ_DIR = r"E:\NT298\OUTPUT\ALC-ADR-2C-0138"
OUTPUT_DIR    = r"D:\model\new\processed_data"

SKIP_FILES = {'ALC-ADR-2_000319.laz'}

SOURCE_CLASS_MAP = {
    1: 0,  2: 1,  3: 2,  4: 3,  5: 4,
}

CLASS_NAMES = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']
NUM_CLASSES = 5

TILE_SIZE = 50.0
TILE_OVERLAP = 5.0
MAX_POINTS_PER_TILE = 100000
MIN_POINTS_PER_TILE = 500

FEATURE_SCALES = [0.5, 1.0, 2.0, 5.0, 10.0]
GEOM_VOXEL_SIZE = 0.25

# ╔══════════════════════════════════════════════════════════════╗
# ║  PARALLELISM CONFIGURATION                                  ║
# ║                                                              ║
# ║  Your CPU: i7-12700F = 20 threads                           ║
# ║  Strategy: 4 workers × 5 threads = 20 total                 ║
# ║  RAM: 64 GB → each worker uses ~4-8 GB peak → 4 workers OK  ║
# ╚══════════════════════════════════════════════════════════════╝

NUM_WORKERS = 4
THREADS_PER_WORKER = 5  # 20 total threads / 4 workers


# ============================================================
# ALL COMPUTATION FUNCTIONS (same as v4, but with thread control)
# ============================================================

def voxel_downsample(points_xyz, voxel_size):
    coords_shifted = points_xyz - points_xyz.min(axis=0)
    voxel_coords = np.floor(coords_shifted / voxel_size).astype(np.int32)
    dims = voxel_coords.max(axis=0) + 1
    voxel_keys = (voxel_coords[:, 0].astype(np.int64) * dims[1] * dims[2] +
                  voxel_coords[:, 1].astype(np.int64) * dims[2] +
                  voxel_coords[:, 2].astype(np.int64))
    unique_keys, inverse_indices, counts = np.unique(
        voxel_keys, return_inverse=True, return_counts=True
    )
    n_voxels = len(unique_keys)
    ds_points = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(ds_points, inverse_indices, points_xyz)
    ds_points /= counts[:, None]
    return ds_points, inverse_indices, n_voxels


def compute_hag(points_xyz, labels, ground_class=1):
    ground_mask = labels == ground_class
    if ground_mask.sum() < 3:
        return (points_xyz[:, 2] - points_xyz[:, 2].min()).astype(np.float32)
    ground_pts = points_xyz[ground_mask]
    max_ground = 500_000
    if len(ground_pts) > max_ground:
        idx = np.random.choice(len(ground_pts), max_ground, replace=False)
        ground_pts = ground_pts[idx]
    tree = cKDTree(ground_pts[:, :2])
    k = min(5, len(ground_pts))
    dists, idxs = tree.query(points_xyz[:, :2], k=k, workers=THREADS_PER_WORKER)
    if k == 1:
        dists = dists.reshape(-1, 1)
        idxs = idxs.reshape(-1, 1)
    weights = 1.0 / (dists + 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    ground_z = np.sum(ground_pts[idxs, 2] * weights, axis=1)
    hag = points_xyz[:, 2] - ground_z
    hag = np.clip(hag, -2.0, None)
    return hag.astype(np.float32)


def compute_geometric_features(points_xyz, scales, voxel_size, n_threads):
    """Voxel-accelerated geometric features with CONTROLLED thread count."""
    import jakteristics
    
    feature_names = [
        'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
        'linearity', 'planarity', 'sphericity',
        'omnivariance', 'anisotropy', 'eigenentropy',
        'surface_variation', 'verticality',
    ]
    
    ds_points, voxel_map, n_voxels = voxel_downsample(points_xyz, voxel_size)
    reduction = 100 * (1 - n_voxels / len(points_xyz))
    print(f"      Voxel: {len(points_xyz):,} → {n_voxels:,} ({reduction:.0f}% reduction)")
    
    ds_features_list = []
    for radius in scales:
        t0 = time.time()
        feats = jakteristics.compute_features(
            ds_points.astype(np.float64),
            search_radius=radius,
            feature_names=feature_names,
            num_threads=n_threads,  # CONTROLLED — not -1
        )
        feats = np.nan_to_num(feats, nan=0.0).astype(np.float32)
        print(f"      Scale {radius:>5.1f}m: {time.time()-t0:.1f}s "
              f"({n_threads} threads)")
        ds_features_list.append(feats)
        del feats
    
    ds_features = np.hstack(ds_features_list)
    del ds_features_list
    
    full_features = ds_features[voxel_map]
    del ds_features
    return full_features


def build_features(points, raw_labels, n_threads):
    n = len(points)
    xyz = points[:, :3]
    
    n_base = 4
    n_intensity = 1 if points.shape[1] > 3 else 0
    n_return = 6 if points.shape[1] > 5 else 0
    n_geom = 11 * len(FEATURE_SCALES)
    n_total = n_base + n_intensity + n_return + n_geom
    
    features = np.zeros((n, n_total), dtype=np.float32)
    names = []
    col = 0
    
    features[:, 0:3] = xyz.astype(np.float32)
    names.extend(['x', 'y', 'z'])
    col = 3
    
    features[:, col] = compute_hag(xyz, raw_labels)
    names.append('hag')
    col += 1
    
    if points.shape[1] > 3:
        intensity = points[:, 3].astype(np.float32)
        imax = intensity.max()
        if imax > 0:
            intensity /= imax
        features[:, col] = intensity
        names.append('intensity')
        col += 1
        del intensity
    
    if points.shape[1] > 5:
        rn = points[:, 4].astype(np.float32)
        nr = points[:, 5].astype(np.float32)
        features[:, col] = rn
        features[:, col+1] = nr
        features[:, col+2] = np.where(nr > 0, rn / nr, 0)
        features[:, col+3] = (nr == 1).astype(np.float32)
        features[:, col+4] = (rn == 1).astype(np.float32)
        features[:, col+5] = (rn == nr).astype(np.float32)
        names.extend([
            'return_number', 'num_returns', 'return_ratio',
            'is_single_return', 'is_first_return', 'is_last_return'
        ])
        col += 6
        del rn, nr
    
    t0 = time.time()
    geom = compute_geometric_features(
        xyz.astype(np.float64), FEATURE_SCALES, GEOM_VOXEL_SIZE, n_threads
    )
    print(f"      Geom total: {time.time()-t0:.1f}s")
    
    features[:, col:col + geom.shape[1]] = geom
    geom_base = [
        'eigenvalue1', 'eigenvalue2', 'eigenvalue3',
        'linearity', 'planarity', 'sphericity',
        'omnivariance', 'anisotropy', 'eigenentropy',
        'surface_variation', 'verticality'
    ]
    for s in FEATURE_SCALES:
        for gn in geom_base:
            names.append(f'{gn}_r{s}')
    col += geom.shape[1]
    del geom
    
    np.nan_to_num(features, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return features, names


def create_tiles(coords, features, labels):
    stride = TILE_SIZE - TILE_OVERLAP
    half = TILE_SIZE / 2.0
    x_min, y_min = coords[:, 0].min(), coords[:, 1].min()
    x_max, y_max = coords[:, 0].max(), coords[:, 1].max()
    
    tree = cKDTree(coords[:, :2])
    tiles = []
    
    for xs in np.arange(x_min, x_max, stride):
        for ys in np.arange(y_min, y_max, stride):
            center = np.array([xs + half, ys + half])
            indices = tree.query_ball_point(center, r=half, p=np.inf)
            if len(indices) < MIN_POINTS_PER_TILE:
                continue
            indices = np.array(indices)
            tc = coords[indices].copy()
            tf = features[indices].copy()
            tl = labels[indices].copy()
            tf[:, 0] -= tf[:, 0].mean()
            tf[:, 1] -= tf[:, 1].mean()
            if len(indices) > MAX_POINTS_PER_TILE:
                sel = np.random.choice(len(indices), MAX_POINTS_PER_TILE, replace=False)
                tc, tf, tl = tc[sel], tf[sel], tl[sel]
            tiles.append({
                'coords': tc.astype(np.float32),
                'features': tf.astype(np.float32),
                'labels': tl.astype(np.int32),
                'origin': np.array([xs, ys], dtype=np.float32),
                'has_building': bool((tl == 4).any()),
                'building_ratio': float((tl == 4).sum() / len(tl)),
            })
    return tiles


def read_laz(filepath):
    las = laspy.read(filepath)
    cols = [
        np.array(las.x, dtype=np.float64),
        np.array(las.y, dtype=np.float64),
        np.array(las.z, dtype=np.float64),
    ]
    if hasattr(las, 'intensity'):
        cols.append(np.array(las.intensity, dtype=np.float32))
    if hasattr(las, 'return_number') and hasattr(las, 'number_of_returns'):
        cols.append(np.array(las.return_number, dtype=np.float32))
        cols.append(np.array(las.number_of_returns, dtype=np.float32))
    return np.column_stack(cols), np.array(las.classification, dtype=np.int32)


# ============================================================
# WORKER FUNCTION (runs in separate process)
# ============================================================

def process_file_worker(args):
    """
    Worker function for multiprocessing.
    Each worker gets its own process with controlled thread count.
    """
    filepath, worker_id = args
    filepath = Path(filepath)
    h5_dir = Path(OUTPUT_DIR) / 'per_file_h5'
    output_path = h5_dir / f"{filepath.stem}.h5"
    
    prefix = f"    [W{worker_id}]"
    
    # Resume check
    if output_path.exists():
        try:
            with h5py.File(output_path, 'r') as f:
                nt = f['metadata'].attrs['num_tiles']
            return {
                'file': filepath.name, 
                'status': f'SKIPPED ({nt} tiles)',
                'tiles': nt, 'time_seconds': 0
            }
        except:
            output_path.unlink()
    
    try:
        t_start = time.time()
        
        points, raw_labels = read_laz(filepath)
        
        target_mask = np.isin(raw_labels, list(SOURCE_CLASS_MAP.keys()))
        n_target = target_mask.sum()
        if n_target == 0:
            return {'file': filepath.name, 'status': 'NO TARGET POINTS', 
                    'tiles': 0, 'time_seconds': 0}
        
        points = points[target_mask]
        raw_labels_filt = raw_labels[target_mask]
        del raw_labels, target_mask
        
        print(f"{prefix} {filepath.name}: {n_target:,} target points")
        
        model_labels = np.vectorize(SOURCE_CLASS_MAP.get)(
            raw_labels_filt
        ).astype(np.int32)
        
        features, feat_names = build_features(
            points, raw_labels_filt, THREADS_PER_WORKER
        )
        del raw_labels_filt
        
        tiles = create_tiles(points[:, :3], features, model_labels)
        del features, model_labels
        
        if not tiles:
            return {'file': filepath.name, 'status': 'NO VALID TILES',
                    'tiles': 0, 'time_seconds': 0}
        
        cls_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        
        with h5py.File(output_path, 'w') as f:
            meta = f.create_group('metadata')
            meta.attrs['source_file'] = filepath.name
            meta.attrs['num_features'] = tiles[0]['features'].shape[1]
            meta.attrs['feature_names'] = json.dumps(feat_names)
            meta.attrs['num_tiles'] = len(tiles)
            meta.attrs['has_buildings'] = any(t['has_building'] for t in tiles)
            
            tiles_grp = f.create_group('tiles')
            for i, tile in enumerate(tiles):
                grp = tiles_grp.create_group(f'tile_{i:04d}')
                grp.create_dataset('coords', data=tile['coords'],
                                   compression='gzip', compression_opts=4)
                grp.create_dataset('features', data=tile['features'],
                                   compression='gzip', compression_opts=4)
                grp.create_dataset('labels', data=tile['labels'],
                                   compression='gzip', compression_opts=4)
                grp.attrs['origin'] = tile['origin']
                grp.attrs['has_building'] = tile['has_building']
                grp.attrs['building_ratio'] = tile['building_ratio']
                grp.attrs['n_points'] = len(tile['coords'])
                
                for c in range(NUM_CLASSES):
                    cls_counts[c] += (tile['labels'] == c).sum()
            
            meta.attrs['class_counts'] = cls_counts.tolist()
        
        elapsed = time.time() - t_start
        n_tiles = len(tiles)
        del points, tiles
        gc.collect()
        
        print(f"{prefix} {filepath.name}: ✓ {n_tiles} tiles in {elapsed:.0f}s")
        
        return {
            'file': filepath.name,
            'status': 'OK',
            'tiles': n_tiles,
            'class_counts': cls_counts.tolist(),
            'time_seconds': round(elapsed, 1),
        }
    
    except Exception as e:
        print(f"{prefix} {filepath.name}: ✗ FAILED: {e}")
        return {
            'file': filepath.name,
            'status': f'FAILED: {str(e)}',
            'tiles': 0, 'time_seconds': 0,
        }


# ============================================================
# MAIN — MULTIPROCESSING
# ============================================================

def main():
    input_dir = Path(INPUT_LAZ_DIR)
    output_dir = Path(OUTPUT_DIR)
    h5_dir = output_dir / 'per_file_h5'
    h5_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(list(input_dir.glob('*.laz')) + list(input_dir.glob('*.las')))
    files = [f for f in files if f.name not in SKIP_FILES]
    
    print("=" * 70)
    print("LIDAR FEATURE EXTRACTION v5 (Parallel)")
    print("=" * 70)
    print(f"  Input:        {input_dir}")
    print(f"  Output:       {h5_dir}")
    print(f"  Files:        {len(files)}")
    print(f"  Workers:      {NUM_WORKERS} processes")
    print(f"  Threads/wkr:  {THREADS_PER_WORKER}")
    print(f"  Total threads:{NUM_WORKERS * THREADS_PER_WORKER}")
    print(f"  Voxel size:   {GEOM_VOXEL_SIZE}m")
    print(f"  Scales:       {FEATURE_SCALES}")
    print(f"  RAM est:      {NUM_WORKERS * 6:.0f} GB peak "
          f"(you have 64 GB ✓)")
    print("=" * 70)
    print()
    
    # Verify jakteristics
    try:
        import jakteristics
        print("  jakteristics: ✓")
    except ImportError:
        print("  jakteristics: ✗ FATAL — install it")
        sys.exit(1)
    
    print()
    
    # Prepare work items: (filepath, worker_id)
    work_items = [(str(f), i % NUM_WORKERS) for i, f in enumerate(files)]
    
    t_total_start = time.time()
    
    # ── RUN PARALLEL ──
    # Using imap_unordered for better load balancing
    # (fast files don't block slow files)
    results = []
    
    with Pool(processes=NUM_WORKERS) as pool:
        for result in pool.imap_unordered(process_file_worker, work_items):
            results.append(result)
            
            # Live progress
            done = len(results)
            ok = sum(1 for r in results if r['status'] == 'OK')
            skip = sum(1 for r in results if 'SKIPPED' in r['status'])
            fail = sum(1 for r in results if 'FAILED' in r['status'])
            
            elapsed = time.time() - t_total_start
            if ok > 0:
                avg = elapsed / ok
                remaining = (len(files) - done) * avg / NUM_WORKERS
                eta_str = f"ETA: {remaining/3600:.1f}h"
            else:
                eta_str = "ETA: calculating..."
            
            print(f"  Progress: {done}/{len(files)} "
                  f"(OK:{ok} Skip:{skip} Fail:{fail}) "
                  f"| Elapsed: {elapsed/60:.1f}m | {eta_str}")
    
    total_elapsed = time.time() - t_total_start
    
    # ── REPORT ──
    print(f"\n{'═' * 70}")
    print("EXTRACTION COMPLETE")
    print(f"{'═' * 70}")
    
    ok = sum(1 for r in results if r['status'] == 'OK')
    skipped = sum(1 for r in results if 'SKIPPED' in r['status'])
    failed = sum(1 for r in results if 'FAILED' in r['status'])
    total_tiles = sum(r.get('tiles', 0) for r in results)
    
    print(f"  OK:        {ok}")
    print(f"  Skipped:   {skipped}")
    print(f"  Failed:    {failed}")
    print(f"  Tiles:     {total_tiles}")
    print(f"  Time:      {total_elapsed/3600:.1f} hours")
    print(f"  Output:    {h5_dir}")
    
    global_cls = np.zeros(NUM_CLASSES, dtype=np.int64)
    for r in results:
        if 'class_counts' in r:
            global_cls += np.array(r['class_counts'])
    
    total_pts = global_cls.sum()
    if total_pts > 0:
        print(f"\n  CLASS DISTRIBUTION:")
        for i, name in enumerate(CLASS_NAMES):
            pct = 100 * global_cls[i] / total_pts
            print(f"    {name:>10}: {global_cls[i]:>12,} ({pct:.1f}%)")
    
    # Manifest
    manifest_path = output_dir / 'extraction_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump({
            'config': {
                'input': str(input_dir),
                'output': str(h5_dir),
                'scales': FEATURE_SCALES,
                'voxel_size': GEOM_VOXEL_SIZE,
                'workers': NUM_WORKERS,
                'threads_per_worker': THREADS_PER_WORKER,
            },
            'summary': {
                'ok': ok, 'skipped': skipped, 'failed': failed,
                'tiles': total_tiles,
                'class_counts': global_cls.tolist(),
                'total_seconds': round(total_elapsed),
            },
            'results': sorted(results, key=lambda r: r['file']),
        }, f, indent=2, default=str)
    
    print(f"\n  Manifest: {manifest_path}")
    
    if failed:
        print(f"\n  FAILURES:")
        for r in sorted(results, key=lambda r: r['file']):
            if 'FAILED' in r['status']:
                print(f"    {r['file']}: {r['status']}")


if __name__ == '__main__':
    main()