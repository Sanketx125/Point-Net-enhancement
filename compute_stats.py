"""
compute_stats.py
================
Compute per-feature mean and std from training data.
Saves to stats.json. Used by dataset.py for normalization.

RUN ONCE:
    cd D:\model\new\training
    python compute_stats.py
"""

import h5py
import numpy as np
import json
from pathlib import Path

TRAIN_H5 = r'D:\model\new\processed_data\train.h5'
OUTPUT = r'D:\model\new\processed_data\feature_stats.json'

# Number of tiles to sample (don't need ALL 3806 — 
# 200 random tiles gives stable statistics)
SAMPLE_TILES = 200
# Points to sample per tile (10K from each)
SAMPLE_POINTS_PER_TILE = 10000


def compute_stats():
    print(f"Computing feature statistics from {TRAIN_H5}")
    
    with h5py.File(TRAIN_H5, 'r') as f:
        total_tiles = int(f['metadata'].attrs['total_tiles'])
        num_features = int(f['metadata'].attrs['num_features'])
        
        print(f"  Total tiles: {total_tiles}")
        print(f"  Features: {num_features}")
        print(f"  Sampling {SAMPLE_TILES} tiles × {SAMPLE_POINTS_PER_TILE} points")
        
        # Randomly select tiles
        np.random.seed(42)
        tile_indices = np.random.choice(
            total_tiles, min(SAMPLE_TILES, total_tiles), replace=False
        )
        
        # Collect samples
        all_features = []
        
        for i, idx in enumerate(tile_indices):
            key = f'tile_{idx:06d}'
            features = f['tiles'][key]['features'][:].astype(np.float32)
            
            # Random subsample within tile
            n = len(features)
            if n > SAMPLE_POINTS_PER_TILE:
                sel = np.random.choice(n, SAMPLE_POINTS_PER_TILE, replace=False)
                features = features[sel]
            
            all_features.append(features)
            
            if (i + 1) % 50 == 0:
                print(f"    [{i+1}/{len(tile_indices)}]")
        
        # Stack all sampled features
        all_features = np.vstack(all_features)  # (N_total, 66)
        print(f"\n  Total sample points: {len(all_features):,}")
        
        # Compute mean and std per feature
        mean = np.mean(all_features, axis=0)
        std = np.std(all_features, axis=0)
        
        # Prevent division by zero (constant features get std=1)
        std[std < 1e-6] = 1.0
        
        # Also compute min/max for debugging
        feat_min = np.min(all_features, axis=0)
        feat_max = np.max(all_features, axis=0)
        
        # Get feature names
        feat_names = json.loads(f['metadata'].attrs.get('feature_names', '[]'))
    
    # Print report — this shows WHY NaN happened
    print(f"\n  {'Feature':<30} {'Mean':>12} {'Std':>12} "
          f"{'Min':>12} {'Max':>12} {'Problem?':>10}")
    print(f"  {'─'*30} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*10}")
    
    for i in range(num_features):
        name = feat_names[i] if i < len(feat_names) else f'feat_{i}'
        
        # Flag features that will overflow float16 (max 65504)
        problem = ''
        if abs(feat_max[i]) > 65504 or abs(feat_min[i]) > 65504:
            problem = '⚠ FP16 OVF'
        elif abs(feat_max[i]) > 1000:
            problem = '⚠ LARGE'
        
        print(f"  {name:<30} {mean[i]:>12.2f} {std[i]:>12.2f} "
              f"{feat_min[i]:>12.2f} {feat_max[i]:>12.2f} {problem:>10}")
    
    # Save
    stats = {
        'mean': mean.tolist(),
        'std': std.tolist(),
        'min': feat_min.tolist(),
        'max': feat_max.tolist(),
        'num_features': num_features,
        'sample_size': len(all_features),
        'feature_names': feat_names,
    }
    
    with open(OUTPUT, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n  Stats saved to {OUTPUT}")
    print(f"\n  Features that would overflow float16:")
    overflow_count = 0
    for i in range(num_features):
        name = feat_names[i] if i < len(feat_names) else f'feat_{i}'
        if abs(feat_max[i]) > 65504 or abs(feat_min[i]) > 65504:
            print(f"    {name}: max={feat_max[i]:.0f}")
            overflow_count += 1
    
    if overflow_count > 0:
        print(f"\n  {overflow_count} features overflow float16.")
        print(f"  Standardization will fix this.")
    else:
        print(f"\n  No float16 overflow detected — NaN may come from loss function.")
        print(f"  Standardization still recommended for training stability.")


if __name__ == '__main__':
    compute_stats()