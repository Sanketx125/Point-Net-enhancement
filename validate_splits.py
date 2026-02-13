"""
validate_splits.py
==================
Quick validation of merged train/val/test H5 files.
Run BEFORE training.

    python validate_splits.py
"""

import h5py
import numpy as np
import json
from pathlib import Path

OUTPUT_DIR = r"D:\model\new\processed_data"
CLASS_NAMES = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']

def validate_split(h5_path):
    """Check one split file for correctness."""
    path = Path(h5_path)
    if not path.exists():
        print(f"  ✗ {path.name}: FILE NOT FOUND")
        return False
    
    problems = []
    
    with h5py.File(path, 'r') as f:
        # Metadata
        if 'metadata' not in f:
            print(f"  ✗ {path.name}: No metadata")
            return False
        
        meta = f['metadata']
        total_tiles = int(meta.attrs.get('total_tiles', 0))
        num_features = int(meta.attrs.get('num_features', 0))
        num_classes = int(meta.attrs.get('num_classes', 0))
        class_counts = np.array(meta.attrs.get('class_counts', []))
        class_weights = np.array(meta.attrs.get('class_weights', []))
        total_points = int(meta.attrs.get('total_points', 0))
        
        if total_tiles == 0:
            problems.append("ZERO tiles")
        if num_features == 0:
            problems.append("num_features = 0")
        if num_classes != 5:
            problems.append(f"num_classes = {num_classes}, expected 5")
        
        # Verify tiles group
        if 'tiles' not in f:
            problems.append("No tiles group")
        else:
            actual_tiles = len(f['tiles'].keys())
            if actual_tiles != total_tiles:
                problems.append(
                    f"Tile count mismatch: metadata={total_tiles}, "
                    f"actual={actual_tiles}"
                )
            
            # Spot check random tiles
            n_check = min(50, actual_tiles)
            check_indices = np.random.choice(actual_tiles, n_check, replace=False)
            
            feat_dims = set()
            bad_labels = 0
            nan_count = 0
            
            for idx in check_indices:
                key = f'tile_{idx:06d}'
                if key not in f['tiles']:
                    problems.append(f"Missing tile: {key}")
                    continue
                
                grp = f['tiles'][key]
                
                # Check datasets exist
                for ds in ['coords', 'features', 'labels']:
                    if ds not in grp:
                        problems.append(f"{key}: missing {ds}")
                        continue
                
                coords = grp['coords'][:]
                features = grp['features'][:]
                labels = grp['labels'][:]
                
                # Shape consistency
                if coords.shape[0] != features.shape[0]:
                    problems.append(f"{key}: shape mismatch")
                if coords.shape[0] != labels.shape[0]:
                    problems.append(f"{key}: label shape mismatch")
                
                feat_dims.add(features.shape[1])
                
                # Label range
                if labels.min() < 0 or labels.max() >= 5:
                    bad_labels += 1
                
                # NaN check
                if np.isnan(features).any():
                    nan_count += 1
            
            if len(feat_dims) > 1:
                problems.append(f"Inconsistent feature dims: {feat_dims}")
            if bad_labels > 0:
                problems.append(f"{bad_labels} tiles with out-of-range labels")
            if nan_count > 0:
                problems.append(f"{nan_count} tiles with NaN features")
    
    # Report
    size_gb = path.stat().st_size / 1e9
    
    if problems:
        print(f"  ✗ {path.name}: ({size_gb:.2f} GB)")
        for p in problems:
            print(f"      PROBLEM: {p}")
        return False
    else:
        print(f"  ✓ {path.name}: ({size_gb:.2f} GB)")
        print(f"      Tiles:    {total_tiles}")
        print(f"      Features: {num_features}")
        print(f"      Points:   {total_points:,}")
        
        if len(class_counts) == 5:
            for i, name in enumerate(CLASS_NAMES):
                pct = 100 * class_counts[i] / max(total_points, 1)
                w = class_weights[i] if i < len(class_weights) else 0
                print(f"      {name:>10}: {class_counts[i]:>12,} "
                      f"({pct:.1f}%) weight={w:.3f}")
        
        # Building presence check
        building_pct = 100 * class_counts[4] / max(total_points, 1) if len(class_counts) == 5 else 0
        if building_pct < 1.0:
            print(f"      ⚠ LOW BUILDING %: {building_pct:.1f}%")
        
        return True


def main():
    print("=" * 60)
    print("SPLIT VALIDATION")
    print("=" * 60)
    
    all_ok = True
    total_tiles = 0
    
    for split in ['train', 'val', 'test']:
        path = Path(OUTPUT_DIR) / f'{split}.h5'
        print(f"\n  {split.upper()}:")
        ok = validate_split(path)
        if not ok:
            all_ok = False
        else:
            with h5py.File(path, 'r') as f:
                total_tiles += f['metadata'].attrs.get('total_tiles', 0)
    
    # Check split info
    split_info_path = Path(OUTPUT_DIR) / 'split_info.json'
    if split_info_path.exists():
        with open(split_info_path) as f:
            info = json.load(f)
        print(f"\n  Split info:")
        for name, data in info.items():
            print(f"    {name}: {data['num_files']} files, "
                  f"{data['num_tiles']} tiles, "
                  f"{data['files_with_buildings']} with buildings")
    
    print(f"\n  Total tiles across splits: {total_tiles}")
    print(f"  Expected total: 5454")
    
    if total_tiles != 5454:
        print(f"  ⚠ MISMATCH: expected 5454, got {total_tiles}")
        all_ok = False
    
    if all_ok:
        print(f"\n  ✓ ALL SPLITS VALID — ready for training")
        print(f"\n  OPTIONAL: Delete per-file H5s to reclaim 81 GB:")
        print(f"    rmdir /S /Q D:\\model\\new\\processed_data\\per_file_h5")
    else:
        print(f"\n  ✗ PROBLEMS FOUND — fix before training")


if __name__ == '__main__':
    main()