"""
audit_dataset.py
================
Run this FIRST. If you skip this, you'll discover data problems
50 hours into feature computation. That's TRASH workflow.
"""
import laspy
import numpy as np
from pathlib import Path
from collections import defaultdict
import json
import sys

def audit_single_file(filepath):
    """Extract metadata from one LAZ file without loading full point cloud."""
    try:
        las = laspy.read(filepath)
    except Exception as e:
        return {'error': str(e), 'file': str(filepath)}
    
    info = {
        'file': filepath.name,
        'point_count': las.header.point_count,
        'point_format': las.header.point_format.id,
        'version': f"{las.header.version.major}.{las.header.version.minor}",
        'x_range': [float(las.x.min()), float(las.x.max())],
        'y_range': [float(las.y.min()), float(las.y.max())],
        'z_range': [float(las.z.min()), float(las.z.max())],
        'has_intensity': hasattr(las, 'intensity'),
        'has_return_number': hasattr(las, 'return_number'),
        'has_number_of_returns': hasattr(las, 'number_of_returns'),
        'has_gps_time': hasattr(las, 'gps_time'),
        'has_rgb': all(hasattr(las, c) for c in ['red', 'green', 'blue']),
        'has_nir': hasattr(las, 'nir'),
    }
    
    # Class distribution
    classes, counts = np.unique(las.classification, return_counts=True)
    info['class_distribution'] = {int(c): int(n) for c, n in zip(classes, counts)}
    
    # Intensity stats
    if info['has_intensity']:
        intensity = las.intensity
        info['intensity_range'] = [int(intensity.min()), int(intensity.max())]
        info['intensity_dtype'] = str(intensity.dtype)
    
    # Return number stats
    if info['has_return_number']:
        rn = las.return_number
        info['return_number_range'] = [int(rn.min()), int(rn.max())]
        nr = las.number_of_returns
        info['number_of_returns_range'] = [int(nr.min()), int(nr.max())]
    
    # Point density estimation
    xy_area = (info['x_range'][1] - info['x_range'][0]) * \
              (info['y_range'][1] - info['y_range'][0])
    info['approx_density_per_sqm'] = round(info['point_count'] / max(xy_area, 1), 2)
    
    return info


def audit_dataset(laz_directory, output_json='dataset_audit.json'):
    """Full dataset audit. Finds problems BEFORE they waste compute."""
    laz_dir = Path(laz_directory)
    files = sorted(list(laz_dir.glob('*.laz')) + list(laz_dir.glob('*.las')))
    
    if len(files) == 0:
        print(f"FATAL: No .laz or .las files found in {laz_dir}")
        sys.exit(1)
    
    print(f"Found {len(files)} files. Auditing...\n")
    
    all_info = []
    total_points = 0
    global_class_counts = defaultdict(int)
    problems = []
    
    # YOUR TARGET CLASSES
    TARGET_CLASSES = {1, 2, 3, 4, 5}
    
    for f in files:
        info = audit_single_file(f)
        all_info.append(info)
        
        if 'error' in info:
            problems.append(f"CORRUPT FILE: {info['file']} -> {info['error']}")
            continue
        
        total_points += info['point_count']
        
        for cls, cnt in info['class_distribution'].items():
            global_class_counts[cls] += cnt
        
        # --- PROBLEM DETECTION ---
        
        # Files with zero target-class points
        target_count = sum(
            info['class_distribution'].get(c, 0) for c in TARGET_CLASSES
        )
        if target_count == 0:
            problems.append(f"USELESS FILE: {info['file']} has ZERO target class points")
        
        # Files missing buildings
        if info['class_distribution'].get(5, 0) == 0:
            problems.append(f"NO BUILDINGS: {info['file']}")
        
        # Suspiciously low point count
        if info['point_count'] < 1000:
            problems.append(f"TINY FILE: {info['file']} only {info['point_count']} points")
        
        # Missing features
        if not info['has_intensity']:
            problems.append(f"NO INTENSITY: {info['file']}")
        if not info['has_return_number']:
            problems.append(f"NO RETURN INFO: {info['file']}")
        
        # Intensity range issues (different scanners use different ranges)
        if info.get('has_intensity') and info.get('intensity_range'):
            if info['intensity_range'][1] > 65535:
                problems.append(f"INTENSITY OVERFLOW: {info['file']} max={info['intensity_range'][1]}")
    
    # --- REPORT ---
    print("=" * 70)
    print("DATASET AUDIT REPORT")
    print("=" * 70)
    print(f"Total files:  {len(files)}")
    print(f"Total points: {total_points:,}")
    print(f"Corrupt files: {sum(1 for i in all_info if 'error' in i)}")
    print()
    
    print("GLOBAL CLASS DISTRIBUTION:")
    print("-" * 40)
    class_names = {
        0: 'Default/Unclassified',
        1: 'Ground',
        2: 'Low Vegetation',
        3: 'Mid Vegetation',
        4: 'High Vegetation',
        5: 'Building',
    }
    target_total = 0
    for cls in sorted(global_class_counts.keys()):
        cnt = global_class_counts[cls]
        pct = 100 * cnt / total_points
        name = class_names.get(cls, f'Class_{cls}')
        marker = " <<<< TARGET" if cls in TARGET_CLASSES else " (WILL BE DISCARDED)"
        if cls in TARGET_CLASSES:
            target_total += cnt
        print(f"  {cls:>3} ({name:>20}): {cnt:>15,}  ({pct:>6.2f}%){marker}")
    
    discard_pct = 100 * (total_points - target_total) / total_points
    print(f"\n  Points to DISCARD (non-target): {total_points - target_total:,} ({discard_pct:.1f}%)")
    print(f"  Points to KEEP   (target):     {target_total:,} ({100-discard_pct:.1f}%)")
    
    # Class imbalance warning
    print("\nCLASS IMBALANCE ANALYSIS (target classes only):")
    print("-" * 40)
    target_counts = {c: global_class_counts.get(c, 0) for c in TARGET_CLASSES}
    max_count = max(target_counts.values()) if target_counts else 1
    for cls in sorted(TARGET_CLASSES):
        cnt = target_counts[cls]
        ratio = max_count / max(cnt, 1)
        name = class_names.get(cls, f'Class_{cls}')
        warning = " ⚠️ SEVERE IMBALANCE" if ratio > 10 else ""
        print(f"  {name:>20}: {cnt:>12,}  (ratio 1:{ratio:.1f}){warning}")
    
    if problems:
        print(f"\n⚠️  PROBLEMS FOUND: {len(problems)}")
        print("-" * 40)
        for p in problems:
            print(f"  • {p}")
    
    # Save full audit
    with open(output_json, 'w') as f:
        json.dump({
            'summary': {
                'total_files': len(files),
                'total_points': total_points,
                'target_points': target_total,
                'global_class_counts': dict(global_class_counts),
            },
            'problems': problems,
            'files': all_info
        }, f, indent=2)
    
    print(f"\nFull audit saved to {output_json}")
    return all_info, global_class_counts


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('laz_dir', help='Directory containing classified LAZ/LAS files')
    parser.add_argument('--output', default='dataset_audit.json')
    args = parser.parse_args()
    
    audit_dataset(args.laz_dir, args.output)