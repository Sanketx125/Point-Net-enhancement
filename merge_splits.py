"""
merge_splits.py
===============
Merges per-file H5s into train.h5, val.h5, test.h5

RUN AFTER extraction completes:
    python merge_splits.py
"""

import h5py
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
import time

# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURE                                                  ║
# ╚══════════════════════════════════════════════════════════════╝

H5_INPUT_DIR = r"D:\model\new\processed_data\per_file_h5"
OUTPUT_DIR   = r"D:\model\new\processed_data"

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED = 42

CLASS_NAMES = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']
NUM_CLASSES = 5


def main():
    h5_dir = Path(H5_INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Find all valid H5 files ──
    h5_files = sorted(h5_dir.glob('*.h5'))
    print(f"Found {len(h5_files)} H5 files")

    # ── Categorize: has buildings or not ──
    files_with_buildings = []
    files_without_buildings = []
    file_info = {}

    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, 'r') as f:
                meta = f['metadata']
                n_tiles = int(meta.attrs.get('num_tiles', 0))
                has_bldg = bool(meta.attrs.get('has_buildings', False))
                cls_counts = list(meta.attrs.get('class_counts', [0]*NUM_CLASSES))

            if n_tiles == 0:
                continue

            file_info[h5_path.name] = {
                'path': h5_path,
                'tiles': n_tiles,
                'has_buildings': has_bldg,
                'class_counts': cls_counts,
            }

            if has_bldg:
                files_with_buildings.append(h5_path)
            else:
                files_without_buildings.append(h5_path)

        except Exception as e:
            print(f"  WARNING: Skipping {h5_path.name}: {e}")

    total_files = len(files_with_buildings) + len(files_without_buildings)
    total_tiles = sum(info['tiles'] for info in file_info.values())

    print(f"\nValid files: {total_files}")
    print(f"  With buildings:    {len(files_with_buildings)}")
    print(f"  Without buildings: {len(files_without_buildings)}")
    print(f"  Total tiles:       {total_tiles}")

    # ── Stratified split ──
    np.random.seed(SEED)

    def split_list(lst):
        perm = np.random.permutation(len(lst))
        n_train = int(len(lst) * TRAIN_RATIO)
        n_val = int(len(lst) * VAL_RATIO)
        return (
            [lst[i] for i in perm[:n_train]],
            [lst[i] for i in perm[n_train:n_train + n_val]],
            [lst[i] for i in perm[n_train + n_val:]],
        )

    b_train, b_val, b_test = split_list(files_with_buildings)
    nb_train, nb_val, nb_test = split_list(files_without_buildings)

    splits = {
        'train': b_train + nb_train,
        'val':   b_val + nb_val,
        'test':  b_test + nb_test,
    }

    print("\nSplit allocation:")
    for name, flist in splits.items():
        n_bldg = sum(1 for f in flist if f in files_with_buildings)
        n_tiles = sum(file_info[f.name]['tiles'] for f in flist)
        print(f"  {name:>5}: {len(flist)} files "
              f"({n_bldg} with buildings), "
              f"{n_tiles} tiles")

    # ── Save split info ──
    split_info = {
        name: {
            'files': [f.name for f in flist],
            'num_files': len(flist),
            'num_tiles': sum(file_info[f.name]['tiles'] for f in flist),
            'files_with_buildings': sum(
                1 for f in flist if f in files_with_buildings
            ),
        }
        for name, flist in splits.items()
    }
    with open(out_dir / 'split_info.json', 'w') as f:
        json.dump(split_info, f, indent=2)

    # ── Merge into 3 H5 files ──
    for split_name, source_files in splits.items():
        output_path = out_dir / f'{split_name}.h5'

        # Skip if already exists and is complete
        if output_path.exists():
            try:
                with h5py.File(output_path, 'r') as f:
                    existing_tiles = f['metadata'].attrs.get('total_tiles', 0)
                expected_tiles = sum(
                    file_info[sf.name]['tiles'] for sf in source_files
                )
                if existing_tiles == expected_tiles:
                    print(f"\n{split_name}.h5 already complete "
                          f"({existing_tiles} tiles). Skipping.")
                    continue
            except:
                pass
            output_path.unlink()

        print(f"\nCreating {split_name}.h5...")
        t0 = time.time()

        global_tile_idx = 0
        split_class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        num_features = None

        with h5py.File(output_path, 'w') as out_f:
            tiles_grp = out_f.create_group('tiles')

            for fi, src_path in enumerate(source_files):
                info = file_info[src_path.name]

                if (fi + 1) % 20 == 0 or fi == 0:
                    print(f"  [{fi+1}/{len(source_files)}] "
                          f"{src_path.name} ({info['tiles']} tiles)")

                with h5py.File(src_path, 'r') as src_f:
                    if num_features is None and 'metadata' in src_f:
                        num_features = int(
                            src_f['metadata'].attrs.get('num_features', 0)
                        )

                    src_tiles = src_f['tiles']
                    for tile_key in sorted(src_tiles.keys()):
                        src_tile = src_tiles[tile_key]

                        new_key = f'tile_{global_tile_idx:06d}'
                        grp = tiles_grp.create_group(new_key)

                        # Copy data
                        for ds_name in ['coords', 'features', 'labels']:
                            if ds_name in src_tile:
                                data = src_tile[ds_name][:]
                                grp.create_dataset(
                                    ds_name, data=data,
                                    compression='gzip',
                                    compression_opts=4
                                )

                        # Copy attributes
                        for attr_name in src_tile.attrs:
                            grp.attrs[attr_name] = src_tile.attrs[attr_name]
                        grp.attrs['source_file'] = src_path.name

                        # Class counts
                        labels = src_tile['labels'][:]
                        for c in range(NUM_CLASSES):
                            split_class_counts[c] += (labels == c).sum()

                        global_tile_idx += 1

            # ── Metadata ──
            meta = out_f.create_group('metadata')
            meta.attrs['split'] = split_name
            meta.attrs['total_tiles'] = global_tile_idx
            meta.attrs['num_features'] = num_features or 0
            meta.attrs['num_classes'] = NUM_CLASSES
            meta.attrs['class_names'] = json.dumps(CLASS_NAMES)
            meta.attrs['class_counts'] = split_class_counts.tolist()
            meta.attrs['total_points'] = int(split_class_counts.sum())

            # Class weights (inverse frequency)
            weights = 1.0 / (split_class_counts.astype(np.float64) + 1)
            weights = weights / weights.sum() * NUM_CLASSES
            meta.attrs['class_weights'] = weights.tolist()

            # Feature names from source
            try:
                with h5py.File(source_files[0], 'r') as src_f:
                    if 'feature_names' in src_f['metadata'].attrs:
                        meta.attrs['feature_names'] = \
                            src_f['metadata'].attrs['feature_names']
            except:
                pass

        elapsed = time.time() - t0
        file_size = output_path.stat().st_size / 1e9
        total_pts = split_class_counts.sum()

        print(f"\n  {split_name}.h5 complete:")
        print(f"    Tiles:    {global_tile_idx}")
        print(f"    Points:   {total_pts:,}")
        print(f"    Size:     {file_size:.2f} GB")
        print(f"    Time:     {elapsed:.0f}s")
        print(f"    Classes:")
        for i, name in enumerate(CLASS_NAMES):
            pct = 100 * split_class_counts[i] / max(total_pts, 1)
            print(f"      {name:>10}: {split_class_counts[i]:>12,} ({pct:.1f}%)")
        print(f"    Weights: {[f'{w:.3f}' for w in weights]}")

    print(f"\n{'═' * 60}")
    print("MERGE COMPLETE")
    print(f"{'═' * 60}")
    print(f"  {out_dir / 'train.h5'}")
    print(f"  {out_dir / 'val.h5'}")
    print(f"  {out_dir / 'test.h5'}")
    print(f"  {out_dir / 'split_info.json'}")


if __name__ == '__main__':
    main()