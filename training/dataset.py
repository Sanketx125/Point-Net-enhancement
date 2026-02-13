"""
dataset.py — v2 (WITH FEATURE NORMALIZATION)
=============================================
Fixes NaN by standardizing all features to zero mean, unit variance.
"""

import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import json
from pathlib import Path


class LiDARH5Dataset(Dataset):
    
    def __init__(self, h5_path, num_points=8192, augment=False,
                 stats_path=None):
        self.h5_path = str(h5_path)
        self.num_points = num_points
        self.augment = augment
        
        # Load normalization stats
        if stats_path is None:
            stats_path = Path(h5_path).parent / 'feature_stats.json'
        
        if Path(stats_path).exists():
            with open(stats_path) as f:
                stats = json.load(f)
            self.feat_mean = np.array(stats['mean'], dtype=np.float32)
            self.feat_std = np.array(stats['std'], dtype=np.float32)
            self.has_stats = True
        else:
            self.has_stats = False
            print(f"  ⚠ No stats at {stats_path} — run compute_stats.py!")
        
        # Read metadata
        with h5py.File(self.h5_path, 'r') as f:
            meta = f['metadata']
            self.total_tiles = int(meta.attrs['total_tiles'])
            self.num_features = int(meta.attrs['num_features'])
            self.num_classes = int(meta.attrs['num_classes'])
            self.class_names = json.loads(meta.attrs['class_names'])
            self.class_weights = np.array(
                meta.attrs['class_weights'], dtype=np.float32
            )
            self.class_counts = np.array(
                meta.attrs['class_counts'], dtype=np.int64
            )
            
            self.tile_has_building = []
            self.tile_building_ratio = []
            tiles_grp = f['tiles']
            for i in range(self.total_tiles):
                key = f'tile_{i:06d}'
                if key in tiles_grp:
                    self.tile_has_building.append(
                        bool(tiles_grp[key].attrs.get('has_building', False))
                    )
                    self.tile_building_ratio.append(
                        float(tiles_grp[key].attrs.get('building_ratio', 0.0))
                    )
                else:
                    self.tile_has_building.append(False)
                    self.tile_building_ratio.append(0.0)
        
        self._h5f = None
        
        # Summary
        n_bldg = sum(self.tile_has_building)
        total_pts = self.class_counts.sum()
        print(f"  Dataset: {Path(h5_path).name}")
        print(f"    Tiles:      {self.total_tiles}")
        print(f"    Features:   {self.num_features}")
        print(f"    Pts/sample: {self.num_points}")
        print(f"    Normalized: {'YES' if self.has_stats else 'NO ⚠'}")
        print(f"    Bldg tiles: {n_bldg}/{self.total_tiles}")
        for i, name in enumerate(self.class_names):
            pct = 100 * self.class_counts[i] / max(total_pts, 1)
            print(f"      {name:>10}: {pct:.1f}% (w={self.class_weights[i]:.3f})")
    
    def __len__(self):
        return self.total_tiles
    
    def _get_h5(self):
        """Open H5 per worker process — prevent cross-fork handle sharing."""
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else -1

        # Each worker gets its own handle, keyed by worker_id
        if not hasattr(self, '_worker_id') or self._worker_id != worker_id:
            if self._h5f is not None:
                try:
                    self._h5f.close()
                except:
                    pass
            self._h5f = h5py.File(self.h5_path, 'r')
            self._worker_id = worker_id

        return self._h5f
    
    def __getitem__(self, idx):
        f = self._get_h5()
        
        key = f'tile_{idx:06d}'
        grp = f['tiles'][key]
        
        coords = grp['coords'][:].astype(np.float32)
        features = grp['features'][:].astype(np.float32)
        labels = grp['labels'][:].astype(np.int64)
        
        n = len(coords)
        
        # Fixed-size sampling
        if n >= self.num_points:
            choice = np.random.choice(n, self.num_points, replace=False)
        else:
            choice = np.random.choice(n, self.num_points, replace=True)
        
        coords = coords[choice]
        features = features[choice]
        labels = labels[choice]
        coords -= coords.mean(axis=0)

        if self.has_stats:
            features = (features - self.feat_mean) / self.feat_std
        
        # Clamp to ±10 std (extreme outlier protection)
        features = np.clip(features, -10.0, 10.0)
        
        # Final NaN guard
        if np.isnan(features).any():
            features = np.nan_to_num(features, nan=0.0)
        
        # Augmentation
        if self.augment:
            coords, features = self._augment(coords, features)
        
        return (
            torch.from_numpy(coords),
            torch.from_numpy(features),
            torch.from_numpy(labels),
        )
    
    def _augment(self, coords, features):
        coords = coords.copy()  
        features = features.copy()
        
        # Rotation around Z
        theta = np.random.uniform(0, 2 * np.pi)
        c, s = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)
        
        x_new = coords[:, 0] * c - coords[:, 1] * s
        y_new = coords[:, 0] * s + coords[:, 1] * c
        coords[:, 0] = x_new
        coords[:, 1] = y_new
        
        # Rotate standardized feature XY
        fx = features[:, 0] * c - features[:, 1] * s
        fy = features[:, 0] * s + features[:, 1] * c
        features[:, 0] = fx
        features[:, 1] = fy
        
        # Flip X
        if np.random.random() > 0.5:
            coords[:, 0] *= -1
            features[:, 0] *= -1
        
        # Flip Y
        if np.random.random() > 0.5:
            coords[:, 1] *= -1
            features[:, 1] *= -1
        
        # Scale
        scale = np.random.uniform(0.95, 1.05)
        coords *= scale
        
        # Jitter
        coords += np.random.normal(0, 0.02, coords.shape).astype(np.float32)


        if np.random.random() > 0.7:
            n_drop = np.random.randint(1, 4)  # 1 to 3 features
            # Skip first 3 features (XYZ normals or spatial features)
            drop_cols = np.random.choice(
                range(3, features.shape[1]),  # 3, not 4 — JUSTIFY YOUR OFFSET
                size=min(n_drop, features.shape[1] - 3),
                replace=False
            )
            features[:, drop_cols] = 0

        return coords, features



    
    def __del__(self):
        if self._h5f is not None:
            try:
                self._h5f.close()
            except:
                pass
    
    def get_sampler(self):
        weights = np.ones(self.total_tiles, dtype=np.float64)
        for i in range(self.total_tiles):
            if self.tile_has_building[i]:
                weights[i] = 3.0
                if self.tile_building_ratio[i] > 0.1:
                    weights[i] = 2.0
        return WeightedRandomSampler(
            weights=weights,
            num_samples=self.total_tiles,
            replacement=True,
        )


def create_dataloaders(train_h5, val_h5, num_points=8192,
                       batch_size=4, num_workers=2):
    print("Creating datasets...")
    stats_path = Path(train_h5).parent / 'feature_stats.json'
    
    train_ds = LiDARH5Dataset(
        train_h5, num_points=num_points, augment=True,
        stats_path=stats_path
    )
    val_ds = LiDARH5Dataset(
        val_h5, num_points=num_points, augment=False,
        stats_path=stats_path
    )
    
    train_sampler = train_ds.get_sampler()
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    print(f"\n  Train: {len(train_loader)} batches")
    print(f"  Val:   {len(val_loader)} batches")
    return train_loader, val_loader, train_ds, val_ds