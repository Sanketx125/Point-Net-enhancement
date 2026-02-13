

"""
train.py — v2
==============
Changes from v1:
  - Fixed AMP deprecation warnings
  - Added NaN detection per batch
  - Auto-skip NaN batches instead of corrupting model
  - Gradient NaN detection
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import time
import json
import sys

# Local imports
from dataset import create_dataloaders
from model import PointNet2SSG, count_parameters, estimate_memory
from losses import CombinedLoss


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION                                              ║
# ╚══════════════════════════════════════════════════════════════╝

CONFIG = {
    'train_h5': r'D:\model\new\processed_data\train.h5',
    'val_h5':   r'D:\model\new\processed_data\val.h5',
    
    'num_features': 66,
    'num_classes': 5,
    'num_points': 8192,
    
    'batch_size': 4,
    'accumulation_steps': 2,
    'epochs': 100,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'lr_min': 1e-6,
    'grad_clip': 10.0,
    
    'focal_gamma': 2.0,
    'lovasz_weight': 0.5,
    'building_boost': 2.0,
    
    'num_workers': 2,
    'device': 'cuda',
    
    'checkpoint_dir': r'D:\model\new\checkpoints',
    'log_dir': r'D:\model\new\logs',
}


class MetricsTracker:
    def __init__(self, num_classes, class_names):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()
    
    def reset(self):
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )
    
    def update(self, preds, targets):
        valid = (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid]
        targets = targets[valid]
        indices = targets * self.num_classes + preds
        counts = np.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)
    
    def compute(self):
        metrics = {}
        ious = []
        
        for c in range(self.num_classes):
            tp = self.confusion[c, c]
            fp = self.confusion[:, c].sum() - tp
            fn = self.confusion[c, :].sum() - tp
            
            iou = tp / (tp + fp + fn + 1e-8)
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            
            ious.append(iou)
            name = self.class_names[c]
            metrics[f'IoU/{name}'] = iou
            metrics[f'Precision/{name}'] = precision
            metrics[f'Recall/{name}'] = recall
            metrics[f'F1/{name}'] = f1
        
        metrics['mIoU'] = np.mean(ious)
        
        correct = np.diag(self.confusion).sum()
        total = self.confusion.sum()
        metrics['accuracy'] = correct / (total + 1e-8)
        
        if self.num_classes >= 5:
            bldg_total = self.confusion[4, :].sum()
            hveg_total = self.confusion[3, :].sum()
            metrics['Confusion/bldg_as_highveg'] = (
                self.confusion[4, 3] / (bldg_total + 1e-8)
            )
            metrics['Confusion/highveg_as_bldg'] = (
                self.confusion[3, 4] / (hveg_total + 1e-8)
            )
        
        return metrics
    
    def print_report(self):
        m = self.compute()
        
        print(f"\n  {'Class':>12} {'IoU':>8} {'Prec':>8} "
              f"{'Recall':>8} {'F1':>8}")
        print(f"  {'─'*12} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
        
        for c in range(self.num_classes):
            name = self.class_names[c]
            flag = ' ◄' if name == 'Building' else ''
            print(f"  {name:>12} "
                  f"{m[f'IoU/{name}']:>8.4f} "
                  f"{m[f'Precision/{name}']:>8.4f} "
                  f"{m[f'Recall/{name}']:>8.4f} "
                  f"{m[f'F1/{name}']:>8.4f}{flag}")
        
        print(f"  {'─'*12} {'─'*8}")
        print(f"  {'mIoU':>12} {m['mIoU']:>8.4f}")
        print(f"  {'Accuracy':>12} {m['accuracy']:>8.4f}")
        
        if 'Confusion/bldg_as_highveg' in m:
            print(f"\n  Bldg→HVeg: {m['Confusion/bldg_as_highveg']*100:.2f}%")
            print(f"  HVeg→Bldg: {m['Confusion/highveg_as_bldg']*100:.2f}%")
        
        return m


def check_for_nan(tensor, name=""):
    """Check if tensor contains NaN or Inf."""
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    if has_nan or has_inf:
        print(f"  ⚠ {name}: NaN={has_nan} Inf={has_inf}")
        return True
    return False


def train():
    cfg = CONFIG
    
    if not torch.cuda.is_available():
        print("FATAL: No CUDA GPU.")
        sys.exit(1)
    
    device = torch.device(cfg['device'])
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    print("=" * 70)
    print("LIDAR CLASSIFICATION — TRAINING v2")
    print("=" * 70)
    print(f"  GPU:    {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"  Points: {cfg['num_points']}")
    print(f"  Batch:  {cfg['batch_size']}×{cfg['accumulation_steps']}"
          f"={cfg['batch_size']*cfg['accumulation_steps']} effective")
    print(f"  Epochs: {cfg['epochs']}")
    print(f"  AMP:    enabled")
    print("=" * 70)
    
    ckpt_dir = Path(cfg['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # ── Data ──
    print("\n── DATA ──")
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        cfg['train_h5'], cfg['val_h5'],
        num_points=cfg['num_points'],
        batch_size=cfg['batch_size'],
        num_workers=cfg['num_workers'],
    )
    
    class_weights = train_ds.class_weights
    class_names = train_ds.class_names
    num_features = train_ds.num_features
    
    # ── Model ──
    print("\n── MODEL ──")
    model = PointNet2SSG(
        num_features=num_features,
        num_classes=cfg['num_classes'],
    ).to(device)
    count_parameters(model)
    estimate_memory(cfg['num_points'], cfg['batch_size'], num_features)
    
    # ── Loss ──
    print("\n── LOSS ──")
    criterion = CombinedLoss(
        class_weights=class_weights,
        gamma=cfg['focal_gamma'],
        lovasz_weight=cfg['lovasz_weight'],
        building_boost=cfg['building_boost'],
    ).to(device)
    
    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['lr'],
        weight_decay=cfg['weight_decay'],
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['epochs'], eta_min=cfg['lr_min'],
    )
    
    # ── AMP (fixed deprecation) ──
    scaler = torch.amp.GradScaler('cuda')
    
    # ── TensorBoard ──
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(log_dir))
        use_tb = True
    except ImportError:
        writer = None
        use_tb = False
    
    # ── Resume ──
    start_epoch = 0
    best_building_iou = 0
    best_miou = 0
    
    resume_path = ckpt_dir / 'latest.pth'
    if resume_path.exists():
        print(f"\n  Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_building_iou = ckpt.get('best_building_iou', 0)
        best_miou = ckpt.get('best_miou', 0)
        print(f"  Epoch: {start_epoch}")
    
    # ── Train ──
    print(f"\n{'═' * 70}")
    print(f"TRAINING: Epoch {start_epoch+1} → {cfg['epochs']}")
    print(f"{'═' * 70}\n")
    
    accum = cfg['accumulation_steps']
    nan_batches_total = 0
    total_batches = len(train_loader)

    for epoch in range(start_epoch, cfg['epochs']):
        t_epoch = time.time()

        # ══════════ TRAIN ══════════
        model.train()
        train_loss_sum = 0.0
        train_steps = 0          # Count OPTIMIZER STEPS, not batches
        nan_batches_epoch = 0
        accum_loss = 0.0         # Track loss within accumulation window
        accum_count = 0          # Track valid batches within window

        optimizer.zero_grad(set_to_none=True)  # save memory on 4GB card

        for batch_idx, (coords, features, labels) in enumerate(train_loader):
            coords = coords.to(device, non_blocking=True)
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # ── Forward pass ──
            with torch.amp.autocast('cuda'):
                logits = model(coords, features)
                loss = criterion(logits, labels) / accum

            # ── NaN loss check ──
            if torch.isnan(loss) or torch.isinf(loss):
                nan_batches_epoch += 1
                if nan_batches_epoch <= 5:
                    print(f"  ⚠ NaN loss at batch {batch_idx} — skipping")
                elif nan_batches_epoch == 6:
                    print(f"  ⚠ Suppressing further NaN warnings this epoch")
            else:
                # ── Backward only on valid loss ──
                scaler.scale(loss).backward()
                accum_loss += loss.item() * accum
                accum_count += 1

            # ── Accumulation boundary OR last batch ──
            is_accum_boundary = (batch_idx + 1) % accum == 0
            is_last_batch = (batch_idx + 1) == total_batches

            if is_accum_boundary or is_last_batch:
                if accum_count > 0:
                    # Unscale ONCE
                    scaler.unscale_(optimizer)

                    # Check gradient health via norm (O(1) call, not O(P) loop)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg['grad_clip']
                    )

                    if torch.isfinite(grad_norm):
                        scaler.step(optimizer)
                    # ALWAYS call update() after unscale_(), even if step was skipped
                    scaler.update()
                    if torch.isfinite(grad_norm):
                        train_loss_sum += accum_loss
                        train_steps += 1
                else:
                    pass

                # Reset for next accumulation window
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                accum_count = 0

            # ── Progress ──
            if (batch_idx + 1) % 100 == 0:
                avg = train_loss_sum / max(train_steps, 1)
                nan_str = f' (NaN:{nan_batches_epoch})' if nan_batches_epoch else ''
                print(
                    f"  E{epoch+1} [{batch_idx+1}/{total_batches}] "
                    f"loss={avg:.4f}{nan_str}"
                )

        scheduler.step()
        avg_train_loss = train_loss_sum / max(train_steps, 1)
        nan_batches_total += nan_batches_epoch
        
        # ══════════ VALIDATE ══════════
        model.eval()
        val_loss_sum = 0
        val_batches = 0
        metrics = MetricsTracker(cfg['num_classes'], class_names)
        
        with torch.no_grad():
            for coords, features, labels in val_loader:
                coords = coords.to(device, non_blocking=True)
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                with torch.amp.autocast('cuda'):
                    logits = model(coords, features)
                    loss = criterion(logits, labels)
                
                if not torch.isnan(loss):
                    val_loss_sum += loss.item()
                    val_batches += 1
                
                preds = logits.argmax(dim=-1).cpu().numpy().flatten()
                tgts = labels.cpu().numpy().flatten()
                metrics.update(preds, tgts)
        
        avg_val_loss = val_loss_sum / max(val_batches, 1)
        epoch_time = time.time() - t_epoch
        lr = scheduler.get_last_lr()[0]
        
        # ══════════ REPORT ══════════
        print(f"\n{'━' * 70}")
        print(f"Epoch {epoch+1}/{cfg['epochs']} | {epoch_time:.0f}s | LR: {lr:.6f}"
              f"{f' | NaN batches: {nan_batches_epoch}' if nan_batches_epoch else ''}")
        print(f"  Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")
        
        epoch_metrics = metrics.print_report()
        
        building_iou = epoch_metrics.get('IoU/Building', 0)
        miou = epoch_metrics.get('mIoU', 0)
        
        # TensorBoard
        if use_tb:
            writer.add_scalar('Loss/train', avg_train_loss, epoch)
            writer.add_scalar('Loss/val', avg_val_loss, epoch)
            writer.add_scalar('LR', lr, epoch)
            writer.add_scalar('NaN_batches', nan_batches_epoch, epoch)
            for k, v in epoch_metrics.items():
                writer.add_scalar(k, v, epoch)
        
        # ══════════ CHECKPOINTS ══════════
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_building_iou': max(best_building_iou, building_iou),
            'best_miou': max(best_miou, miou),
            'config': cfg,
        }, ckpt_dir / 'latest.pth')
        
        if building_iou > best_building_iou:
            best_building_iou = building_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'building_iou': building_iou,
                'miou': miou,
                'metrics': epoch_metrics,
                'num_features': num_features,
                'num_classes': cfg['num_classes'],
                'config': cfg,
            }, ckpt_dir / 'best_building.pth')
            print(f"\n  ★ BEST Building IoU: {building_iou:.4f}")
        
        if miou > best_miou:
            best_miou = miou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'building_iou': building_iou,
                'miou': miou,
                'metrics': epoch_metrics,
                'num_features': num_features,
                'num_classes': cfg['num_classes'],
                'config': cfg,
            }, ckpt_dir / 'best_miou.pth')
            print(f"  ★ BEST mIoU: {miou:.4f}")
        
        print(f"{'━' * 70}\n")
    
    if use_tb:
        writer.close()
    
    print(f"\n{'═' * 70}")
    print("TRAINING COMPLETE")
    print(f"{'═' * 70}")
    print(f"  Best Building IoU: {best_building_iou:.4f}")
    print(f"  Best mIoU:         {best_miou:.4f}")
    print(f"  Total NaN batches: {nan_batches_total}")
    print(f"  Checkpoints:       {ckpt_dir}")
    print(f"\n  Next: python evaluate.py")


if __name__ == '__main__':
    train()