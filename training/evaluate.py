# """
# evaluate.py
# ===========
# Evaluate trained model on test set.
# Full confusion matrix + per-class metrics.

# USAGE:
#     cd D:\\model\\new\\training
#     python evaluate.py
# """

# import torch
# import numpy as np
# from pathlib import Path
# from torch.cuda.amp import autocast
# from torch.utils.data import DataLoader
# import json
# import sys

# from dataset import LiDARH5Dataset
# from model import PointNet2SSG


# # ╔══════════════════════════════════════════════════════════════╗
# # ║  CONFIGURE                                                  ║
# # ╚══════════════════════════════════════════════════════════════╝

# TEST_H5    = r'D:\model\new\processed_data\test.h5'
# MODEL_PATH = r'D:\model\new\checkpoints\best_building.pth'
# BATCH_SIZE = 4
# NUM_POINTS = 8192
# NUM_WORKERS = 2

# CLASS_NAMES = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']


# def evaluate():
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
#     # ── Load checkpoint ──
#     print(f"Loading model: {MODEL_PATH}")
#     ckpt = torch.load(MODEL_PATH, map_location=device)
    
#     num_features = ckpt.get('num_features', 66)
#     num_classes = ckpt.get('num_classes', 5)
    
#     print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
#     print(f"  Training Building IoU: {ckpt.get('building_iou', '?')}")
#     print(f"  Training mIoU: {ckpt.get('miou', '?')}")
    
#     # ── Dataset ──
#     print(f"\nLoading test data: {TEST_H5}")
#     test_ds = LiDARH5Dataset(
#         TEST_H5, num_points=NUM_POINTS, augment=False
#     )
    
#     test_loader = DataLoader(
#         test_ds,
#         batch_size=BATCH_SIZE,
#         shuffle=False,
#         num_workers=NUM_WORKERS,
#         pin_memory=True,
#     )
    
#     # ── Model ──
#     model = PointNet2SSG(
#         num_features=num_features,
#         num_classes=num_classes,
#     ).to(device)
    
#     model.load_state_dict(ckpt['model_state_dict'])
#     model.eval()
    
#     # ── Evaluate ──
#     print(f"\nEvaluating on {len(test_ds)} tiles...")
    
#     num_cls = num_classes
#     confusion = np.zeros((num_cls, num_cls), dtype=np.int64)
    
#     with torch.no_grad():
#         for batch_idx, (coords, features, labels) in enumerate(test_loader):
#             coords = coords.to(device, non_blocking=True)
#             features = features.to(device, non_blocking=True)
            
#             with autocast():
#                 logits = model(coords, features)
            
#             preds = logits.argmax(dim=-1).cpu().numpy().flatten()
#             targets = labels.numpy().flatten()
            
#             # Confusion matrix
#             valid = (targets >= 0) & (targets < num_cls)
#             idx = targets[valid] * num_cls + preds[valid]
#             counts = np.bincount(idx, minlength=num_cls ** 2)
#             confusion += counts.reshape(num_cls, num_cls)
            
#             if (batch_idx + 1) % 50 == 0:
#                 print(f"  [{batch_idx+1}/{len(test_loader)}]")
    
#     # ── Results ──
#     print(f"\n{'═' * 70}")
#     print("TEST RESULTS")
#     print(f"{'═' * 70}")
    
#     # Per-class metrics
#     print(f"\n  {'Class':>12} {'IoU':>8} {'Prec':>8} "
#           f"{'Recall':>8} {'F1':>8} {'Support':>12}")
#     print(f"  {'─'*12} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*12}")
    
#     ious = []
#     results = {}
    
#     for c in range(num_cls):
#         tp = confusion[c, c]
#         fp = confusion[:, c].sum() - tp
#         fn = confusion[c, :].sum() - tp
#         support = confusion[c, :].sum()
        
#         iou = tp / (tp + fp + fn + 1e-8)
#         prec = tp / (tp + fp + 1e-8)
#         rec = tp / (tp + fn + 1e-8)
#         f1 = 2 * prec * rec / (prec + rec + 1e-8)
        
#         ious.append(iou)
#         name = CLASS_NAMES[c]
#         flag = ' ◄' if name == 'Building' else ''
        
#         print(f"  {name:>12} {iou:>8.4f} {prec:>8.4f} "
#               f"{rec:>8.4f} {f1:>8.4f} {support:>12,}{flag}")
        
#         results[name] = {
#             'IoU': float(iou), 'Precision': float(prec),
#             'Recall': float(rec), 'F1': float(f1),
#             'Support': int(support),
#         }
    
#     miou = np.mean(ious)
#     accuracy = np.diag(confusion).sum() / (confusion.sum() + 1e-8)
    
#     print(f"  {'─'*12} {'─'*8}")
#     print(f"  {'mIoU':>12} {miou:>8.4f}")
#     print(f"  {'Accuracy':>12} {accuracy:>8.4f}")
    
#     # ── Confusion Matrix ──
#     print(f"\n  Confusion Matrix (rows=true, cols=predicted):")
#     print(f"  {'':>12}", end='')
#     for name in CLASS_NAMES:
#         print(f" {name[:6]:>8}", end='')
#     print()
    
#     for i, name in enumerate(CLASS_NAMES):
#         print(f"  {name:>12}", end='')
#         for j in range(num_cls):
#             val = confusion[i, j]
#             print(f" {val:>8,}", end='')
#         print()
    
#     # ── Key confusion pairs ──
#     bldg_total = confusion[4, :].sum()
#     hveg_total = confusion[3, :].sum()
    
#     if bldg_total > 0:
#         b2h = confusion[4, 3] / bldg_total * 100
#         print(f"\n  Building misclassified as HighVeg: "
#               f"{confusion[4, 3]:,} ({b2h:.2f}%)")
#     if hveg_total > 0:
#         h2b = confusion[3, 4] / hveg_total * 100
#         print(f"  HighVeg misclassified as Building: "
#               f"{confusion[3, 4]:,} ({h2b:.2f}%)")
    
#     # ── Save results ──
#     output_path = Path(MODEL_PATH).parent / 'test_results.json'
#     with open(output_path, 'w') as f:
#         json.dump({
#             'model': str(MODEL_PATH),
#             'test_data': TEST_H5,
#             'mIoU': float(miou),
#             'accuracy': float(accuracy),
#             'per_class': results,
#             'confusion_matrix': confusion.tolist(),
#         }, f, indent=2)
    
#     print(f"\n  Results saved: {output_path}")
    
#     # ── Verdict ──
#     building_iou = ious[4]
#     print(f"\n  {'═' * 50}")
#     if building_iou > 0.80:
#         print(f"  Building IoU {building_iou:.4f} — STRONG")
#     elif building_iou > 0.65:
#         print(f"  Building IoU {building_iou:.4f} — ACCEPTABLE")
#         print(f"  Consider: more epochs, larger building_boost, "
#               f"post-processing")
#     else:
#         print(f"  Building IoU {building_iou:.4f} — NEEDS WORK")
#         print(f"  Actions: increase building_boost, add more "
#               f"building-rich training data, tune hyperparameters")
#     print(f"  {'═' * 50}")


# if __name__ == '__main__':
#     evaluate()



"""
evaluate.py
===========
Evaluate trained model on test set.
Full confusion matrix + per-class metrics.


USAGE:
    cd D:\\model\\new\\training
    python evaluate.py
"""


import torch
import numpy as np
from pathlib import Path
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
import json
import sys


from dataset import LiDARH5Dataset
from model import PointNet2SSG


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURE                                                  ║
# ╚══════════════════════════════════════════════════════════════╝


TEST_H5    = r'D:\model\new\processed_data\test.h5'
MODEL_PATH = r'D:\model\new\checkpoints\best_building.pth'
BATCH_SIZE = 4
NUM_POINTS = 8192
NUM_WORKERS = 2


CLASS_NAMES = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']



def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ── Load checkpoint ──
    print(f"Loading model: {MODEL_PATH}")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    
    num_features = ckpt.get('num_features', 66)
    num_classes = ckpt.get('num_classes', 5)
    
    print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
    print(f"  Training Building IoU: {ckpt.get('building_iou', '?')}")
    print(f"  Training mIoU: {ckpt.get('miou', '?')}")
    
    # ── Dataset ──
    print(f"\nLoading test data: {TEST_H5}")
    test_ds = LiDARH5Dataset(
        TEST_H5, num_points=NUM_POINTS, augment=False
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    
    # ── Model ──
    model = PointNet2SSG(
        num_features=num_features,
        num_classes=num_classes,
    ).to(device)
    
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    # ── Evaluate ──
    print(f"\nEvaluating on {len(test_ds)} tiles...")
    
    num_cls = num_classes
    confusion = np.zeros((num_cls, num_cls), dtype=np.int64)
    
    with torch.no_grad():
        for batch_idx, (coords, features, labels) in enumerate(test_loader):
            coords = coords.to(device, non_blocking=True)
            features = features.to(device, non_blocking=True)
            
            with autocast():
                logits = model(coords, features)
            
            preds = logits.argmax(dim=-1).cpu().numpy().flatten()
            targets = labels.numpy().flatten()
            
            # Confusion matrix
            valid = (targets >= 0) & (targets < num_cls)
            idx = targets[valid] * num_cls + preds[valid]
            counts = np.bincount(idx, minlength=num_cls ** 2)
            confusion += counts.reshape(num_cls, num_cls)
            
            if (batch_idx + 1) % 50 == 0:
                print(f"  [{batch_idx+1}/{len(test_loader)}]")
    
    # ── Results ──
    print(f"\n{'═' * 70}")
    print("TEST RESULTS")
    print(f"{'═' * 70}")
    
    # Per-class metrics
    print(f"\n  {'Class':>12} {'IoU':>8} {'Prec':>8} "
          f"{'Recall':>8} {'F1':>8} {'Support':>12}")
    print(f"  {'─'*12} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*12}")
    
    ious = []
    results = {}
    
    for c in range(num_cls):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        support = confusion[c, :].sum()
        
        iou = tp / (tp + fp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        
        ious.append(iou)
        name = CLASS_NAMES[c]
        flag = ' ◄' if name == 'Building' else ''
        
        print(f"  {name:>12} {iou:>8.4f} {prec:>8.4f} "
              f"{rec:>8.4f} {f1:>8.4f} {support:>12,}{flag}")
        
        results[name] = {
            'IoU': float(iou), 'Precision': float(prec),
            'Recall': float(rec), 'F1': float(f1),
            'Support': int(support),
        }
    
    miou = np.mean(ious)
    accuracy = np.diag(confusion).sum() / (confusion.sum() + 1e-8)
    
    print(f"  {'─'*12} {'─'*8}")
    print(f"  {'mIoU':>12} {miou:>8.4f}")
    print(f"  {'Accuracy':>12} {accuracy:>8.4f}")
    
    # ── Confusion Matrix ──
    print(f"\n  Confusion Matrix (rows=true, cols=predicted):")
    print(f"  {'':>12}", end='')
    for name in CLASS_NAMES:
        print(f" {name[:6]:>8}", end='')
    print()
    
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:>12}", end='')
        for j in range(num_cls):
            val = confusion[i, j]
            print(f" {val:>8,}", end='')
        print()
    
    # ── Key confusion pairs ──
    bldg_total = confusion[4, :].sum()
    hveg_total = confusion[3, :].sum()
    
    if bldg_total > 0:
        b2h = confusion[4, 3] / bldg_total * 100
        print(f"\n  Building misclassified as HighVeg: "
              f"{confusion[4, 3]:,} ({b2h:.2f}%)")
    if hveg_total > 0:
        h2b = confusion[3, 4] / hveg_total * 100
        print(f"  HighVeg misclassified as Building: "
              f"{confusion[3, 4]:,} ({h2b:.2f}%)")
    
    # ── Save results ──
    output_path = Path(MODEL_PATH).parent / 'test_results.json'
    with open(output_path, 'w') as f:
        json.dump({
            'model': str(MODEL_PATH),
            'test_data': TEST_H5,
            'mIoU': float(miou),
            'accuracy': float(accuracy),
            'per_class': results,
            'confusion_matrix': confusion.tolist(),
        }, f, indent=2)
    
    print(f"\n  Results saved: {output_path}")
    
    # ── Verdict ──
    building_iou = ious[4]
    print(f"\n  {'═' * 50}")
    if building_iou > 0.80:
        print(f"  Building IoU {building_iou:.4f} — STRONG")
    elif building_iou > 0.65:
        print(f"  Building IoU {building_iou:.4f} — ACCEPTABLE")
        print(f"  Consider: more epochs, larger building_boost, "
              f"post-processing")
    else:
        print(f"  Building IoU {building_iou:.4f} — NEEDS WORK")
        print(f"  Actions: increase building_boost, add more "
              f"building-rich training data, tune hyperparameters")
    print(f"  {'═' * 50}")



if __name__ == '__main__':
    evaluate()
