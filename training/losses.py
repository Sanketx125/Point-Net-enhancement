"""
losses.py — v2 (NaN-safe)
==========================
Added numerical stability guards to prevent NaN propagation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer('alpha', torch.FloatTensor(alpha))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        B, N, C = logits.shape
        logits_flat = logits.reshape(-1, C)
        targets_flat = targets.reshape(-1)

        # Force fp32 for numerical stability
        with torch.amp.autocast('cuda', enabled=False):
            logits_flat = logits_flat.float()
            logits_flat = torch.clamp(logits_flat, -50.0, 50.0)

            ce = F.cross_entropy(logits_flat, targets_flat, reduction='none')
            ce = torch.clamp(ce, 0.0, 100.0)

            pt = torch.exp(-ce)
            focal_weight = (1.0 - pt) ** self.gamma
            loss = focal_weight * ce

            if self.alpha is not None:
                alpha_t = self.alpha[targets_flat]
                loss = alpha_t * loss

            return loss.mean()

class LovaszSoftmax(nn.Module):
    def forward(self, logits, targets):
        C = logits.shape[-1]

        # ═══ FORCE FP32 — cumsum in fp16 is numerically catastrophic ═══
        with torch.amp.autocast('cuda', enabled=False):
            logits_f32 = logits.float()
            logits_clamped = torch.clamp(logits_f32, -50.0, 50.0)
            probas = F.softmax(logits_clamped, dim=-1).reshape(-1, C)
            targets_flat = targets.reshape(-1)

            losses = []
            for c in range(C):
                fg = (targets_flat == c).float()
                if fg.sum() == 0:
                    continue

                errors = (fg - probas[:, c]).abs()
                errors_sorted, perm = torch.sort(errors, descending=True)
                fg_sorted = fg[perm]

                grad = self._lovasz_grad(fg_sorted)
                loss = torch.dot(F.relu(errors_sorted), grad)

                if torch.isfinite(loss):
                    losses.append(loss)

            if len(losses) == 0:
                return torch.tensor(0.0, device=logits.device, requires_grad=True)

            return sum(losses) / len(losses)

    @staticmethod
    def _lovasz_grad(gt_sorted):
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / (union + 1e-8)
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard

class CombinedLoss(nn.Module):
    def __init__(self, class_weights, gamma=2.0,
                 lovasz_weight=0.5, building_boost=2.0):
        super().__init__()
        
        weights = list(class_weights)
        weights[4] *= building_boost
        
        print(f"  Loss weights (building {building_boost}× boost):")
        names = ['Ground', 'LowVeg', 'MidVeg', 'HighVeg', 'Building']
        for i, (n, w) in enumerate(zip(names, weights)):
            marker = ' ◄ BOOSTED' if i == 4 else ''
            print(f"    {n:>10}: {w:.3f}{marker}")
        
        self.focal = FocalLoss(alpha=weights, gamma=gamma)
        self.lovasz = LovaszSoftmax()
        self.lovasz_weight = lovasz_weight
    

    def forward(self, logits, targets):
        fl = self.focal(logits, targets)
        lv = self.lovasz(logits, targets)
        total = fl + self.lovasz_weight * lv
        return total

