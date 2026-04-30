"""
convert_to_onnx.py
==================
Convert PointNet2SSG .pth checkpoint to ONNX format for faster inference.

Usage:
    cd D:\model\new\training
    python convert_to_onnx.py

Requirements:
    pip install onnx onnxruntime-gpu
"""

import torch
import numpy as np
import time
import sys
from pathlib import Path

from model import PointNet2SSG


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION                                              ║
# ╚══════════════════════════════════════════════════════════════╝

CHECKPOINT_PATH = r"D:\model\new\checkpoints\best_building.pth"
ONNX_OUTPUT_PATH = r"D:\model\new\checkpoints\best_building.onnx"

NUM_POINTS = 8192
NUM_FEATURES = 66
NUM_CLASSES = 5
BATCH_SIZE = 8  # Match inference batch size


import model as model_module

def farthest_point_sample_onnx(xyz, npoint):
    """ONNX-friendly Farthest Point Sampling."""
    device = xyz.device
    B, N, _ = xyz.shape
    
    distance = torch.full((B, N), 1e10, dtype=torch.float32, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)
    
    centroids_list = []
    
    xyz_f32 = xyz.float()
    for i in range(npoint):
        centroids_list.append(farthest)
        centroid = xyz_f32[batch_idx, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz_f32 - centroid) ** 2, dim=-1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]
        
    centroids = torch.stack(centroids_list, dim=1)
    return centroids


def export_to_onnx():
    """Export PyTorch model to ONNX format."""
    # Patch the model module
    model_module.farthest_point_sample = farthest_point_sample_onnx
    
    print("=" * 70)
    print("ONNX MODEL CONVERSION")
    print("=" * 70)

    # ── Load checkpoint ──
    print(f"\n  Loading checkpoint: {CHECKPOINT_PATH}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    num_features = ckpt.get('num_features', NUM_FEATURES)
    num_classes = ckpt.get('num_classes', NUM_CLASSES)

    print(f"  Features: {num_features}, Classes: {num_classes}")
    print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
    print(f"  Building IoU: {ckpt.get('building_iou', '?')}")
    print(f"  Device: {device}")

    # ── Create model ──
    model = PointNet2SSG(
        num_features=num_features,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # ── Create dummy inputs ──
    print(f"\n  Creating dummy inputs (batch={BATCH_SIZE}, points={NUM_POINTS})...")
    torch.manual_seed(42)
    dummy_coords = torch.randn(BATCH_SIZE, NUM_POINTS, 3, device=device)
    dummy_features = torch.randn(BATCH_SIZE, NUM_POINTS, num_features, device=device)

    # ── Get PyTorch reference output ──
    print("  Computing PyTorch reference output...")
    with torch.no_grad():
        ref_output = model(dummy_coords, dummy_features)
    print(f"  Reference output shape: {ref_output.shape}")

    # ── Export to ONNX ──
    print(f"\n  Exporting to ONNX...")
    print(f"  NOTE: This may take several minutes due to FPS loop unrolling.")
    print(f"  The ONNX graph will be large because FPS loops (2048+512+128+32")
    print(f"  iterations) get traced/unrolled into individual operations.")
    t0 = time.time()

    torch.onnx.export(
        model,
        (dummy_coords, dummy_features),
        ONNX_OUTPUT_PATH,
        opset_version=17,
        input_names=['coords', 'features'],
        output_names=['logits'],
        dynamic_axes={
            'coords': {0: 'batch_size'},
            'features': {0: 'batch_size'},
            'logits': {0: 'batch_size'},
        },
        do_constant_folding=True,
        verbose=False,
    )

    export_time = time.time() - t0
    onnx_size = Path(ONNX_OUTPUT_PATH).stat().st_size / 1e6
    print(f"\n  Export done: {export_time:.1f}s")
    print(f"  ONNX file: {ONNX_OUTPUT_PATH}")
    print(f"  ONNX size: {onnx_size:.1f} MB")

    # ── Validate ONNX model structure ──
    print(f"\n  Validating ONNX model structure...")
    try:
        import onnx
        onnx_model = onnx.load(ONNX_OUTPUT_PATH)
        onnx.checker.check_model(onnx_model, full_check=True)
        print("  [OK] ONNX model structure is valid")
        del onnx_model
    except ImportError:
        print("  ⚠ 'onnx' package not installed — skipping structure check")
        print("    Install: pip install onnx")
    except Exception as e:
        print(f"  [WARN] ONNX structure check warning: {e}")
        print("    (This may not affect inference)")

    # ── Validate with ONNX Runtime ──
    print(f"\n  Validating outputs with ONNX Runtime...")
    try:
        import onnxruntime as ort

        # Create session
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = []
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.append('CUDAExecutionProvider')
        providers.append('CPUExecutionProvider')

        sess = ort.InferenceSession(
            ONNX_OUTPUT_PATH,
            sess_options=sess_options,
            providers=providers,
        )

        active_provider = sess.get_providers()[0]
        print(f"  Active provider: {active_provider}")

        # Run inference
        coords_np = dummy_coords.cpu().numpy()
        feats_np = dummy_features.cpu().numpy()

        ort_output = sess.run(None, {
            'coords': coords_np,
            'features': feats_np,
        })

        ort_logits = ort_output[0]
        ref_logits = ref_output.cpu().numpy()

        max_diff = np.abs(ort_logits - ref_logits).max()
        mean_diff = np.abs(ort_logits - ref_logits).mean()

        # Check predictions match
        ort_preds = ort_logits.argmax(axis=-1)
        ref_preds = ref_logits.argmax(axis=-1)
        pred_match = (ort_preds == ref_preds).mean() * 100

        print(f"  Max absolute difference:  {max_diff:.6f}")
        print(f"  Mean absolute difference: {mean_diff:.8f}")
        print(f"  Prediction match:         {pred_match:.2f}%")

        if pred_match >= 99.0:
            print("  [OK] VALIDATION PASSED — predictions match")
        elif pred_match >= 95.0:
            print("  [WARN] Minor prediction differences (expected with float precision)")
        else:
            print("  [FAIL] WARNING: Significant prediction differences!")
            print("    The ONNX model may produce different results.")

        # ── Benchmark ──
        print(f"\n  Benchmarking (20 runs)...")

        # PyTorch warmup + benchmark
        with torch.no_grad():
            for _ in range(3):
                _ = model(dummy_coords, dummy_features)
        torch.cuda.synchronize() if device.type == 'cuda' else None

        n_runs = 20
        torch.cuda.synchronize() if device.type == 'cuda' else None
        t0 = time.time()
        with torch.no_grad():
            for _ in range(n_runs):
                _ = model(dummy_coords, dummy_features)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        pt_time = (time.time() - t0) / n_runs * 1000

        # ONNX Runtime warmup + benchmark
        for _ in range(3):
            sess.run(None, {'coords': coords_np, 'features': feats_np})

        t0 = time.time()
        for _ in range(n_runs):
            sess.run(None, {'coords': coords_np, 'features': feats_np})
        ort_time = (time.time() - t0) / n_runs * 1000

        speedup = pt_time / ort_time if ort_time > 0 else 0

        print(f"\n  PyTorch:      {pt_time:.1f} ms/batch ({BATCH_SIZE} tiles)")
        print(f"  ONNX Runtime: {ort_time:.1f} ms/batch ({BATCH_SIZE} tiles)")
        print(f"  Speedup:      {speedup:.2f}x")

    except ImportError:
        print("  [WARN] onnxruntime not installed — skipping validation & benchmark")
        print("    Install: pip install onnxruntime-gpu")

    # ── Summary ──
    print(f"\n{'═' * 70}")
    print("CONVERSION COMPLETE")
    print(f"{'═' * 70}")
    print(f"  ONNX model saved: {ONNX_OUTPUT_PATH}")
    print(f"  ONNX size:        {onnx_size:.1f} MB")
    print(f"\n  To use for inference:")
    print(f"    python inference_onnx.py input.laz output.laz")


if __name__ == '__main__':
    export_to_onnx()
