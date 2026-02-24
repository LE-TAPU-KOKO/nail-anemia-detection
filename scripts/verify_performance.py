#!/usr/bin/env python
"""
End-to-end performance verification script.

Verifies all performance requirements:
- PERF-01: 98% accuracy on held-out patient-level test set
- PERF-02: 100% recall (zero false negatives on anemic patients)
- PERF-03: >=95% specificity (limit false positives)
- PERF-04: Inference <2 seconds per image on CPU

Usage:
    python scripts/verify_performance.py --checkpoint-dir checkpoints/ensemble
    python scripts/verify_performance.py --checkpoint-dir checkpoints/ensemble --data-dir data/
    python scripts/verify_performance.py -c checkpoints/ensemble -o report.json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description='Performance Verification for Nail Anemia Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--checkpoint-dir', '-c', required=True,
                        help='Ensemble checkpoint directory')
    parser.add_argument('--data-dir', '-d', default='data',
                        help='Data directory with splits (default: data)')
    parser.add_argument('--device', default='cpu',
                        help='Device for inference (default: cpu)')
    parser.add_argument('--output', '-o',
                        help='Output JSON report path (optional)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Print per-patient results')
    args = parser.parse_args()
    
    # Validate paths
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        print(f"Error: Checkpoint directory not found: {args.checkpoint_dir}", file=sys.stderr)
        sys.exit(1)
    
    data_dir = Path(args.data_dir)
    test_split_path = data_dir / 'splits' / 'test.csv'
    
    if not test_split_path.exists():
        print(f"Error: Test split not found: {test_split_path}", file=sys.stderr)
        print("Hint: Run data pipeline first to create splits", file=sys.stderr)
        sys.exit(1)
    
    # Import modules
    try:
        import pandas as pd
        import numpy as np
        from src.inference import AnemiaInferencePipeline
    except ImportError as e:
        print(f"Error: Failed to import modules: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Load test split
    print(f"Loading test split from {test_split_path}...", file=sys.stderr)
    test_df = pd.read_csv(test_split_path)
    
    # Check required columns
    required_cols = ['patient_id', 'image_path', 'label']
    missing_cols = [c for c in required_cols if c not in test_df.columns]
    if missing_cols:
        print(f"Error: Missing columns in test split: {missing_cols}", file=sys.stderr)
        sys.exit(1)
    
    # Get unique patients
    patients = test_df['patient_id'].unique()
    print(f"Found {len(patients)} patients in test set", file=sys.stderr)
    
    # Load pipeline
    print(f"Loading pipeline from {args.checkpoint_dir}...", file=sys.stderr)
    pipeline = AnemiaInferencePipeline(
        checkpoint_dir=args.checkpoint_dir,
        device=args.device
    )
    
    # Run inference per patient
    print("Running inference on test set...", file=sys.stderr)
    
    patient_results = {}
    latencies = []
    
    for i, patient_id in enumerate(patients):
        patient_df = test_df[test_df['patient_id'] == patient_id]
        image_paths = patient_df['image_path'].tolist()
        true_label = patient_df['label'].iloc[0]
        
        # Run inference on all images for this patient
        patient_probs = []
        patient_latencies = []
        
        for img_path in image_paths:
            full_path = data_dir / img_path
            if not full_path.exists():
                print(f"Warning: Image not found: {full_path}", file=sys.stderr)
                continue
            
            try:
                result = pipeline.predict(str(full_path))
                patient_probs.append(result['probability'])
                patient_latencies.append(result['inference_time_ms'])
            except Exception as e:
                print(f"Warning: Failed to process {full_path}: {e}", file=sys.stderr)
                continue
        
        if not patient_probs:
            print(f"Warning: No valid images for patient {patient_id}", file=sys.stderr)
            continue
        
        # Aggregate at patient level (max for recall safety)
        patient_prob = max(patient_probs)
        patient_pred = 1 if patient_prob >= pipeline.threshold else 0
        patient_latency = sum(patient_latencies) / len(patient_latencies)
        
        patient_results[patient_id] = {
            'probability': patient_prob,
            'prediction': patient_pred,
            'true_label': true_label,
            'latency_ms': patient_latency,
            'n_images': len(patient_probs)
        }
        latencies.append(patient_latency)
        
        if args.verbose:
            status = "OK" if patient_pred == true_label else "MISMATCH"
            print(f"  Patient {patient_id}: prob={patient_prob:.4f}, pred={patient_pred}, true={true_label} [{status}]")
    
    if not patient_results:
        print("Error: No patients processed successfully", file=sys.stderr)
        sys.exit(1)
    
    # Compute metrics
    tp = sum(1 for r in patient_results.values() if r['prediction'] == 1 and r['true_label'] == 1)
    tn = sum(1 for r in patient_results.values() if r['prediction'] == 0 and r['true_label'] == 0)
    fp = sum(1 for r in patient_results.values() if r['prediction'] == 1 and r['true_label'] == 0)
    fn = sum(1 for r in patient_results.values() if r['prediction'] == 0 and r['true_label'] == 1)
    
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    mean_latency = np.mean(latencies)
    max_latency = np.max(latencies)
    
    n_anemic = sum(1 for r in patient_results.values() if r['true_label'] == 1)
    n_normal = sum(1 for r in patient_results.values() if r['true_label'] == 0)
    
    # Determine pass/fail
    accuracy_pass = accuracy >= 0.98
    recall_pass = recall >= 1.0  # Must be 100%
    specificity_pass = specificity >= 0.95
    latency_pass = mean_latency < 2000
    
    all_pass = accuracy_pass and recall_pass and specificity_pass and latency_pass
    
    # Print report
    print("\n" + "=" * 50)
    print("PERFORMANCE VERIFICATION REPORT")
    print("=" * 50)
    print(f"\nTest Set: {total} patients ({n_anemic} anemic, {n_normal} normal)")
    print(f"\nMetrics:")
    print(f"  Accuracy:     {accuracy*100:.2f}%  [{['FAIL', 'PASS'][accuracy_pass]}: >=98%]")
    print(f"  Recall:       {recall*100:.2f}%  [{['FAIL', 'PASS'][recall_pass]}: =100%]")
    print(f"  Specificity:  {specificity*100:.2f}%  [{['FAIL', 'PASS'][specificity_pass]}: >=95%]")
    print(f"\nLatency:")
    print(f"  Mean:         {mean_latency:.1f} ms  [{['FAIL', 'PASS'][latency_pass]}: <2000ms]")
    print(f"  Max:          {max_latency:.1f} ms")
    print(f"\nConfusion Matrix:")
    print(f"  [[TN={tn:3d}  FP={fp:3d}]")
    print(f"   [FN={fn:3d}  TP={tp:3d}]]")
    print(f"\nVERDICT: {'PASS' if all_pass else 'FAIL'}")
    print("=" * 50)
    
    # Save report
    if args.output:
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'test_set': {
                'total_patients': total,
                'anemic': n_anemic,
                'normal': n_normal
            },
            'metrics': {
                'accuracy': round(accuracy * 100, 2),
                'recall': round(recall * 100, 2),
                'specificity': round(specificity * 100, 2),
                'precision': round(precision * 100, 2)
            },
            'latency': {
                'mean_ms': round(mean_latency, 1),
                'max_ms': round(max_latency, 1)
            },
            'confusion_matrix': {
                'tp': tp,
                'tn': tn,
                'fp': fp,
                'fn': fn
            },
            'verdict': 'PASS' if all_pass else 'FAIL',
            'requirements': {
                'PERF-01_accuracy': accuracy_pass,
                'PERF-02_recall': recall_pass,
                'PERF-03_specificity': specificity_pass,
                'PERF-04_latency': latency_pass
            }
        }
        
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to: {args.output}", file=sys.stderr)
    
    # Exit with appropriate code
    sys.exit(0 if all_pass else 1)


if __name__ == '__main__':
    main()
