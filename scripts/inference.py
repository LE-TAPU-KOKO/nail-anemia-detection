#!/usr/bin/env python
"""
CLI interface for nail anemia detection inference.

Usage:
    python scripts/inference.py --image path/to/nail.jpg
    python scripts/inference.py --image nail.jpg --checkpoint-dir checkpoints/ensemble
    python scripts/inference.py --image nail.jpg --medgemma-endpoint http://localhost:8080
    python scripts/inference.py --image nail.jpg --output results.json
    python scripts/inference.py --image nail.jpg --details

Output (stdout and optional JSON file):
    {
        "probability": 0.7234,
        "prediction": 1,
        "threshold": 0.3500,
        "confidence": "high",
        "anemia_risk": "high",
        "inference_time_ms": 892.3,
        "image_path": "nail.jpg"
    }
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description='Nail Anemia Detection Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--image', '-i', required=True,
                        help='Path to nail image file')
    parser.add_argument('--checkpoint-dir', '-c',
                        default='checkpoints/ensemble',
                        help='Ensemble checkpoint directory (default: checkpoints/ensemble)')
    parser.add_argument('--device', '-d', default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for inference (default: cpu)')
    parser.add_argument('--output', '-o',
                        help='Output JSON file path (optional)')
    parser.add_argument('--medgemma-endpoint',
                        help='MedGemma API endpoint for integration (optional)')
    parser.add_argument('--details', action='store_true',
                        help='Include per-TTA and detailed metrics')
    
    args = parser.parse_args()
    
    # Validate image exists
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    
    # Check checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        print(f"Error: Checkpoint directory not found: {args.checkpoint_dir}", file=sys.stderr)
        print("Hint: Train models first or provide correct checkpoint path", file=sys.stderr)
        sys.exit(1)
    
    # Import and run inference
    try:
        from src.inference import AnemiaInferencePipeline, MedGemmaClient
        
        # Load pipeline
        print(f"Loading pipeline from {args.checkpoint_dir}...", file=sys.stderr)
        pipeline = AnemiaInferencePipeline(
            checkpoint_dir=args.checkpoint_dir,
            device=args.device
        )
        
        # Run inference
        print(f"Running inference on {args.image}...", file=sys.stderr)
        result = pipeline.predict(
            str(image_path),
            return_details=args.details
        )
        
        # Add image path to result
        result['image_path'] = str(image_path)
        
        # Output to stdout
        print(json.dumps(result, indent=2))
        
        # Save to file if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\nResults saved to: {args.output}", file=sys.stderr)
        
        # Send to MedGemma if endpoint provided
        if args.medgemma_endpoint:
            print(f"\nSending to MedGemma at {args.medgemma_endpoint}...", file=sys.stderr)
            client = MedGemmaClient(endpoint=args.medgemma_endpoint)
            medgemma_result = client.analyze_patient(
                image_path=str(image_path),
                anemia_probability=result['probability'],
                threshold=result['threshold'],
                prediction=result['prediction'],
                confidence=result['confidence']
            )
            print(f"MedGemma status: {medgemma_result['status']}", file=sys.stderr)
            if medgemma_result['status'] == 'saved':
                print(f"Saved to: {medgemma_result.get('path')}", file=sys.stderr)
            elif medgemma_result['status'] == 'error':
                print(f"Error: {medgemma_result.get('error_message')}", file=sys.stderr)
        
    except ImportError as e:
        print(f"Error: Failed to import modules: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during inference: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
