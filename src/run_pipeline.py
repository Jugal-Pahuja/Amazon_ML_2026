"""End-to-end orchestrator: train -> validate (tune threshold) -> predict test.

Usage:
    python run_pipeline.py                 # full run (defaults)
    python run_pipeline.py --sample-per-country 40000 --max-val-per-country 8000

Stages are independent scripts; this just runs them in order with shared config.
Normalized data is cached under work/ on first use.
"""
import os, subprocess, sys, argparse

import config

SRC = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SRC)
    if r.returncode != 0:
        sys.exit(f"stage failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-per-country", type=int, default=80000)
    ap.add_argument("--max-val-per-country", type=int, default=15000)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--skip-predict", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    if not (args.skip_train and args.skip_validate):
        # fit.py trains the model AND tunes the threshold on the held-out split
        run([py, "fit.py",
             "--sample-per-country", str(args.sample_per_country),
             "--max-val-per-country", str(args.max_val_per_country)])
    if not args.skip_predict:
        run([py, "predict.py"])
    print("\nPipeline complete. Outputs in", config.OUTPUT_DIR)


if __name__ == "__main__":
    main()
