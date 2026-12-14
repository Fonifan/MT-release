"""Generate the current reference, ablation and cue-study figures."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from .paths import ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(24,30)))
    parser.add_argument("--schematics-only", action="store_true")
    parser.add_argument("--svg-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.svg_only and not shutil.which("inkscape"):
        parser.error("Install Inkscape for PNG schematics or use --svg-only.")
    def run(module, *flags):
        subprocess.run([sys.executable, "-m", "analysis."+module, *map(str,flags)], cwd=ROOT, check=True)
    if not args.schematics_only:
        conditions = args.data_root / "ablations/final_mechanistic_v1/conditions"
        run("make_results_plots", "--run-root", conditions / "reference",
            "--condition-root", conditions, "--output-dir", args.output_dir, "--seeds", *args.seeds)
        for cue in ("cs_plus", "cs_minus"):
            run("make_cue_plot", "--campaign", args.data_root / "cues/pixel",
                "--output-dir", args.output_dir, "--test-cue", cue, "--seeds", *args.seeds)
        from data.cs_stimuli import generate_cs_images
        generate_cs_images(args.output_dir / "stimuli", force=True)
    run("make_methods_architecture", "--output-dir", args.output_dir)
    if not args.svg_only:
        stem = args.output_dir / "methods_architecture"
        subprocess.run([shutil.which("inkscape"), str(stem.with_suffix(".svg")),
                        "--export-type=png", f"--export-filename={stem.with_suffix('.png')}",
                        "--export-width=1800"],check=True)
    print(f"Figures saved under {args.output_dir}")
if __name__ == "__main__":
    main()
