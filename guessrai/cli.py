from __future__ import annotations

import argparse
import json
import sys

from .pipeline import GuessRAI


def main(argv=None):
    ap = argparse.ArgumentParser(prog="guessrai", description="guessrAI-1 worldwide image geolocation CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="Predict (lat, lon) coordinates for one or more images")
    p.add_argument("images", nargs="+", help="Image file path(s)")
    p.add_argument("--mode", choices=["full", "standalone"], default="full")
    p.add_argument("--5crop", dest="five_crop", action="store_true", help="Enable 5-crop test-time augmentation")
    p.add_argument("--decoder", choices=["c2f", "r35"], default="c2f")
    p.add_argument("--repo", default="tennisb/guessrAI-1", help="HuggingFace repo ID")
    p.add_argument("--local-dir", default="", help="Load weights/index from a local directory instead of HF")
    p.add_argument("--device", default=None, help="cuda or cpu (auto-detected by default)")
    p.add_argument("--nprobe", type=int, default=64, help="FAISS IVF nprobe in full mode")
    p.add_argument("--json", dest="as_json", action="store_true", help="Output JSON")

    args = ap.parse_args(argv)

    if args.local_dir:
        model = GuessRAI.from_local(args.local_dir, mode=args.mode, device=args.device, nprobe=args.nprobe)
    else:
        model = GuessRAI.from_pretrained(args.repo, mode=args.mode, device=args.device, nprobe=args.nprobe)

    preds = model.predict_batch(args.images, five_crop=args.five_crop, decoder=args.decoder)

    if args.as_json:
        out = [{"image": img, **pr} for img, pr in zip(args.images, preds)]
        print(json.dumps(out if len(out) > 1 else out[0], indent=2))
    else:
        for img, pr in zip(args.images, preds):
            lat, lon = pr["lat"], pr["lon"]
            print(f"{img}\t{lat:.5f}, {lon:.5f}\thttps://maps.google.com/?q={lat:.5f},{lon:.5f}")


if __name__ == "__main__":
    main(sys.argv[1:])
