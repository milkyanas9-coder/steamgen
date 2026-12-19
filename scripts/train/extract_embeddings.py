from pathlib import Path

import pandas as pd

from steamgen.models.clip_backbone import embed_dataframe


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    ap.add_argument("--out", default="artifacts/embeddings/clip_vitb32")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(args.manifest)
    embed_dataframe(df, Path(args.out), batch_size=args.batch_size, workers=args.workers)


if __name__ == "__main__":
    main()
