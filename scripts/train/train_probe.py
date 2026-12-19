from pathlib import Path

from steamgen.models.train_probe import main

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="artifacts/embeddings/clip_vitb32")
    ap.add_argument("--out", default="artifacts/models")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    main(Path(args.emb), Path(args.out), args.seed)
