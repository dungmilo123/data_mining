"""Command line of mse-ft-minilm_ensemble (v2).

    (no command) | build   submission CSV from the artifacts/oof/ cache (missing components are fitted)
    score                  cross-fit CV score of the frozen blend from the OOF cache
    train                  full training run without the cache (mse_ft/train_v2.py, ~60 min on CPU):
                           cross-fit report of v1 and v2 plus the final fit; writes the same CSV

    --out PATH             write the CSV to PATH instead of this folder (build, train); the md5 is
                           compared with expected_md5 and reported, a mismatch does not fail
    --force                train only: overwrite the committed CSV even if its md5 changes (prints the
                           change). Without it, a result whose md5 differs from expected_md5 is never
                           written over the committed CSV: build fails and writes nothing; train saves
                           the result to <ARTIFACTS>/csv/ instead and exits with code 1. --force has no
                           effect with --out or with DM_ARTIFACTS set (the CSV then goes to <dir>/csv/,
                           never to the committed file).

Environment: DM_ARTIFACTS=<dir> reads and writes the cache there instead of artifacts/
(e.g. a clean re-run), and without --out the CSV goes to <dir>/csv/ instead of this folder;
DM_WORKERS / DM_THREADS set the worker processes / threads of missing fits.
"""
import argparse

from . import blend


def _train(model_dir, out=None, force=False):
    from .train_v2 import train  # imported only here: it loads torch and the worker pool settings
    return train(model_dir, out=out, force=force)


def main(argv, model_dir):
    ap = argparse.ArgumentParser(prog=f"python {model_dir.name}/run.py", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("command", nargs="?", default="build", choices=("build", "score", "train"))
    ap.add_argument("--out", metavar="PATH", help="write the CSV here instead of the model folder (build, train)")
    ap.add_argument("--force", action="store_true",
                    help="train only: overwrite the committed CSV even if its md5 changes "
                         "(no effect with --out or DM_ARTIFACTS set)")
    args = ap.parse_args(argv)
    if args.force and args.command != "train":
        ap.error("--force only applies to train")
    if args.command == "train":
        _train(model_dir, out=args.out, force=args.force)
    elif args.command == "build":
        blend.build(model_dir, out=args.out)
    elif args.out is not None:
        ap.error("--out only applies to build and train")
    else:
        blend.score(model_dir)
    return 0
