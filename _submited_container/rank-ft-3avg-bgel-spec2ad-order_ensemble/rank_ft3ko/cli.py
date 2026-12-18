"""Command line of rank-ft-3avg-bgel-spec2ad-order_ensemble (v3h).

    (no command) | build   submission CSV from the artifacts/oof/ cache (missing components are fitted)
    score                  cross-fit CV score of the frozen blend from the OOF cache

    --out PATH             write the CSV to PATH instead of this folder (build); the md5 is compared
                           with expected_md5 and reported, a mismatch does not fail. Without --out, a
                           result whose md5 differs from expected_md5 is never written over the
                           committed CSV: the run fails and writes nothing.

Environment: DM_ARTIFACTS=<dir> reads and writes the cache there instead of artifacts/
(e.g. a clean re-run), and without --out the CSV goes to <dir>/csv/ instead of this folder;
DM_WORKERS / DM_THREADS set the worker processes / threads of missing fits.
A missing ft_rank_bgel_f12 (bge-large-en-v1.5) is fitted here too, but
on the 8 GB CPU machine fit it on Colab instead (abstract.md). The spec2ad kernel member needs the SPECTER2
adapter embeddings (scripts/embed_specter2_adapters.py) and is computed in memory.
"""
import argparse

from . import blend


def main(argv, model_dir):
    ap = argparse.ArgumentParser(prog=f"python {model_dir.name}/run.py", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("command", nargs="?", default="build", choices=("build", "score"))
    ap.add_argument("--out", metavar="PATH", help="write the CSV here instead of the model folder (build only)")
    args = ap.parse_args(argv)
    if args.command == "build":
        blend.build(model_dir, out=args.out)
    elif args.out is not None:
        ap.error("--out only applies to build")
    else:
        blend.score(model_dir)
    return 0
