"""Command line of title-emb_ensemble (v1).

    (no command) | build   submission CSV from the artifacts/oof/ cache (missing components are fitted)
    score                  cross-fit CV score of the frozen blend from the OOF cache
    fit                    refit from scratch without the cache (~10 min), writes the same CSV
    nested-cv              nested 5x3 CV report (~100 min), writes nothing

    --out PATH             write the CSV to PATH instead of this folder (build, fit); the md5 is
                           compared with expected_md5 and reported, a mismatch does not fail
    --force                fit only: overwrite the committed CSV even if its md5 changes (prints the
                           change). Without it, a result whose md5 differs from expected_md5 is never
                           written over the committed CSV: build fails and writes nothing; fit saves
                           the result to <ARTIFACTS>/csv/ instead and exits with code 1. --force has no
                           effect with --out or with DM_ARTIFACTS set (the CSV then goes to <dir>/csv/,
                           never to the committed file).

Environment: DM_ARTIFACTS=<dir> reads and writes the cache there instead of artifacts/
(e.g. a clean re-run), and without --out the CSV goes to <dir>/csv/ instead of this folder;
DM_WORKERS / DM_THREADS set the worker processes / threads of missing fits.
"""
import argparse

from . import blend, fit


def main(argv, model_dir):
    ap = argparse.ArgumentParser(prog=f"python {model_dir.name}/run.py", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("command", nargs="?", default="build", choices=("build", "score", "fit", "nested-cv"))
    ap.add_argument("--out", metavar="PATH", help="write the CSV here instead of the model folder (build, fit)")
    ap.add_argument("--force", action="store_true",
                    help="fit only: overwrite the committed CSV even if its md5 changes "
                         "(no effect with --out or DM_ARTIFACTS set)")
    args = ap.parse_args(argv)
    if args.force and args.command != "fit":
        ap.error("--force only applies to fit")
    if args.command == "fit":
        fit.fit(model_dir, out=args.out, force=args.force)
    elif args.command == "build":
        blend.build(model_dir, out=args.out)
    elif args.out is not None:
        ap.error("--out only applies to build and fit")
    else:
        {"score": blend.score, "nested-cv": fit.nested_cv}[args.command](model_dir)
    return 0
