"""Stage dependencies: protocol -> partitions -> inner choices -> A -> B."""
from __future__ import annotations

from .config import ReliabilityError
from .guards import offline
from .protocol import prepare, verified_freeze, verified_protocol


def dispatch(args, config, checksum):
    run, partitions = args.run, args.partitions
    from .io import check_destination
    for namespace in (run, partitions):
        check_destination(namespace / '_request.json', namespace, must_be_new=False)
    with offline():
        if args.stage == 'prepare':
            return prepare(config, checksum, run, partitions)
        protocol = verified_protocol(config, checksum, run, partitions)
        if args.stage == 'audit-shift':
            from .shift import audit_shift
            return audit_shift(config, protocol, run, partitions)
        if args.stage in ('build-partitions', 'audit-partitions', 'freeze-partitions'):
            from .partitions import partition_stage
            return partition_stage(args.stage, config, protocol, run, partitions,
                                   stop_after=args.stop_after)
        protocol, freeze = verified_freeze(config, checksum, run, partitions)
        if args.stage in ('fit-conditional', 'tune-conditional', 'reliability', 'compare', 'diagnose'):
            from ..conditional_priority.runner import model_stage
            return model_stage(args.stage, config, protocol, freeze, run, partitions,
                               stop_after=args.stop_after)
        if args.stage == 'report':
            from .report import report
            return report(config, protocol, run, partitions)
        if args.stage == 'qualify':
            from ..conditional_priority.qualification import qualify
            return qualify(config, protocol, run, partitions)
        if args.stage == 'reproduce':
            from .reproduce import reproduce
            return reproduce(config, run, partitions, args.workdir)
        if args.stage == 'verify':
            from .acceptance import verify
            return verify(config, protocol, run, partitions)
        raise ReliabilityError(f'undeclared stage: {args.stage}')
