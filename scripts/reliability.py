"""Single Change 11 dispatcher; no deployment or final-evaluation route."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from reading_priority.validation_reliability.cli import main


if __name__ == '__main__':
    raise SystemExit(main())
