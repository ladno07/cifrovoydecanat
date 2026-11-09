"""Сравнение двух прогонов: uv run python -m eval.compare старый.json новый.json"""

import json
import sys
from pathlib import Path

from eval.metrics import compare


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 1
    old, new = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:])
    print(f"{old['created_at']} ({old['git']}) → {new['created_at']} ({new['git']})")
    print("\n".join(compare(old, new)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
