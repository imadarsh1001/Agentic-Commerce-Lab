"""Package logging configuration (idempotent)."""

import logging
import sys

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S")
    )
    pkg = logging.getLogger("multi_agent_ecommerce")
    pkg.addHandler(handler)
    pkg.setLevel(level)
    pkg.propagate = False
    _CONFIGURED = True
