"""Import job handler registrations."""
from importlib import import_module
import logging

from ..scanner import pipeline  # noqa: F401

logger = logging.getLogger(__name__)


def load_all():
    for name in ("dedup", "export", "ai", "naming", "archive"):   # archive.jobs: verification
        module = f"imagevault.{name}.jobs"
        try:
            import_module(module)
        except ImportError as exc:
            if exc.name != module:
                logger.warning("Could not load %s: %s", module, exc)
    # v0.4.0 managed archives; v0.5.0 experimental autonomous learning and hybrid vision intelligence
    for module in ("imagevault.archive.sync", "imagevault.archive.planner", "imagevault.archive.adopt",
                   "imagevault.learning.agent", "imagevault.learning.hybrid"):
        try:
            import_module(module)
        except ImportError as exc:
            if exc.name != module:
                logger.warning("Could not load %s: %s", module, exc)
    from .. import performance
    from .. import workflow  # noqa: F401
    from . import cross_library  # noqa: F401
    performance.register_jobs()
