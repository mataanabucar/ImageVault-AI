"""Import job handler registrations."""
from importlib import import_module
import logging

from ..scanner import pipeline  # noqa: F401

logger = logging.getLogger(__name__)


def load_all():
    for name in ("dedup", "export", "ai", "naming"):
        module = f"imagevault.{name}.jobs"
        try:
            import_module(module)
        except ImportError as exc:
            if exc.name != module:
                logger.warning("Could not load %s: %s", module, exc)
    from .. import performance
    performance.register_jobs()
