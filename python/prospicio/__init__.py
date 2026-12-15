"""Actuarial modeling on a Rust core.

User-facing namespaces follow docs/architecture.md: ``distributions``,
``aggregate``, ``reinsurance``, ``models`` (with ``boosting``), ``pricing``,
``credibility``, ``reserving``, ``risk`` and ``esg`` so far.
"""

import importlib.metadata

from . import (
    aggregate,
    boosting,
    credibility,
    distributions,
    esg,
    models,
    pricing,
    reinsurance,
    reserving,
    risk,
)
from .reserving import NotSupportedError

#: The installed package's version, from its metadata: what pip installed.
#: Provenance records name the build within a version (``build``).
__version__ = importlib.metadata.version("prospicio")

__all__ = ["NotSupportedError", "aggregate", "boosting", "credibility", "distributions", "esg", "models",
           "pricing", "reinsurance", "reserving", "risk"]
