"""GGEZ: a 1:1 simplified JAX API.

Every GGEZ name is the JAX object it maps to. Nothing is wrapped, copied, or
reimplemented. The flat namespace is curated in ``ggez._registry``, and the
submodules mirror JAX's own namespaces name for name.
"""

from . import (
    config,
    debug,
    image,
    lax,
    linalg,
    native,
    nn,
    numpy,
    random,
    scipy,
    sharding,
    tree,
)
from ._registry import GGEZMappingError, resolve_targets
from .errors import explain_errors

__version__ = "1.0.0"

_SUBMODULES = (
    "config",
    "debug",
    "image",
    "lax",
    "linalg",
    "native",
    "nn",
    "numpy",
    "random",
    "scipy",
    "sharding",
    "tree",
)

_aliases = resolve_targets()
globals().update(_aliases)

__all__ = [*_SUBMODULES, *_aliases, "GGEZMappingError", "explain_errors"]
