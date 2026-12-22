"""The escape hatch: native JAX modules, untouched.

    import ggez as gg

    gg.native.jax.jit(...)
    gg.native.numpy.array(...)

You can also `import jax` yourself. GGEZ never hides it.
"""

import jax
from jax import config, debug, image, lax, nn, numpy, random, scipy, sharding, tree

__all__ = [
    "jax",
    "config",
    "debug",
    "image",
    "lax",
    "nn",
    "numpy",
    "random",
    "scipy",
    "sharding",
    "tree",
]
