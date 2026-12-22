"""ggez.random mirrors jax.random name for name.

GGEZ keeps JAX's explicit key model. There is no global random state.
"""

from jax import random as _jax_random

from ._proxy import install

install(globals(), _jax_random)
