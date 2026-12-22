"""ggez.numpy mirrors jax.numpy name for name."""

from jax import numpy as _jax_numpy

from ._proxy import install

install(globals(), _jax_numpy)
