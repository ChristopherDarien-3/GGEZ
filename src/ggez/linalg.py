"""ggez.linalg mirrors jax.numpy.linalg name for name."""

from jax.numpy import linalg as _jax_linalg

from ._proxy import install

install(globals(), _jax_linalg)
