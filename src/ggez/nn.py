"""ggez.nn mirrors jax.nn name for name."""

from jax import nn as _jax_nn

from ._proxy import install

install(globals(), _jax_nn)
