"""ggez.debug mirrors jax.debug name for name."""

from jax import debug as _jax_debug

from ._proxy import install

install(globals(), _jax_debug)
