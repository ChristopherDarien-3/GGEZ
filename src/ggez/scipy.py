"""ggez.scipy mirrors jax.scipy name for name."""

from jax import scipy as _jax_scipy

from ._proxy import install

install(globals(), _jax_scipy)
