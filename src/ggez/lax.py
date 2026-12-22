"""ggez.lax mirrors jax.lax name for name."""

from jax import lax as _jax_lax

from ._proxy import install

install(globals(), _jax_lax)
