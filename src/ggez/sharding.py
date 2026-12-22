"""ggez.sharding mirrors jax.sharding name for name."""

from jax import sharding as _jax_sharding

from ._proxy import install

install(globals(), _jax_sharding)
