"""ggez.config mirrors jax.config name for name."""

from jax import config as _jax_config

from ._proxy import install

install(globals(), _jax_config, "jax.config")
