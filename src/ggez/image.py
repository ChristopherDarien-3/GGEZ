"""ggez.image mirrors jax.image name for name."""

from jax import image as _jax_image

from ._proxy import install

install(globals(), _jax_image)
