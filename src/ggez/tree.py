"""ggez.tree mirrors jax.tree name for name."""

from jax import tree as _jax_tree

from ._proxy import install

install(globals(), _jax_tree)
