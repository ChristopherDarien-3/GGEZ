import importlib

import jax
import jax.numpy as jnp
import pytest

from ggez._registry import ALIASES


@pytest.mark.parametrize(
    ("ggez_name", "module_path", "attribute"), ALIASES, ids=[row[0] for row in ALIASES]
)
def test_flat_name_never_disagrees_with_jax(ggez_name, module_path, attribute):
    target = getattr(importlib.import_module(module_path), attribute)
    for probe in (jnp, jax):
        if hasattr(probe, ggez_name):
            assert getattr(probe, ggez_name) is target, (
                f"gg.{ggez_name} would shadow {probe.__name__}.{ggez_name} with a "
                "different object. Keep the ambiguous name module-qualified."
            )
