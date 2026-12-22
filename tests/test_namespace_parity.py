import types

import jax
import jax.numpy as jnp
import pytest

import ggez

MIRRORED = sorted(
    (
        (module, module._jax_target)
        for module in vars(ggez).values()
        if isinstance(module, types.ModuleType) and hasattr(module, "_jax_target")
    ),
    key=lambda pair: pair[0].__name__,
)
IDS = [module.__name__ for module, _ in MIRRORED]


def test_proxy_discovery_covers_every_submodule_but_native():
    assert len(MIRRORED) == len(ggez._SUBMODULES) - 1


@pytest.mark.parametrize(("proxy", "target"), MIRRORED, ids=IDS)
def test_every_public_name_is_the_same_object(proxy, target):
    names = [name for name in dir(target) if not name.startswith("_")]
    assert names
    for name in names:
        try:
            expected = getattr(target, name)
        except AttributeError:
            with pytest.raises(AttributeError):
                getattr(proxy, name)
            continue
        actual = getattr(proxy, name)
        if actual is expected:
            continue
        # jax.config is an instance: reads return fresh objects (bound methods,
        # dict copies). Parity there means an equal result, not an identical one.
        assert actual == expected, name


def test_unknown_names_raise_a_ggez_attributed_error():
    with pytest.raises(AttributeError, match="GGEZ: ggez.numpy mirrors jax.numpy"):
        ggez.numpy.this_name_does_not_exist


def test_native_escape_hatch_is_jax_itself():
    assert ggez.native.jax is jax
    assert ggez.native.numpy is jnp
    assert ggez.native.lax is jax.lax
    assert ggez.native.nn is jax.nn
