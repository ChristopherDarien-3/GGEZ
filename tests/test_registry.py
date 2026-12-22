import importlib

import pytest

import ggez
from ggez._registry import ALIASES, GGEZMappingError

IDS = [row[0] for row in ALIASES]
SUBMODULES = {"config", "debug", "lax", "linalg", "native", "numpy", "random", "tree"}


def test_alias_names_are_unique():
    names = [row[0] for row in ALIASES]
    assert len(names) == len(set(names))


def test_aliases_do_not_shadow_submodules():
    assert SUBMODULES.isdisjoint(row[0] for row in ALIASES)


@pytest.mark.parametrize(("ggez_name", "module_path", "attribute"), ALIASES, ids=IDS)
def test_alias_is_the_jax_object(ggez_name, module_path, attribute):
    target = getattr(importlib.import_module(module_path), attribute)
    assert getattr(ggez, ggez_name) is target
    assert ggez_name in ggez.__all__


def test_mapping_error_names_the_missing_target(monkeypatch):
    monkeypatch.setattr(
        ggez._registry,
        "ALIASES",
        (("broken_name", "jax.numpy", "not_a_real_function"),),
    )
    with pytest.raises(
        GGEZMappingError, match="broken_name -> jax.numpy.not_a_real_function"
    ):
        ggez._registry.resolve_targets()
