"""Give a module JAX-mirroring attribute delegation (PEP 562)."""

from __future__ import annotations

from typing import Any


def install(namespace: dict[str, Any], target: Any, display_name: str | None = None) -> None:
    """Make ``namespace`` delegate every missing attribute to ``target``.

    After this call, ``namespace[name]`` behaves like ``target.name`` for every
    name the module does not define itself. The module keeps its own
    ``__getattr__`` and ``__dir__``, so ``from ggez.numpy import array`` works.
    """
    target_name = (
        display_name or getattr(target, "__name__", None) or type(target).__name__
    )
    module_name = namespace["__name__"]

    def __getattr__(name: str) -> Any:
        try:
            return getattr(target, name)
        except AttributeError:
            raise AttributeError(
                f"GGEZ: {module_name} mirrors {target_name} and has no attribute "
                f"{name!r}. The name may have been removed or renamed in this JAX "
                f"version. Check {target_name} for the current name."
            ) from None

    def __dir__() -> list[str]:
        return dir(target)

    namespace["__getattr__"] = __getattr__
    namespace["__dir__"] = __dir__
    namespace["_jax_target"] = target
    namespace["_jax_target_name"] = target_name
