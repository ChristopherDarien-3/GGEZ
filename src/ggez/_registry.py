"""The flat GGEZ namespace as data.

Each row binds one friendly GGEZ name to an existing JAX object. This table is
the only source of truth: the package namespace, the parity tests, and the
collision checks all read it. Adding a flat name means adding one row.

Rules for a row:
- The GGEZ name is unique and does not shadow a GGEZ submodule.
- The target is a public attribute of a public JAX module.
- If the GGEZ name also exists in ``jax`` or ``jax.numpy``, the row must point
  at that same object. Ambiguous names stay module-qualified instead.
"""

from __future__ import annotations

import importlib

# (ggez name, jax module path, attribute on that module)
ALIASES: tuple[tuple[str, str, str], ...] = (
    # arrays
    ("array", "jax.numpy", "array"),
    ("asarray", "jax.numpy", "asarray"),
    ("zeros", "jax.numpy", "zeros"),
    ("ones", "jax.numpy", "ones"),
    ("full", "jax.numpy", "full"),
    ("arange", "jax.numpy", "arange"),
    ("linspace", "jax.numpy", "linspace"),
    ("eye", "jax.numpy", "eye"),
    ("zeros_like", "jax.numpy", "zeros_like"),
    ("ones_like", "jax.numpy", "ones_like"),
    ("reshape", "jax.numpy", "reshape"),
    ("ravel", "jax.numpy", "ravel"),
    ("transpose", "jax.numpy", "transpose"),
    ("squeeze", "jax.numpy", "squeeze"),
    ("expand_dims", "jax.numpy", "expand_dims"),
    ("concatenate", "jax.numpy", "concatenate"),
    ("stack", "jax.numpy", "stack"),
    ("split", "jax.numpy", "split"),
    ("where", "jax.numpy", "where"),
    ("clip", "jax.numpy", "clip"),
    ("take", "jax.numpy", "take"),
    # math
    ("mean", "jax.numpy", "mean"),
    ("sum", "jax.numpy", "sum"),
    ("prod", "jax.numpy", "prod"),
    ("min", "jax.numpy", "min"),
    ("max", "jax.numpy", "max"),
    ("argmax", "jax.numpy", "argmax"),
    ("argmin", "jax.numpy", "argmin"),
    ("std", "jax.numpy", "std"),
    ("var", "jax.numpy", "var"),
    ("cumsum", "jax.numpy", "cumsum"),
    ("dot", "jax.numpy", "dot"),
    ("matmul", "jax.numpy", "matmul"),
    ("abs", "jax.numpy", "abs"),
    ("exp", "jax.numpy", "exp"),
    ("log", "jax.numpy", "log"),
    ("sqrt", "jax.numpy", "sqrt"),
    ("sin", "jax.numpy", "sin"),
    ("cos", "jax.numpy", "cos"),
    ("tanh", "jax.numpy", "tanh"),
    ("maximum", "jax.numpy", "maximum"),
    ("minimum", "jax.numpy", "minimum"),
    # linear algebra
    ("norm", "jax.numpy.linalg", "norm"),
    ("inv", "jax.numpy.linalg", "inv"),
    ("solve", "jax.numpy.linalg", "solve"),
    ("det", "jax.numpy.linalg", "det"),
    ("eig", "jax.numpy.linalg", "eig"),
    ("eigh", "jax.numpy.linalg", "eigh"),
    ("svd", "jax.numpy.linalg", "svd"),
    ("qr", "jax.numpy.linalg", "qr"),
    ("cholesky", "jax.numpy.linalg", "cholesky"),
    ("pinv", "jax.numpy.linalg", "pinv"),
    ("lstsq", "jax.numpy.linalg", "lstsq"),
    ("matrix_rank", "jax.numpy.linalg", "matrix_rank"),
    # autodiff
    ("grad", "jax", "grad"),
    ("value_and_grad", "jax", "value_and_grad"),
    ("jacobian_forward", "jax", "jacfwd"),
    ("jacobian_reverse", "jax", "jacrev"),
    ("hessian", "jax", "hessian"),
    ("jvp", "jax", "jvp"),
    ("vjp", "jax", "vjp"),
    # compilation
    ("compile", "jax", "jit"),
    ("disable_compile", "jax", "disable_jit"),
    # transformations and control flow
    ("batch_map", "jax", "vmap"),
    ("scan", "jax.lax", "scan"),
    ("conditional", "jax.lax", "cond"),
    ("while_loop", "jax.lax", "while_loop"),
    # randomness
    ("random_key", "jax.random", "key"),
    ("random_split", "jax.random", "split"),
    ("random_fold_in", "jax.random", "fold_in"),
    ("random_uniform", "jax.random", "uniform"),
    ("random_normal", "jax.random", "normal"),
    # devices
    ("devices", "jax", "devices"),
    ("local_devices", "jax", "local_devices"),
    ("device_put", "jax", "device_put"),
    ("device_get", "jax", "device_get"),
    ("default_device", "jax", "default_device"),
    # neural network functions
    ("softmax", "jax.nn", "softmax"),
    ("relu", "jax.nn", "relu"),
    ("log_softmax", "jax.nn", "log_softmax"),
    ("sigmoid", "jax.nn", "sigmoid"),
)


class GGEZMappingError(ImportError):
    """A GGEZ name points at a JAX attribute this JAX version does not provide."""


def resolve_targets() -> dict[str, object]:
    """Resolve every row to its JAX object, or fail naming what is missing.

    JAX is an external boundary: its version can change under GGEZ without any
    GGEZ code changing. This is the one place that is validated, eagerly, at
    import time.
    """
    resolved: dict[str, object] = {}
    missing: list[str] = []
    for ggez_name, module_path, attribute in ALIASES:
        if ggez_name in resolved:
            raise GGEZMappingError(f"GGEZ: duplicate flat name {ggez_name!r} in ALIASES")
        module = importlib.import_module(module_path)
        try:
            resolved[ggez_name] = getattr(module, attribute)
        except AttributeError:
            missing.append(f"  {ggez_name} -> {module_path}.{attribute}")
    if missing:
        import jax

        raise GGEZMappingError(
            "GGEZ: this JAX version is missing names that GGEZ maps:\n"
            + "\n".join(missing)
            + f"\nInstalled JAX: {jax.__version__}. "
            "Either upgrade GGEZ or pin JAX to a supported version."
        )
    return resolved
