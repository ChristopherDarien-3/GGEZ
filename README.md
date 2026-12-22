# GGEZ

**JAX, made readable.**

GGEZ is a 1:1 readable facade over JAX. Every GGEZ name is the JAX object it maps to, under a clearer name. There is no new computation engine, no layer library, and no training loop.

```python
>>> import ggez as gg, jax, jax.numpy as jnp
>>> gg.sum is jnp.sum
True
>>> gg.compile is jax.jit
True
```

GGEZ introduces no concepts of its own. Arrays are immutable, random keys are explicit, and compilation is a call you make, exactly as in JAX.

## Quickstart

Native JAX:

```python
import jax
import jax.numpy as jnp

def loss(x):
    return jnp.sum(x ** 2)

x = jnp.array([1.0, 2.0, 3.0])
gradient = jax.grad(loss)(x)
compiled_loss = jax.jit(loss)
```

GGEZ:

```python
import ggez as gg

def loss(x):
    return gg.sum(x ** 2)

x = gg.array([1.0, 2.0, 3.0])
gradient = gg.grad(loss)(x)
compiled_loss = gg.compile(loss)
```

Same arrays, same gradients, same compilation. `gg.sum` calls `jnp.sum`, and `gg.compile` calls `jax.jit`.

## The mapping

A sample of the flat namespace:

| Native JAX | GGEZ |
| --- | --- |
| `jnp.mean(x)` | `gg.mean(x)` |
| `jax.grad(f)` | `gg.grad(f)` |
| `jax.jit(f)` | `gg.compile(f)` |
| `jax.vmap(f)` | `gg.batch_map(f)` |
| `jax.lax.cond(...)` | `gg.conditional(...)` |
| `jax.lax.scan(...)` | `gg.scan(...)` |
| `jax.random.key(0)` | `gg.random_key(0)` |
| `jnp.linalg.solve(a, b)` | `gg.solve(a, b)` |
| `jax.nn.softmax(x)` | `gg.softmax(x)` |

The complete table is [docs/mapping.md](docs/mapping.md).

Beyond the flat names, GGEZ mirrors JAX's own namespaces: `ggez.numpy`, `ggez.lax`, `ggez.random`, `ggez.tree`, `ggez.debug`, `ggez.config`, `ggez.linalg`, `ggez.nn`, `ggez.scipy`, `ggez.image`, and `ggez.sharding` expose every public name of the matching JAX module. [docs/coverage.md](docs/coverage.md) inventories them.

Anything not mirrored is still reachable through the escape hatch:

```python
import ggez as gg

gg.native.jax.jit(...)        # native JAX, untouched
gg.native.numpy.mean(...)
gg.numpy.mean(...)           # mirrored namespace
```

You can also `import jax` yourself. GGEZ never hides it.

## What GGEZ is not

- No automatic MLPs, CNNs, or Transformers.
- No training pipeline, optimizer, or model library.
- No new array type or computation engine.
- No hidden compilation, global random state, or implicit mutation.

## Error explanations, if you want them

JAX errors are precise but dense. `gg.explain_errors()` is an opt-in context manager or decorator that appends a plain-language note to a matching error. It never replaces the exception, its type, or its traceback, and it is off by default.

```python
import ggez as gg

with gg.explain_errors():
    y = gg.compile(f)(x)
```

Eight rules ship. [docs/errors.md](docs/errors.md) lists them. This layer is secondary to the mapping and stays opt-in.

## Install

GGEZ is not on PyPI yet. From the repository root:

```
python -m pip install -e .
```

Requires Python 3.12+ and JAX 0.4.30 or newer (declared `<1.0`; verified with 0.12.2 on Windows).

## Documentation

- [SPEC.md](SPEC.md): compatibility contract, architecture, and stability policy.
- [docs/mapping.md](docs/mapping.md): every GGEZ name and its JAX target.
- [docs/errors.md](docs/errors.md): the error explanation rules.
- [docs/coverage.md](docs/coverage.md): JAX namespaces, mirrored or native-only.

## Development

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

On Linux or macOS, use `.venv/bin/python` instead. Regenerate the docs and stubs after an API change:

```
.venv\Scripts\python tools\generate.py
.venv\Scripts\python tools\audit_coverage.py
```

## License

Apache-2.0.
