# GGEZ technical specification (v1.0)

Status: 1.0, 2026-12-23. Every roadmap item shipped. Verified against JAX 0.12.2 on Windows, Python 3.14.

## Goal

GGEZ is a 1:1 simplified JAX API. Every GGEZ name resolves to the JAX object it maps to. GGEZ changes names, namespaces, and error messages. It never changes computation. The mapping is the product. Error explanations and utilities are secondary and must not grow into the product.

## Non-goals

- No ML layers, models, optimizers, or training loops.
- No replacement for JAX's engine, compiler, or array type.
- No hiding of JAX concepts: explicit random keys, immutability, tracing.
- No new abstractions over arrays or functions.

## Principles

| Principle | What it forces in the code |
| --- | --- |
| 1:1 mapping | One registry row per flat name, one proxy module per JAX namespace, no GGEZ-only numeric code. |
| Predictability | A GGEZ alias is the same object as its JAX target, so behavior cannot diverge. |
| Readability | Full-word names where they do not collide with JAX names (`compile`, `jacobian_forward`). |
| Transparency | `ggez.native` exposes JAX untouched. GGEZ never monkeypatches JAX. |
| Zero reinvention | JAX computes. GGEZ only resolves names. |

## Compatibility contract

1. Identity. `gg.mean is jax.numpy.mean` holds for every flat alias, and `getattr(ggez.numpy, name) is getattr(jax.numpy, name)` holds for every public name. The test suite enforces both.
2. No mutation of JAX. GGEZ never edits docstrings, config, or attributes of JAX objects, and changes no global state at import.
3. Version window. `pyproject.toml` declares `jax>=0.4.30,<1.0`. If a JAX upgrade removes a mapped name, `import ggez` fails with `GGEZMappingError` listing every missing target and the installed JAX version.
4. Native interop. JAX arrays, pytrees, and functions pass through unchanged. GGEZ defines no wrapper types.
5. Platform support is JAX's own. Verified in this environment on Windows, Python 3.14, JAX 0.12.2.
6. No global random state. Keys stay explicit.
7. Stability. Inside a major version, flat names are never removed. A row is repointed only when JAX removes the old target, and the release notes say so. Proxied names follow the installed JAX by definition.

## Architecture

Three mechanisms, no more:

```
ggez/
├── docs/                    generated documentation
├── src/ggez/
│   ├── __init__.py          flat namespace built from the registry
│   ├── _registry.py         the alias table, the single source of truth
│   ├── _proxy.py            PEP 562 delegation for mirrored namespaces
│   ├── numpy.py             proxy over jax.numpy
│   ├── lax.py               proxy over jax.lax
│   ├── random.py            proxy over jax.random
│   ├── tree.py              proxy over jax.tree
│   ├── debug.py             proxy over jax.debug
│   ├── config.py            proxy over jax.config
│   ├── linalg.py            proxy over jax.numpy.linalg
│   ├── nn.py                proxy over jax.nn
│   ├── scipy.py             proxy over jax.scipy
│   ├── image.py             proxy over jax.image
│   ├── sharding.py          proxy over jax.sharding
│   ├── native.py            the escape hatch
│   └── errors.py            opt-in error explanations
├── tests/
└── tools/
    ├── generate.py          docs and stubs from the registry
    └── audit_coverage.py    coverage report
```

Registry. `ALIASES` is a tuple of `(ggez name, jax module path, attribute)`. It drives the flat namespace, the parity tests, and the collision checks. Adding a flat name means adding one row.

Proxy. Each mirrored module installs a module-level `__getattr__` that delegates to its JAX module. Every name works, including names added in future JAX versions, without enumeration. Each proxy records its target as `_jax_target`, so the tests, the stub generator, and the coverage audit discover namespaces instead of listing them.

## Why the submodules mirror JAX

The first proposal split `jax.numpy` across `ggez.array` and `ggez.math`. That breaks the 1:1 mapping at the import level and creates placement questions: is `dot` array or math? GGEZ instead mirrors JAX's namespaces (`ggez.numpy`, `ggez.lax`, `ggez.random`, `ggez.tree`, `ggez.debug`, `ggez.config`, `ggez.linalg`, `ggez.nn`, `ggez.scipy`, `ggez.image`, `ggez.sharding`) and keeps the beginner surface in one flat namespace. Array, math, autodiff, and compile are documentation tags, not modules. Every other JAX namespace stays reachable through `ggez.native`, and `docs/coverage.md` lists them.

## Flat namespace rules

- Names are unique and never shadow a GGEZ submodule.
- Collision policy: if a flat name already exists in `jax` or `jax.numpy`, the row must point at that exact object. Otherwise the name stays module-qualified. Example: `gg.split` is `jax.numpy.split`, and the random split is `ggez.random.split`.
- No star import. Flat names shadow builtins (`sum`, `min`, `max`, `compile`). Use `import ggez as gg`.

The complete surface is `src/ggez/_registry.py`, rendered in `docs/mapping.md`.

## Aliases, not wrappers

A row becomes `gg.name = jax_object`, never `def name(...): return jax_object(...)`. Consequences:

- Zero call overhead.
- `jit`, `grad`, and `inspect.signature` see the original JAX function.
- GGEZ cannot drift from JAX behavior.

GGEZ cannot attach its own docstring to an alias without mutating JAX, which rule 2 forbids. Friendly documentation lives in GGEZ's docs, keyed by name. Dynamic installation also hides flat names from static analyzers, so `tools/generate.py` writes `src/ggez/__init__.pyi`, one `.pyi` per mirrored namespace, and `py.typed`. A test fails when those are stale.

## Naming decisions

| GGEZ | JAX | Note |
| --- | --- | --- |
| `compile` | `jit` | Beginner word. Shadows the builtin only inside the `ggez` namespace. |
| `disable_compile` | `disable_jit` | |
| `jacobian_forward` | `jacfwd` | |
| `jacobian_reverse` | `jacrev` | |
| `conditional` | `lax.cond` | |
| `batch_map` | `vmap` | `jnp.vectorize` already exists with NumPy's loop semantics, so `gg.vectorize` would violate the collision policy. `batch_map` is a full word with no JAX collision. |
| `random_key` | `random.key` | Typed keys are the modern API. `PRNGKey` is legacy and stays reachable as `ggez.random.PRNGKey`. |
| `parallel_map` (not curated) | `pmap` | `pmap` is legacy. It stays reachable as `ggez.native.jax.pmap`, and GGEZ points users to sharded `jit` or `jax.shard_map`. |
| `tree_map` and friends (not curated) | `jax.tree.*` | `jax.tree_map` and friends were top-level names in JAX 0.4.30, so a flat `tree_map` could disagree with JAX's own name across the supported window. Tree helpers stay module-qualified under `ggez.tree`. |
| `configure` (not curated) | `jax.config.update` | `jax.config` is an instance, not a module, so the registry cannot express this target. Use `gg.config.update(name, value)`. |

## Error explanations

`gg.explain_errors` is an opt-in context manager and decorator:

- It never replaces the exception. The type, object, and traceback are preserved. It appends a note with `BaseException.add_note` (Python 3.11+).
- It is never active by default. No hidden behavior.
- Rules match on the exception type name and message fragments, not on imported JAX exception classes, so a JAX upgrade that moves a class does not break the layer. The trigger tests catch message drift.
- When no rule matches, the error passes through untouched.
- The original JAX traceback stays authoritative. Notes give the likely cause and the GGEZ-level fix.

Eight rules ship: traced boolean conversion, concretization, traced array converted to NumPy, non-concrete boolean index, invalid JAX argument type, tracer leak, shape mismatch, and device out of memory. `docs/errors.md` is generated from the rule table.

## Generated artifacts

`tools/generate.py` derives `docs/mapping.md`, `docs/errors.md`, the type stubs, and `py.typed` from the registry and the error rule table. It has a `--check` mode, and the suite fails when any generated file is stale. `tools/audit_coverage.py` writes `docs/coverage.md`, a snapshot of public JAX names per mirrored namespace and the native-only namespaces.

## Testing

The suite asserts the contract, not internals:

| Test file | Claim |
| --- | --- |
| `test_registry.py` | Rows are unique, do not shadow submodules, and every flat name is the JAX object. A broken row raises a named mapping error. |
| `test_namespace_parity.py` | Every discovered proxy resolves every public name of its target to the same object (equal result for `jax.config` instance attributes). Unknown names raise a GGEZ-attributed AttributeError. The escape hatch is native JAX. |
| `test_collisions.py` | No flat name silently disagrees with a same-named object in `jax` or `jax.numpy`. |
| `test_errors.py` | For each of seven real JAX errors: the original error type and notes are preserved and a GGEZ note is appended. Unmatched errors are untouched. The decorator form works. |
| `test_smoke.py` | The README example, `compile(grad(...))`, `batch_map`, `scan`, `conditional`, `while_loop`, random-key determinism, tree helpers, device round trip, linalg, and softmax produce hand-derived values. |
| `test_generated_artifacts.py` | `tools/generate.py --check` passes, so docs and stubs match the source of truth. |

Run: `.venv\Scripts\python.exe -m pytest -q`. Result at this commit: 201 passed, JAX 0.12.2, Windows, Python 3.14.

The minimum JAX (0.4.30) cannot be installed on Python 3.14, so CI (`.github/workflows/test.yml`) covers the declared floor, not the development environment.

## Versioning

GGEZ follows semver. The JAX range is part of the compatibility contract. A JAX bump requires running the suite, then either updating a moved row or narrowing the range. Releases publish the verified JAX versions.

## Roadmap

| Version | Scope | Status |
| --- | --- | --- |
| 0.1 | Flat aliases for array, math, autodiff, and compile; mirrored namespaces; error preview; suite. | shipped |
| 0.2 | Random keys and basic distributions, `batch_map`, `scan`, `conditional`, `while_loop`; `pmap` declined. | shipped |
| 0.3 | Tree namespace decision, device aliases, full linalg curation. | shipped |
| 0.4 | Eight error rules, generated error docs. | shipped |
| 0.5 | `nn`, `scipy`, `image`, and `sharding` namespaces; coverage audit; stubs; generated mapping docs. | shipped |
| 1.0 | Stable interface, resolved decisions, stability policy. | shipped |

## Resolved decisions

- Distribution name: `ggez` has no PyPI distribution as of 2026-12-23 (`pip index versions ggez`). Recheck before publishing.
- No REPL-wide error hook. The error layer stays an explicit context manager or decorator, because a global hook changes behavior outside the user's code.
- `configure` is declined. `gg.config.update` is the path.
- The `vmap` alias is `batch_map`.
- `pmap` is declined as a curated name.
- Type stubs are generated, not hand-written.
