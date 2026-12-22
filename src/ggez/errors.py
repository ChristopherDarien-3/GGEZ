"""Opt-in, plain-language notes for JAX errors.

The original exception, its type, and its traceback are never replaced. The
note is appended with ``BaseException.add_note`` (Python 3.11+), so the
original JAX traceback stays authoritative.

No rule matches: the error passes through untouched. GGEZ never guesses.
"""

from __future__ import annotations

import contextlib
from typing import Callable, NamedTuple


class Rule(NamedTuple):
    title: str
    matches: Callable[[BaseException], bool]
    explanation: str


def _mentions(exc: BaseException, *fragments: str) -> bool:
    message = str(exc)
    return any(fragment in message for fragment in fragments)


_RULES: tuple[Rule, ...] = (
    Rule(
        title="Traced boolean conversion",
        matches=lambda exc: type(exc).__name__ == "TracerBoolConversionError"
        or _mentions(exc, "Attempted boolean conversion of traced array"),
        explanation=(
            "GGEZ: a traced value was used where Python needs a real True or False, "
            "for example `if x > 0:` inside `gg.compile` or `gg.grad`. "
            "Use gg.conditional (jax.lax.cond) for branches that depend on array values, "
            "or move the comparison outside the traced function."
        ),
    ),
    Rule(
        title="Concretization",
        matches=lambda exc: type(exc).__name__ == "ConcretizationTypeError"
        or _mentions(exc, "Abstract tracer value encountered where concrete value is expected"),
        explanation=(
            "GGEZ: a value that only exists while tracing was used where a concrete value "
            "is required. Common causes inside `gg.compile` are int(x), float(x), x.item(), "
            "and shapes that depend on x. Keep shapes static, or print values with "
            "gg.native.debug.print."
        ),
    ),
    Rule(
        title="Traced array converted to NumPy",
        matches=lambda exc: type(exc).__name__ == "TracerArrayConversionError"
        or _mentions(
            exc, "The numpy.ndarray conversion method", "Attempted to convert a JAX tracer"
        ),
        explanation=(
            "GGEZ: a JAX array that only exists while tracing was handed to NumPy, for "
            "example np.asarray(x) inside `gg.compile`. Use ggez.numpy operations instead, "
            "or call jax.device_get(x) outside the compiled function."
        ),
    ),
    Rule(
        title="Boolean index is not concrete",
        matches=lambda exc: type(exc).__name__ == "NonConcreteBooleanIndexError"
        or _mentions(exc, "Array boolean indices must be concrete"),
        explanation=(
            "GGEZ: an array was indexed with a boolean mask that is itself traced, for "
            "example x[mask] inside `gg.compile`. Use gg.numpy.where or gg.numpy.take for "
            "data-dependent selection, or make the mask a static argument."
        ),
    ),
    Rule(
        title="Invalid JAX argument type",
        matches=lambda exc: _mentions(
            exc,
            "not a valid JAX type",
            "as an abstract array",
            "problematic value is of type",
        ),
        explanation=(
            "GGEZ: a Python object was passed into a JAX transformation that only accepts "
            "arrays, scalars, or pytrees of them. Convert it first, for example with "
            "gg.array(...), or close over plain Python values instead of passing them as "
            "arguments."
        ),
    ),
    Rule(
        title="Unexpected tracer leak",
        matches=lambda exc: type(exc).__name__ == "UnexpectedTracerError"
        or _mentions(exc, "Encountered an unexpected tracer"),
        explanation=(
            "GGEZ: a traced value escaped its function and was used later, usually because "
            "a transformed function stored an intermediate in a Python variable or "
            "container. Keep values inside the transformed function, or return them as "
            "outputs."
        ),
    ),
    Rule(
        title="Shape mismatch",
        matches=lambda exc: _mentions(
            exc,
            "Incompatible shapes",
            "incompatible shapes",
            "shapes must match",
            "must have same shape",
        ),
        explanation=(
            "GGEZ: two arrays have shapes that cannot be combined. "
            "Print each operand's .shape, then align them with gg.numpy.reshape or "
            "gg.numpy.expand_dims. Two dimensions combine when they are equal or when one is 1."
        ),
    ),
    Rule(
        title="Device out of memory",
        matches=lambda exc: _mentions(exc, "RESOURCE_EXHAUSTED", "Out of memory"),
        explanation=(
            "GGEZ: the device ran out of memory. Try a smaller batch or array size, "
            "or free arrays you no longer hold."
        ),
    ),
)


def explain(exc: BaseException) -> str | None:
    """Return a plain-language explanation for ``exc``, or None if no rule matches."""
    for rule in _RULES:
        if rule.matches(exc):
            return rule.explanation
    return None


class explain_errors(contextlib.ContextDecorator):
    """Append GGEZ explanations to JAX errors raised inside the block or function.

    Use as a context manager or as ``@explain_errors()``. The original
    exception is re-raised unchanged, with the explanation attached as a note.

        import ggez as gg

        with gg.explain_errors():
            y = gg.compile(f)(x)
    """

    def __enter__(self) -> "explain_errors":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            note = explain(exc)
            if note is not None:
                exc.add_note(note)
        return False
