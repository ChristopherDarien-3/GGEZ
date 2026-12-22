import numpy as np
import jax
import jax.numpy as jnp
import pytest

from ggez import explain_errors


def raise_tracer_bool():
    jax.jit(lambda x: x if x > 0 else -x)(jnp.array(1.0))


def raise_concretization():
    jax.jit(lambda x: int(x))(jnp.array(1.0))


def raise_shape_mismatch():
    jnp.ones((2, 3)) + jnp.ones((4,))


def raise_tracer_to_numpy():
    jax.jit(lambda x: np.asarray(x))(1.0)


def raise_boolean_index():
    jax.jit(lambda x, i: x[i])(jnp.arange(3), jnp.array([True, False, True]))


def raise_invalid_type():
    jax.jit(lambda x: x)(object())


def raise_unexpected_tracer():
    captured = None

    @jax.jit
    def f(x):
        nonlocal captured
        captured = x
        return x

    f(1.0)
    jax.jit(lambda x: x + captured)(1.0)


TRIGGERS = [
    raise_tracer_bool,
    raise_concretization,
    raise_shape_mismatch,
    raise_tracer_to_numpy,
    raise_boolean_index,
    raise_invalid_type,
    raise_unexpected_tracer,
]
TRIGGER_IDS = [trigger.__name__ for trigger in TRIGGERS]


def unhandled_error(trigger):
    with pytest.raises(Exception) as info:
        trigger()
    return info.value


def ggez_notes(exc):
    return [note for note in getattr(exc, "__notes__", []) if note.startswith("GGEZ:")]


@pytest.mark.parametrize("trigger", TRIGGERS, ids=TRIGGER_IDS)
def test_original_error_is_preserved_and_explained(trigger):
    original = unhandled_error(trigger)
    baseline_notes = set(getattr(original, "__notes__", []))
    assert not ggez_notes(original)

    with pytest.raises(type(original)) as info:
        with explain_errors():
            trigger()

    notes = getattr(info.value, "__notes__", [])
    assert ggez_notes(info.value), notes
    assert baseline_notes <= set(notes)


def test_unmatched_errors_pass_through_untouched():
    with explain_errors():
        with pytest.raises(KeyError) as info:
            {}["missing"]
    assert not getattr(info.value, "__notes__", [])


def test_explain_errors_works_as_a_decorator():
    @explain_errors()
    def run():
        jnp.ones((2, 3)) + jnp.ones((4,))

    with pytest.raises(Exception) as info:
        run()
    assert any(note.startswith("GGEZ:") for note in info.value.__notes__)
