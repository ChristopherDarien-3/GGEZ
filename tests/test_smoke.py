import numpy as np

import ggez as gg


def loss(x):
    return gg.sum(x**2)


def test_readme_example_end_to_end():
    x = gg.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(gg.grad(loss)(x), [2.0, 4.0, 6.0])
    assert gg.compile(loss)(x) == 14.0


def test_compile_wraps_grad():
    fast_grad = gg.compile(gg.grad(loss))
    np.testing.assert_allclose(fast_grad(gg.array([1.0, 2.0, 3.0])), [2.0, 4.0, 6.0])


def test_batch_map_applies_the_function_per_element():
    np.testing.assert_allclose(
        gg.batch_map(lambda x: x**2)(gg.array([1.0, 2.0, 3.0])), [1.0, 4.0, 9.0]
    )


def test_scan_carries_state_across_steps():
    def step(carry, x):
        carry = carry + x
        return carry, carry

    final, history = gg.scan(step, 0.0, gg.array([1.0, 2.0, 3.0]))
    assert final == 6.0
    np.testing.assert_allclose(history, [1.0, 3.0, 6.0])


def test_conditional_picks_one_branch():
    add = lambda x: x + 1.0
    sub = lambda x: x - 1.0
    np.testing.assert_allclose(gg.conditional(True, add, sub, 1.0), 2.0)
    np.testing.assert_allclose(gg.conditional(False, add, sub, 1.0), 0.0)


def test_while_loop_stops_when_the_condition_is_false():
    def condition(state):
        count, _ = state
        return count < 5

    def body(state):
        count, total = state
        return count + 1, total + count

    count, total = gg.while_loop(condition, body, (0, 0))
    assert (int(count), int(total)) == (5, 10)


def test_random_key_is_deterministic():
    key = gg.random_key(0)
    np.testing.assert_array_equal(
        gg.random_uniform(key, (3,)), gg.random_uniform(key, (3,))
    )


def test_split_and_fold_in_produce_new_streams():
    key = gg.random_key(0)
    base = gg.random_uniform(key, (3,))
    for new_key in (gg.random_split(key)[0], gg.random_fold_in(key, 1)):
        assert not np.array_equal(gg.random_uniform(new_key, (3,)), base)


def test_tree_helpers_work_on_nested_structures():
    result = gg.tree.map(lambda x: x + 1, {"a": 1, "b": (2, 3)})
    assert gg.tree.structure(result) == gg.tree.structure({"a": 0, "b": (0, 0)})
    np.testing.assert_allclose(np.array(gg.tree.leaves(result)), [2, 3, 4])


def test_device_round_trip():
    x = gg.array([1.0, 2.0])
    np.testing.assert_allclose(gg.device_get(gg.device_put(x)), [1.0, 2.0])
    assert len(gg.devices()) >= 1


def test_linalg_solve_and_det():
    matrix = gg.array([[2.0, 1.0], [1.0, 3.0]])
    rhs = gg.array([1.0, 2.0])
    solution = gg.solve(matrix, rhs)
    np.testing.assert_allclose(gg.matmul(matrix, solution), rhs, atol=1e-6)
    np.testing.assert_allclose(gg.det(matrix), 5.0, atol=1e-6)


def test_softmax_normalizes():
    probs = gg.softmax(gg.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(gg.sum(probs), 1.0, atol=1e-6)
    weights = np.exp([0.0, 1.0, 2.0])
    np.testing.assert_allclose(probs, weights / weights.sum(), atol=1e-6)
