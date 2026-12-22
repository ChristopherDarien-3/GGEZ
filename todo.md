# GGEZ 0.3 to 1.0, working checklist

Playbook: Autonomous run (poteto-mode). Exit condition: every roadmap item through 1.0 shipped, SPEC.md has no open decisions, version is 1.0.0, full suite green. Kept uncommitted per the harness rule.

1. Exit condition stated as a checkable predicate. done: "0.3, 0.4, 0.5, and 1.0 items shipped, decisions resolved, version 1.0.0, pytest green."
2. Wake mechanism. none available: this session has no loop or wake tool, so the run happens inside the active turn.
3. Iteration 1 (0.3). Device aliases, nine more linalg names, tree decision: tree stays module-qualified because `jax.tree_map` and friends existed at top level in JAX 0.4.30. Verified by the suite.
4. Iteration 2 (0.4). Four new error rules (traced-to-NumPy, non-concrete boolean index, invalid argument type, tracer leak), each with a real trigger test, plus generated docs/errors.md.
5. Iteration 3 (0.5). `nn`, `scipy`, `image`, and `sharding` proxies, coverage audit, stub and mapping generation, and a freshness test for generated files.
6. Iteration 4 (1.0). Resolved every open decision, added the stability policy, bumped to 1.0.0, rewrote SPEC.md.
7. Verify. done: `.venv\Scripts\python.exe -m pytest -q` -> 201 passed, JAX 0.12.2, Windows, Python 3.14.
8. Commits. pending: `user.email` is unset and the user reviews first.
9. PR. skip: no remote and no PR requested.

Subagent delegation: not done, deviation recorded. One writer, one cohesive API surface, and no worktree isolation without commits.
