---
paths:
  - "tests/**"
---

# Tests

- Test at the public interface of the owning module; assert on returned values, never on internals or call order.
- Expected values are independent literals or hand-worked examples, never a recomputation using the code under test.
- Names use `CONTEXT.md` words and state the behaviour: `test_slice_paths_come_from_manifest`. One behaviour per test.
- Inputs are small synthetic tensors or `tmp_path` fixtures from `tests/conftest.py`; a test never touches Raw Data, the Cache or `Z:`. The default suite runs in about 2 min (the training-run seam tests are most of it), with the GPUs visible: never with `CUDA_VISIBLE_DEVICES` empty (`CLAUDE.md` hard rule 9).
- Tests needing CUDA or the Cache, or running for minutes, are marked `@pytest.mark.slow`; the default run deselects them.
- A docstring that repeats the test name is deleted; tests need no docstrings.
- Iterate on a single file; run the full suite once before committing.
