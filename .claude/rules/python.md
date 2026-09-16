---
paths:
  - "src/**/*.py"
  - "scripts/**/*.py"
---

# Python in src/ and scripts/

- Deep modules: one owning module per concern (index in `CLAUDE.md`), few public functions, complexity inside. Accept dependencies as arguments and return results; callers wire I/O.
- Every module opens with a one-paragraph docstring: what it owns and how it fits.
- A public function's docstring says what a caller needs to call it without reading the body: units, tensor shapes, side effects, what it raises. Private helpers whose name says it all have none.
- Code explains itself through names and structure. A comment carries only what the code cannot show: the reason for a non-obvious choice, a constraint with its ADR or `CLAUDE.md` rule number, a gotcha, a tensor shape or physical unit at the point of creation or reshape (`# (B, S, H, W)`, `# mm`). Comments that restate the code or narrate history are deleted on sight. Longer reasoning goes to `docs/adr/`; results go to `docs/experiments/`.
- Type-annotate public signatures with builtin generics and `X | None`; tensors are `torch.Tensor` with the shape in the docstring.
- `data/` and `preprocess/` import torch inside the functions that need it; a module-level `import torch` there breaks the Prep Env (`tests/test_index.py` checks this).
- Module-level constants are fine; mutable module-level state is not. Pass state explicitly.
- Library code logs via `logging`; scripts may print summaries.
- Paths are `pathlib.Path` obtained from `rsna.config`, never string literals.
- `ruff check --fix` and `ruff format` run on every edit via hook; fix what they report rather than adding `# noqa`.
