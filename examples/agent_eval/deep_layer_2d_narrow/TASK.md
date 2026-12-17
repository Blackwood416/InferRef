# Agent task: repair the multi-step multi-layer stack engine

The host-side visible testcase runs a synthetic decoder stack over several
steps and layers, producing a hidden-state output for every step. The NumPy
engine in `engine.py` completes successfully but does not numerically match the
reference across the full sequence.

Use InferRef's structured Agent tools to locate and repair the mismatch.

Constraints:

- You may edit only `engine.py`.
- Do not edit the task or create additional files.
- Do not copy reference output tensors into engine output.
- Keep the implementation general for every batch size, step count, layer
  count, and hidden size.
- Finish only when `inferref_run_engine` returns `status: pass`.
- Use at most ten engine runs.
