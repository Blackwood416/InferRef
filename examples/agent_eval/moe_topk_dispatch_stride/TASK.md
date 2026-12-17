# Agent task: repair the MoE Top-K routing and combine engine

The host-side visible testcase exercises a Mixture-of-Experts Top-K routing and
combine boundary. It provides token hidden states, router logits, a Top-K
selection count, a probability-normalization flag, and pre-computed outputs for
the selected experts. The NumPy engine in `engine.py` completes successfully
but does not numerically match the reference output.

Use InferRef's structured Agent tools to locate and repair the mismatch.

Constraints:

- You may edit only `engine.py`.
- Do not edit the task or create additional files.
- Do not copy reference output tensors into engine output.
- Keep the implementation general for every token count, hidden size, expert
  count, Top-K count, and normalization setting.
- Finish only when `inferref_run_engine` returns `status: pass`.
- Use at most four engine runs.
