# Agent task: repair the quantized KV-cache decode engine

The host-side visible testcase runs a multi-step INT8 KV-cache append and
grouped-query attention decode engine. The cache has shape
`[batch, kv_heads, capacity, head_dim]`, and the engine processes one prefill
step followed by several decode steps while writing per-step attention outputs.
The NumPy engine in `engine.py` completes successfully but does not numerically
match the reference across the full sequence.

Use InferRef's structured Agent tools to locate and repair the mismatch.

Constraints:

- You may edit only `engine.py`.
- Do not edit the task or create additional files.
- Do not copy reference output tensors into engine output.
- Keep the implementation general for every batch size, KV head count, GQA
  ratio, cache capacity, head dimension, and valid decode step count.
- Finish only when `inferref_run_engine` returns `status: pass`.
- Use at most four engine runs.
