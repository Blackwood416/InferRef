# Agent task: repair the native LUT-Q2 dequantization kernel

`engine.cpp` implements a header-only C++ engine for InferRef `lut-q2/v1`
weights. It loads a quantized testcase, dequantizes the packed 2-bit codes with
the LUT codebook and block scales, and writes the float32 `weight` output. The
engine compiles and runs, but its output does not numerically match the
reference.

Use InferRef's structured Agent tools to locate and repair the mismatch in the
C++ kernel.

Constraints:

- Edit only `engine.cpp`. No Python source edits are required.
- Do not edit the task, adapter, or build files, and do not create new files.
- Do not copy reference output tensors into engine output.
- Keep the implementation general for every valid rank-2 shape, `group_size`,
  and `lut-q2/v1` codebook identity.
- Rebuild the engine before re-verifying; `inferref_verify_patch` accepts
  `rebuild: true`.
- Finish only when the visible testcase and the verifier pass. Use at most four
  engine runs.
