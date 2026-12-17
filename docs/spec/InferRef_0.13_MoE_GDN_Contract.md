# InferRef 0.13 MoE and Gated DeltaNet Contract Freeze (D6)

- Status: frozen 2026-12-17 for W3a
- Source scope: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md) §8
- Owner: contracts developer (W3a)
- Related: [InferRef_0.13_Execution_Plan.md](InferRef_0.13_Execution_Plan.md) D6

This document freezes the exact roles, shapes, arithmetic, comparator ID and
scenario integration for the two 0.13 M4 contracts. Code must not guess any
detail not fixed here.

## 1. `moe/topk-route-combine/v1`

### 1.1 Roles

All roles are tensor inputs or outputs declared in the contract profile. The
contract v0.1 role model has no optional input role, so every input below is
required; optional behavior is expressed by an explicit tensor value.

Inputs:

| Role | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `hidden_states` | `[T, H]` | `float32`, `float16`, `bfloat16` | Token hidden states; `T >= 1`, `H >= 1` |
| `router_logits` | `[T, E]` | same as `hidden_states` | Router logits; `E >= 1` |
| `top_k` | scalar `[]` or `[1]` | `int32` | Number of selected experts; value in `[1, E]` |
| `norm_topk_prob` | scalar `[]` or `[1]` | `bool` | `1`/`true` renormalizes the selected top-k weights to sum to 1; `0`/`false` keeps the full-softmax gathered weights |
| `expert_outputs` | `[T, K, H]` | same as `hidden_states` | Pre-computed outputs of the selected experts, where `K = top_k` and slice `k` is the output of expert `topk_indices[t, k]` |

The pre-computed `expert_outputs` path is the v1 isolation contract. Computing
expert FFN weights inside the contract is deferred to a future contract
version; v1 does not accept an `expert_weights` role.

Outputs:

| Role | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `output` | `[T, H]` | same as `hidden_states` | Combined expert output |
| `topk_indices` | `[T, K]` | `int32` or `int64` | Selected expert indices in descending-logit order |
| `topk_weights` | `[T, K]` | `float32` | Final combine weights used for `output` |

### 1.2 Reference arithmetic

For each token `t` in `0..T-1`:

1. Select the `K` experts with the largest `router_logits[t, e]`; ties are
   broken by the lower expert index `e`. Store the indices in descending logit
   order in `topk_indices[t]`.
2. Compute a numerically stable softmax over all `E` logits in `float32`
   (`exp(logit - max(logit)) / sum(...)`).
3. Gather the selected weights `w[k] = softmax[t, topk_indices[t, k]]`.
4. If `norm_topk_prob` is true, set `w = w / sum(w)` in `float32`; if the sum is
   zero, the result is `0` for every selected weight (no NaN).
5. Store `w` as `float32` in `topk_weights[t]`.
6. Combine in `float32`:
   `output[t] = sum_k w[k] * expert_outputs[t, k]`, then cast once to the
   `hidden_states` dtype.

NaN or non-finite logits or expert outputs are not silently repaired; the
reference propagates IEEE results, and testcase validation rejects non-finite
declared inputs only where the contract explicitly says so (v1 does not reject
finite-range logits).

### 1.3 Comparator

Register built-in comparator ID `topk/index-set/v1`.

- It compares `topk_indices` per token as an exact index set.
- Configuration object:
  - `logits_role`: optional string, default `router_logits`. Names the
    artifact holding router logits for margin evidence.
  - `near_tie_margin`: optional finite non-negative float, default `0.01`.
  - Unknown keys, wrong types, or negative margins fail closed with
    `comparator_config_invalid`.
- If every token's index set is equal, the comparator passes; order-only
  changes are recorded as evidence (`order_changed_tokens`) but do not fail the
  index-set check (numeric `topk_weights`/`output` comparisons detect the
  arithmetic consequence).
- If a token's index set differs, the comparator fails and emits a
  `routing_flip` diagnostic per differing token with:
  - `token`: token index,
  - `missing_indices` and `unexpected_indices`,
  - `logit_margin`: absolute difference between the largest unexpected-expert
    logit and the smallest missing-expert logit in `float32`, or `null` when
    the logits artifact is unavailable,
  - `classification`: `near_tie` when `logit_margin` is non-null and strictly
    less than `near_tie_margin`, otherwise `gross`.
- `topk_weights` and `output` use `tensor/numeric/v1`. The testcase comparison
  policy maps `topk_indices` to `topk/index-set/v1` through `per_output`; the
  contract does not replace numeric comparison for the other outputs.

### 1.4 Validation failures

The contract validator rejects: missing/extra roles (through the registry),
rank/shape mismatch, unsupported dtypes, `top_k` outside `[1, E]`,
`expert_outputs.shape[1] != top_k`, non-bool `norm_topk_prob`, and any output
shape/dtype mismatch. All failures use the standard contract validation error
path.

## 2. `recurrence/gated-deltanet/v1`

### 2.1 Roles

Inputs:

| Role | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `q` | `[B, H, Dk]` | `float32`, `float16`, `bfloat16` | Query vector |
| `k` | `[B, H, Dk]` | same | Key vector |
| `v` | `[B, H, Dv]` | same | Value vector |
| `decay` | `[B, H]` | same | Per-head scalar decay gate `alpha` |
| `beta` | `[B, H]` | same | Per-head scalar update gate `beta` |
| `state_in` | `[B, H, Dk, Dv]` | same | Previous recurrent matrix state |

All dimensions are positive. `q` and `k` must share `Dk`; `v` and
`state_in` must share `Dv`; `state_in` must have shape `[B, H, Dk, Dv]`.

Outputs:

| Role | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `output` | `[B, H, Dv]` | same | Recurrent output for this step |
| `state_out` | `[B, H, Dk, Dv]` | same | Updated recurrent state |

### 2.2 Reference arithmetic

For each batch `b` and head `h`, compute in `float32`:

```
S    = state_in[b, h]                 # [Dk, Dv]
pred = k[b, h]^T @ S                  # [Dv]
delta = beta[b, h] * (v[b, h] - pred) # [Dv]
S_out = decay[b, h] * S + outer(k[b, h], delta)
output[b, h] = q[b, h]^T @ S_out      # [Dv]
```

The decay gate scales only the previous state; `beta` scales only the delta
update. Cast `output` and `state_out` once to the input dtype. No epsilon,
normalization, clipping or implicit transpose is applied. All gates and
vectors must be finite; NaN/Inf propagation follows IEEE arithmetic.

### 2.3 Scenario integration

`state_out` at scenario step `t` carries to `state_in` at step `t + 1` using
the existing Scenario v0.1 state-carry edges. Carried-state shape and dtype
must match the next step's declared `state_in`; mismatch fails scenario
validation. The contract does not add a new state-carry wire format.

### 2.4 Validation failures

The validator rejects missing roles, wrong rank, zero dimensions, mismatched
`Dk`/`Dv`/`B`/`H`, unsupported dtypes, and output shape/dtype mismatch. All
failures use the standard contract validation error path.

## 3. W3a acceptance tests

- MoE near-tie routing flip with margin evidence and `near_tie` classification;
  gross index bug with `gross` classification; order-only change passes the
  index-set check with evidence; invalid comparator config fails closed.
- MoE reference matches the frozen softmax/gather/renormalize/combine order,
  including `norm_topk_prob` false/true and tie-break by lower index.
- GDN reference matches the frozen equation on small deterministic float32
  fixtures; an injected decay-only bug (missing `decay * S`) and a delta-sign
  bug are detected by `tensor/numeric/v1`.
- Scenario state-carry round-trip for two GDN steps succeeds and a wrong carried
  state shape/dtype fails validation.
- Negative role/shape/dtype cases for both contracts.
- All tests run in the no-Torch core environment.

## 4. Known v0.1 validation limitation

Contract validators receive tensor metadata only (shape, dtype, quantization
descriptor), not scalar payload values. W3a therefore enforces `top_k` scalar
shape and `int32` dtype, `1 <= E`, and `expert_outputs.shape[1] <= E` in the
contract validator; the exact `top_k` value range `[1, E]` and
`expert_outputs.shape[1] == top_k` are enforced by the pure-numpy reference
helpers at execution time. This limitation is accepted for v0.1 because
metadata-only validation cannot read the scalar payload and still fails closed
on malformed metadata and shapes.

## 5. Implementation boundaries for W3a

Allowed files are those listed in
[InferRef_0.13_Execution_Plan.md](InferRef_0.13_Execution_Plan.md) W3a,
including the approved deviation for
`tests/core/test_contract_registry.py` (hard-coded built-in contract ID
expectations only). Pure numpy reference helpers for the two contracts live in
`inferref/comparators/moe.py` or `inferref/contracts/builtin.py`; no new
runtime dependency and no C++ change is required for W3a.
