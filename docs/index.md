# InferRef documentation

## Start here

- [Installation, quick start, and current limitations](../README.md)
- [Agent workflow and capability preflight](AGENT_WORKFLOW.md)
- [Alignment sessions and planning](spec/InferRef_0.10_Alignment_Orchestrator.md)
- [Suite execution and count semantics](spec/InferRef_Suite_v0.1.md)
- [Building and distributing packages](DISTRIBUTION.md)

## Build an integration

- [Extension guide](EXTENDING.md) and [semantic plugins](semantic-plugins.md)
- [Engine adapter contract v0.2](spec/InferRef_Engine_Adapter_v0.2.md)
- [2D alignment and Adapter v0.3](spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
- [0.13 scaled FP8 and offline importers](spec/InferRef_0.13_Scaled_FP8_Importers.md),
  [quantized KV cache](spec/InferRef_0.13_KV_Cache_Contract.md), and
  [sub-byte/LUT quantization](spec/InferRef_0.13_Subbyte_LUT_Contract.md)
- [MoE / Gated DeltaNet contracts](spec/InferRef_0.13_MoE_GDN_Contract.md)
- [Comparator plugins](spec/InferRef_0.9_Semantic_Validation.md)
- [Native FP8 and quantization implementation plan](spec/InferRef_Quantization.md)
- [Stateful scenarios](spec/InferRef_Scenario_v0.1.md)
- [Agent protocol](spec/InferRef_Agent_Protocol_v0.1.md)
- [XPU/SYCL guide](xpu-sycl.md)

## Reference and project history

- [Trace IR and frozen wire types](spec/InferRef_Trace_IR_v0.1.md)
- [Overall specification and roadmap](spec/InferRef_SPEC.md)
- [0.12 core infrastructure plan](spec/InferRef_0.12_Core_Infrastructure.md),
  [execution plan](spec/InferRef_0.12_Execution_Plan.md), and
  [W8A8 contract freeze](spec/InferRef_0.12_W8A8_Contract.md)
- [0.14 MLX quantization and frontend spec](spec/InferRef_0.14_MLX_Quantization_and_Frontend.md),
  [execution plan](spec/InferRef_0.14_Execution_Plan.md), and
  [MLX affine/evaluation MCP freeze](spec/InferRef_0.14_MLX_Affine_Contract.md)
  (see §12 for FP32 Mathematical Reference vs MLX Native Execution Reference
  guidance and tolerance calibration for fused kernels)
- [0.14.3 full-bitwidth MLX affine spec](spec/InferRef_0.14.3_MLX_Affine_Full_Bitwidths.md)
- [0.15 MLX microscaling and MoE spec](spec/InferRef_0.15_MLX_Microscaling_and_MoE.md)
  (implemented in 0.15.0),
  [execution plan](spec/InferRef_0.15_Execution_Plan.md), and
  [microscaling/MoE freeze](spec/InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md)
- [0.15.1 hardening and release spec](spec/InferRef_0.15.1_Hardening_and_Release.md)
  (implemented in 0.15.1)
- [0.13 quantization and Agent loop spec](spec/InferRef_0.13_Quantization_and_Agent_Loop.md),
  [execution plan](spec/InferRef_0.13_Execution_Plan.md),
  [KV cache freeze](spec/InferRef_0.13_KV_Cache_Contract.md),
  [sub-byte/LUT freeze](spec/InferRef_0.13_Subbyte_LUT_Contract.md),
  [2D alignment/adapter v0.3 freeze](spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md),
  [MoE/GDN contract freeze](spec/InferRef_0.13_MoE_GDN_Contract.md),
  [scaled FP8/importer freeze](spec/InferRef_0.13_Scaled_FP8_Importers.md), and
  [Evaluation v0.3 freeze](spec/InferRef_0.13_Evaluation_v0.3.md)
- [0.15.1 release notes](releases/0.15.1.md)
- [0.15.0 release notes](releases/0.15.0.md)
- [0.14.3 release notes](releases/0.14.3.md)
- [0.14.2 patch brief](spec/InferRef_0.14.2_MLX_Real_Checkpoint_Hardening.md)
- [0.14.2 release notes](releases/0.14.2.md)
- [0.14.1 patch brief](spec/InferRef_0.14.1_MLX_Frontend_Hardening.md)
- [0.14.1 release notes](releases/0.14.1.md)
- [0.14.0 release notes](releases/0.14.0.md)
- [0.13.2 release notes](releases/0.13.2.md)
- [0.13.1 release notes](releases/0.13.1.md)
- [0.13.0 release notes](releases/0.13.0.md)
- [Changelog](../CHANGELOG.md) and [contribution guide](../CONTRIBUTING.md)
- [Dated development status](dev/status/README.md)

Specifications may include future work: a roadmap entry is not a supported
runtime capability. Dated status/attestation files preserve historical versions
and test environments; consult the README, changelog, and current API contracts
for present behavior rather than treating old snapshots as installation advice.
