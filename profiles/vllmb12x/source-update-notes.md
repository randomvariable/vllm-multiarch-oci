# VLLMB12X Source Update Notes

This file records the selected source lock. Source selection does not establish that an image has been built or deployed.

## Integration Branches

- vLLM target: `randomvariable/vllm:cycle/monstrous-moonshine` at `1d9734f406a4`. Its base is `vllm-project/vllm` `main` at `dae5341d4e` (`v0.34.1rc0` plus 402 commits), not the frozen `local-inference-lab/vllm:dev/karmic-kraken`. The branch replays the 22 commits the previous pin carried onto the new base: the stacked shm-broadcast pull requests #68441, #68444 and #68445; the b12x GB10 integration port with upstream #65233, #65240 and #67236 folded in; DeepSeek V4.1 Engram tables from checkpoint files; the b12x call sites moved to local-inference-lab FlashInfer's APIs; a Qwen4Exp config import fix; request-boundary recurrent checkpoints; the LIL scheduler policy; the DeepSeek V4.1 and shared b12x serving stack; Qwen3.8 startup on the extensible KV cache; the causal-conv1d and GDN metadata fast paths; the MXFP4-CSF, indexer and profile-gather fixes; the expandable-segment split limit; the b12x warmup preparations; DeepSeek V4.1 decode context parallelism with RoCEnante DCP collectives; and a winner-artifact exchange that transfers the object file alone, matching FlashInfer's object-only CuTe cache.
- FlashInfer target: `randomvariable/flashinfer:cycle/monstrous-moonshine` at `33d8076dbeab` — `local-inference-lab/flashinfer` `main` at `86c9f67a2d` plus the twelve row-cache commits, the two GB10 tips, a blockscaled composite-plan fix, the SM110/SM12x `trtllm_utils` AOT gate, the SM12x packed-sparse LSE contract, and upstream pull requests #191 (W4A8 inline 1-bit CSF staging and register-direct decode) and #193 (SM121 TC-GEMV, DSMEM split-K, router split-K and W4A8 PDL, plus the v4 load helper, PDL coherence and SM121 DSMEM validator cleanup), the autotuning race memory budget and the object-only peer artifact cache that LIL `827ffc27b` dropped or broke. LIL `main` contains flashinfer-ai up to 2026-11-05 and is 271 commits ahead of `v0.7.4` under `experimental/b12x`; `v0.7.4` has no b12x commit that LIL lacks. It carries `paged_decode`, the PCIe/RoCE collectives and the CSF readers.
- The two scale-swizzle and pin-memory compatibility patches are retired: the vLLM branch reads the swizzle from `b12x._lib.intrinsics.reference` itself.
- Do not push to `local-inference-lab` repositories. The source lock stores immutable commits, not these moving branch names.

## Historical beta-base selections

The previous cycle recorded these changes as supplied by its base. This historical list is not a fresh audit of the lunar base and does not request additional cherry-picks.

| Component | Reaching the base | Change |
| --- | --- | --- |
| vLLM | [#958](https://github.com/local-inference-lab/vllm/pull/958), merged as `85314135e0f9` | Native MXFP8 MTP draft experts through the ModelOpt B12X backend, with the per-rank intermediate at 32-aligned sizes. |
| B12X | [#453](https://github.com/local-inference-lab/b12x/pull/453), merged as `914921dad15d` | Native block-scaled MXFP8 W8A8 expert execution, including 32-aligned intermediate sizes. |
| B12X | [#384](https://github.com/local-inference-lab/b12x/pull/384), merged into the beta composition as `748fa9ea94f2` | Retained prepared launcher programs, one-shot RoCE dtype normalisation, collective preparation coordination and source-hashed preparation-memory extensions. |
| vLLM | [#777](https://github.com/local-inference-lab/vllm/pull/777), closed unmerged, whose added test `tests/config/test_speculative_draft_hf_overrides.py` is present in the base | Preserve dictionary `hf_overrides` when vLLM constructs the Qwen MTP draft model, carrying the target YaRN context geometry into the draft configuration. |

## Carried by the current lock

| Component | Change | Inclusion |
| --- | --- | --- |
| vLLM | [#68441](https://github.com/vllm-project/vllm/pull/68441), [#68444](https://github.com/vllm-project/vllm/pull/68444), [#68445](https://github.com/vllm-project/vllm/pull/68445): bounded shared-memory broadcast waits | Three commits replayed onto `main` `dae5341d4e`. |
| vLLM | b12x GB10 integration from the LIL karmic-kraken fork: V2 runner, worker and engine-core preparation; b12x attention, noncausal and GDN backends; Qwen4Exp b12x QSA, PLE, hyperconnection and MTP; PCIe/RoCE all-reduce; row-cache prefetch bridge and Prometheus relay. Folds in [#65233](https://github.com/vllm-project/vllm/pull/65233), [#65240](https://github.com/vllm-project/vllm/pull/65240) and [#67236](https://github.com/vllm-project/vllm/pull/67236). | One commit `a43a70ef70`. Dropped there and restored later by `bf27108f2b`: adaptive-verification cost scaling, the `b12x` load format, and the target lm_head precision controls. Still dropped: DCP-replicated hooks. |
| vLLM | DeepSeek V4.1 Engram tables served from checkpoint files (`engram-config.disk_offload`). No upstream pull request. | One commit `04988ff29b`. |
| vLLM | b12x call sites moved to local-inference-lab FlashInfer APIs. No upstream pull request. | One commit `5992dff7a3`: MoE compressed scales use b12x online CSF compression instead of the removed `CsfScalePlanes` encoder; the scale swizzle comes from `b12x._lib.intrinsics.reference`. |
| vLLM | Qwen4Exp b12x modules import their config from `transformers`. No upstream pull request. | One commit `e430e32a62`: fixes an import break after the fork's config shim was removed; MTP index sharing is read from the draft model config (default off). |
| vLLM | Request-boundary recurrent checkpoints for Qwen3.8-Flash-Next (`--recurrent-checkpoint-policy`). No upstream pull request. | One commit `276491ba82`, ported from the LIL fork for the LMCache recurrent checkpoint connector. Out of scope: GLM-5-Next, Kimi-K3/KDA, DFlash replay, DCP and LoRA. The prefill-policy scheduler arrives in `be4c213d08`. |
| vLLM | LIL scheduler policy: `--max-parallel-prefills`, `--prefill-policy`, `--decode-refill-target`, `--prefill-compute-share`, `--prefill-compute-half-life`. No upstream pull request. | One commit `be4c213d08`, fork semantics; unset keeps upstream scheduling. Restores the Qwen production argv. |
| vLLM | DeepSeek V4.1 on GB10 and shared b12x serving. No upstream pull request. | One commit `bf27108f2b`: b12x wo_projection and mHC on SM12x; inline KV layouts `fp8_dsv41_inline_fp4_ca` (SM12x default) and `fp8_dsv41_inline`; Engram disk row cache, prefetch, `disk_resident_scales`, `projection_tp`; native `mxfp4_csf` loading of LIL FP4-CSF containers; DSpark `adaptive_verification_cost_scale`; b12x MoE preparation; MXFP8 target lm_head; `--load-format b12x`; NVFP4 W4A16 K32 padding; DCP-local tuning cohorts and the preparation control deadline. |
| vLLM | Qwen3.8-Flash-Next startup on upstream's extensible KV cache. No upstream pull request. | One commit `212d523faa`: commits the KV blocks the b12x bind-stage QSA prime writes; M-RoPE MTP drafting; drafter b12x warmup; dummy-load QSA scale guard; plan retention across non-moving re-binds. |
| vLLM | b12x MXFP8 warmup unit test drives the serving `apply_weights` path. No upstream pull request. | One commit `878919a077`, test-only. |
| vLLM | Qwen3.8 fork fast paths `VLLM_CAUSAL_CONV1D_UPDATE_HOIST` and `VLLM_GDN_SPEC_DECODE_METADATA_FASTPATH`, both default off. No upstream pull request. | One commit `bf16d66458`, ported from the LIL fork. Also documents that the fork's `VLLM_MTP_NVFP4_LM_HEAD=1` maps to `speculative-config.draft_lm_head_quantization="nvfp4"` on SM120. |
| vLLM | DeepSeek V4.1 MXFP4-CSF startup on multi-node GB10. No upstream pull request. | One commit `d2043905c2`: checkpoint-prepared b12x experts skip the layer-scale refresh; b12x preparation round counters move off the slotted `StatelessProcessGroup`; multiproc workers are non-daemonic again so b12x preparation can start compiler subprocesses, with an exit-priority shutdown finalizer. Found serving the CSF checkpoint at TP=4 over RoCE. |
| vLLM | DeepSeek V4.1 indexer accepts device-trimmed verification rows on SM12x. No upstream pull request. | One commit `c9979519c0`: flattened rows are built from device query offsets, so DSpark adaptive verification runs on GB10. |
| vLLM | DeepSeek V4.1 indexer profile scratch is bounded. No upstream pull request. | One commit `f58e99b7e8`: the profile run's unsharded indexer gather scratch is capped instead of sized for the whole batch. |
| vLLM | Profile run skips the `max_split_size_mb` limit under expandable segments. No upstream pull request. | One commit `fe25760f29`: with expandable segments the limit stopped freed blocks serving the next oversize request, so the profile mapped fresh pages per layer; on GB10 unified memory that ran DeepSeek V4.1 TP=4 nodes out of host RAM. |
| FlashInfer | Blockscaled composite-plan activation layout and `trtllm_utils` AOT for SM110/SM12x. No upstream pull request. | Two commits `59b317919` and `c22f085ba`. |
| vLLM | [DeepSeek V4.1 DCP4](https://github.com/local-inference-lab/vllm/pull/764) on GB10. | `90b7bc6a39` ports compressed KV sharding and optional FP8 index sharding. `6caed53741` prepares legacy GEMMs for DSpark adaptive verification batches. `f0c56b3fe9` limits gathered sparse launches to 64 rows. `2be3403659` validates the resolved KV format after backend selection. |
| FlashInfer | [Rank-local sparse attention](https://github.com/local-inference-lab/b12x/pull/374) for SM12x. | `5e151e1f0` exposes natural-log LSE for combining packed sparse attention across ranks. |
| FlashInfer | [#44](https://github.com/local-inference-lab/flashinfer/pull/44) C S3-FIFO host row cache for disk PLE/Engram tables | Twelve commits replayed onto `local-inference-lab/flashinfer:main` at `86c9f67a2d`. |
| FlashInfer | GB10 DSV4.1 decode split policy and NVFP4 CSF scale defaults. No upstream pull request. | Two commits replayed onto `main` `86c9f67a2d`. |
| LMCache | `third_party/lmcache_upstream_vllm_kv_api.patch` | Applied at build time. Adapts the pinned LMCache fork's vLLM integration to upstream's KV-cache group API and config hashing; both connectors refuse KV groups marked non-transferable. |
| LMCache, InstantTensor | `third_party/{lmcache,instanttensor}_cxx20.patch` | Applied at build time. torch 2.14 headers need C++20. |
| DeepGEMM | Standalone `deep_gemm` built from `vllm-project/DeepGEMM` `44cba7d280`, the commit vLLM main vendors. | vLLM imports the top-level `deep_gemm` before its vendored copy. deepseek-ai `a6b593d` asserted `block_kv == 64` in SM12x paged MQA logits and failed DeepSeek-V4.1 indexer warmup at `--block-size 64`. `44cba7d` accepts 32 and 64 and already builds with C++20. |
| vLLM | `third_party/vllm_flash_attn_cute_namespace.patch` | Applied at build time. Packaging repair for this builder's symlink install path; carries no upstream change. |

Risk: the image launcher maps LIL fork-only options to upstream equivalents or drops them when the installed vLLM is upstream lineage. `qwen38-flash-next-gb10-tp2` explicitly sets LIL scheduler options; the engine now accepts them, but the launcher resolver still treats them as fork-only until its capability checks are updated. Direct `vllm serve` manifests must pass the GDN decode kernel as `additional_config.gdn_decode_kernel=b12x`; the fork's `--gdn-decode-kernel` flag is rejected.

## Retired selections, available for re-selection

These historical selections are not part of this source request. Re-evaluate their upstream status and dependencies before selecting them again.

| Component | Change | Where it survives |
| --- | --- | --- |
| vLLM | [#779](https://github.com/local-inference-lab/vllm/pull/779) partial port: Qwen HyperConnection prefill token-row ownership with deferred tensor-parallel reductions, and opt-in recurrent checkpoint coalescing. Nine commits. | `randomvariable/vllm:dev/rv-mxfp8-mtp` and `backup/cycle-karmic-kraken-before-reset`, both at `39e9ae0eabae` |
| vLLM | Six follow-on changes carried with that port: Qwen GDN layer-norm warmup sizing to the norm weight, prefill checkpoint blocks wired into the NVIDIA GDN decoder, AMD `Qwen4Exp` import and PLE guard restoration, an explicit deadline on preparation control reads, and two warmup-fixture alignments. | same |
| B12X | [#386](https://github.com/local-inference-lab/b12x/pull/386) export of prepared internal PLE prefill checkpoints: head commits `087b15b326a5` and `8801c016c429`, which supply the `export_checkpoint` API. | `randomvariable/b12x:feat/mxfp8-moe` and `backup/cycle-karmic-kraken-before-reset`, both at `efbc65547ff8` |
| B12X | [#387](https://github.com/local-inference-lab/b12x/pull/387) reuse of paged representative keys across paired four-head QSA queries, stacked on the #386 head branch `codex/qwen-ple-checkpoint-export`. Never carried by a published lock. | the open pull request branch |

Risk: the #779 coalescing path calls the #386 `export_checkpoint` API, so the two must be re-selected together.

## Runtime Configuration Reference

The source-lock update also publishes `docs/reference/vllmb12x-runtime-configuration.md`. It is a generated, checked inventory of every runtime environment variable and configuration option added or changed over the exact stock-vLLM merge-base by local-inference-lab/vLLM, B12X, and the selected pull requests. It separates supported serving controls from experimental tuning, diagnostics, and build-only controls, and it identifies the Qwen recipe's current settings without treating unset controls as recommendations.
