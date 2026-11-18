# Sawtooth PP with DSpark on Ascend

## Scope

This adaptation targets DeepSeek V4 W8A8 with Model Runner V2,
DP1 / TP8 / physical PP2 / virtual_size=2 on 16 logical NPUs.
It retains asynchronous scheduling, chunked prefill, prefix caching,
expert parallelism and FULL_DECODE_ONLY target graphs. The DSpark draft
runs eagerly (enforce_eager=true in speculative_config).

Only DSpark is enabled by this change. Ordinary PP and sawtooth without
speculation retain their existing paths. This is not support for generic
speculative methods or distributed DP sawtooth.

## Responsibility split

| Repository | Responsibility |
| --- | --- |
| vLLM | Capability checks, immutable speculative token intervals, accepted-length rollback, admission fencing, safe prefix-cache publication, draft configuration isolation |
| vllm-ascend | DeepSeek V4 auxiliary-state capture and transport through virtual stages, pre-head residual capture, stage-local sequence lengths and graph metadata |

Removing the original capability guard alone is insufficient: the old
ledger assumed that every submitted token became committed. Rejected
draft tokens violate that assumption, and the old model adapter did not
return DSpark auxiliary states.

## Execution and boundary rules

1. Each logical request step records its input interval and number of
   scheduled speculative tokens. Virtual rounds reuse this identity.
2. Different requests may occupy separate live slots concurrently.
   A request with an outstanding sampled step cannot admit a dependent
   decode until its acceptance result has been processed on the scheduler.
   enable_early_admission=true does not override this fence.
3. Non-final prompt chunks can still overlap when
   enable_prefill_chunk_overlap=true: these chunks have no rejection
   decision or sampled-token dependency.
4. Rejection rolls back only the draft suffix of a settled step.
   The accepted end must lie between token_end - num_draft_tokens and
   token_end. A pending successor makes rollback invalid and raises.
5. Every virtual group checks the exact predecessor generation and step.
   A shorter next input start is permitted only within that predecessor's
   scheduled speculative suffix. Unrelated or stale steps are rejected.
6. Prefix-cache blocks are published only after execution and rejection
   processing. The scheduler also caps publication at request.num_tokens, because
   accepted output hashes are only created when the output is appended.
   Rejected or still-live speculative positions must never become reusable.
7. The final virtual group returns ordered auxiliary states and stores the
   pre-hc-head residual. Only the last physical PP rank owns the draft.
   Native PP broadcasts sampled tokens, rejected counts and draft tokens;
   the keyed handler consumes them for the exact logical producer.
8. Each virtual round builds CPU sequence lengths from its own immutable
   input interval. A D2H snapshot from another in-flight prompt chunk must
   not overwrite these lengths.
9. The local draft has PP1 and sawtooth_pipeline.enabled=false in its own
   configuration. The target configuration is not mutated.
10. Aborted requests retain their KV ownership until outstanding work has
    retired. Cleanup consumes pending sampled-state dependencies before
    freeing or reusing request slots.

## Explicit unsupported combinations

The existing exclusions for DP>1, PCP/DCP>1, DBO, LoRA, KV/encoder
connectors, KV/weight offloading, KVPP, sparse KV offload and DSA-CP
remain in force.

For DSpark, capability checks additionally require:

- DeepSeek V4 (DeepseekV4ForCausalLM).
- Physical PP2 and exactly two virtual rounds.
- Async scheduling.
- Eager draft execution.
- Adaptive verification disabled.

Other speculative methods (including MTP/EAGLE/DFlash) are not enabled.
TP8 is the hardware validation target; other TP sizes are not certified by
this validation. A successful health check alone does not establish output
correctness or a performance improvement.

## Validation

CPU regression coverage includes full/partial/zero draft acceptance,
out-of-range rollback, rollback with a live successor, exact worker
predecessor matching, independent request admission, ordered auxiliary
states across all virtual groups including the wrap edge, and stage-local
sequence lengths. Existing sawtooth scheduling and lifecycle tests are
also exercised.

Hardware validation results and exact launch command are recorded in
/mnt/share/z00909726/build-repair/sawtooth-dspark/.
The startup candidate uses the current W8A8 checkpoint, seven speculative
tokens, 10240 batched tokens, 64 sequences, and the existing port 14752.

## Additional request and scheduling boundaries

Structured-output requests remain rejected by the existing input validator.
Streaming output is distinct from streaming/resumable input; the latter is
not included in this validation. Text-only requests are the supported
validation scope.

The existing synthetic prefill-tail split remains disabled when speculative
tokens or prefill lookahead are active. Ordinary chunked-prefill overlap
can remain enabled. Thus DSpark changes the available overlap opportunities;
performance must be measured again rather than inferred from the no-draft
sawtooth results.

Draft attention layers are excluded from target stage attention groups and
remain owned by the DSpark speculator. This applies even when draft names
do not contain a target-style layers.N segment.

## Prefix retention and numerical reproducibility

The old VLLM_PREFIX_CACHE_RETENTION_INTERVAL environment variable is not
recognized by this checkout. Use --prefix-cache-retention-interval 4096
in the launch command. The default value 0 retains semantic boundaries
only; an enabled cache is not a guarantee that a repeated prompt hits.
With 4096-token periodic retention, test prompts should span multiple
intervals. A 4096-token prompt can still miss because the hit must leave
tokens to replay and satisfy target/draft cache-group alignment.

W8A8 inference is not guaranteed to produce identical greedy strings across
batch shapes and verification widths. In a teacher-forced comparison,
one tested position had equal top logits for two candidates in block
verification and different rankings in single-token prefill. The observed
difference is not evidence of an exact-match guarantee. Correct chat
answers, accepted-token metrics and lifecycle tests are reported separately.

## Hardware result: 2026-10-30

The final DP1/TP8/PP2, DSpark-7, FULL_DECODE_ONLY target service started on
80.5.25.139 in lpp_zy at port 14752. Health returned 200 after all tests.
The 13-case smoke suite completed, including three exact baseline replays,
24K mixed-length concurrency and prefix reuse. The 16K repeat cached 12288
of 16384 tokens (75%) under 4096-token retention; warm/repeat outputs matched.
Streaming cancellation followed by a new request succeeded. Two concurrent
131072-token prompts each generated 128 tokens successfully. Final running
and waiting request counts were zero, with nonzero draft and accepted-token
metrics. The final startup log contains no ERROR or Traceback entries.

Selected vLLM regression suites passed 193 tests using --noconftest.
Ascend model, execution, capability, graph, memory and transport suites
passed in separate runs; their overlapping counts are not added together.
These are focused regression and service smoke checks, not a full-repository
test run, full-model accuracy certification or a throughput benchmark.

Launch script:
/mnt/share/z00909726/lpp/run_dsv4_dp1_tp8_pp2_sawtooth_dspark.sh

Detailed evidence:
/mnt/share/z00909726/build-repair/sawtooth-dspark/validation-summary.json

## Core regression refresh: 2026-11-05

The isolated core adaptation passed 202 selected CPU regression tests with
`--noconftest`, including speculative decode phase classification.
This refresh does not rerun the historical hardware smoke checks above.
DP lockstep and decode coalescing experiments are excluded from this commit.
The matching vllm-ascend DSpark stage adapter is still required.
