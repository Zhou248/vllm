# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import KVEventsConfig, VllmConfig
from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.sawtooth import SawtoothConfig, is_sawtooth_enabled
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.outputs import RequestError
from vllm.utils.math_utils import cdiv
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    KVConnectorBlockState,
    NewRequestData,
    ScheduledEncoderInputStats,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_STAGES,
    KV_FETCH_WAITING_TO_START,
    PrefixCacheStats,
    RequestSpecDecodeMetrics,
    SchedulerStats,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.sawtooth import SawtoothRequestLedger
from vllm.v1.sawtooth_trace import (
    admission_snapshot,
    get_sawtooth_schedule_trace,
)
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.token_buffer import extend_from_slice
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.sawtooth_enabled = is_sawtooth_enabled(vllm_config)
        # Completed requests can still own a runner index until the async
        # successor retires. They are no longer counted in self.running.
        self._sawtooth_retiring: set[str] = set()
        self.sawtooth_native_decode_stagger = (
            self.sawtooth_enabled
            and SawtoothConfig.from_vllm_config(
                vllm_config
            ).enable_native_decode_stagger
        )
        # The engine supplies the number of free logical-batch slots before
        # admission. Direct scheduler callers retain ordinary batch sizing.
        self.sawtooth_available_batches = 1
        self.sawtooth_pipeline_capacity = 1
        self.sawtooth_split_prefill_tail = False
        self.sawtooth_pair_head: bool | None = None
        self._sawtooth_prefill_batches = 0
        self.sawtooth_balance_prefill_pairs = False
        self._sawtooth_pair_next_budget: int | None = None
        self._sawtooth_pair_candidate: int | None = None
        self._sawtooth_pair_budget_active = False
        self._sawtooth_pair_prefill_budget: int | None = None
        # Per-schedule decisions: split this tail, or reserve its other partner.
        self._sawtooth_tail_candidates: dict[str, bool] = {}
        self.sawtooth_allow_early_admission = False
        self.sawtooth_defer_dependent_decode = False
        self.sawtooth_native_spec_async = False
        self.sawtooth_spec_decode_only = False
        # Match V2's fixed prefill_len, including output replay after preemption.
        self._sawtooth_prefill_lens: dict[str, int] = {}
        self.sawtooth_request_ledger = SawtoothRequestLedger()
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.model_uses_mrope = vllm_config.model_config.uses_mrope
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.spec_decode_metrics_level = (
            self.observability_config.per_request_spec_decode_metrics
        )
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.is_mm_encoder_only = vllm_config.is_mm_encoder_only

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        # Admission into RUNNING. Separate from max_num_running_reqs, which
        # is the model-runner slot count.
        self.max_num_active_reqs = (
            self.scheduler_config.max_num_active_seqs
            if self.scheduler_config.max_num_active_seqs is not None
            else self.max_num_running_reqs
        )
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens is not None
            else self.scheduler_config.max_num_batched_tokens
        )
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )
        # Pooling and diffusion models do not append a sampled token after
        # prefill, so they should not reserve one context slot while scheduling.
        self.num_sampled_tokens_per_step = (
            0
            if (
                vllm_config.model_config.runner_type == "pooling"
                or vllm_config.model_config.is_diffusion
            )
            else 1
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        self.defer_block_free = False
        self.defer_async_loads = False
        # Whether a preempted request's in-flight output must be dropped; see
        # KVConnectorBase_V1.requires_kv_delivery.
        self.requires_kv_delivery = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

            # With overlapping batches (async scheduling or PP), a step may
            # still be writing a freed request's KV blocks. A consumer KV
            # Connector can reallocate and fill those blocks via a load that
            # isn't ordered against that write, so defer freeing them.
            multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
            if multiple_inflight_batches and kv_transfer_config.is_kv_consumer:
                self.defer_block_free = True
            # HiSparse keeps reading a released page until the pool reuses it,
            # so a load into a reused page must also wait for in-flight steps.
            self.defer_async_loads = (
                self.defer_block_free
                and kv_cache_config.hisparse_host_num_blocks is not None
            )

            self.requires_kv_delivery = self.connector.requires_kv_delivery

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # Waiting requests that hold KV blocks are always drained before
        # self.waiting: a block-holder must never sit behind a request whose
        # failed allocation would stop the scheduling scan.
        self.kv_holding_waiting = create_request_queue(self.policy)
        # With --max-num-inflight-kv-loads, requests that may load KV async but
        # haven't started, kept apart so their loads can start while the batch
        # is full without scanning past requests that need a running slot.
        self.async_kv_waiting = create_request_queue(self.policy)
        # Waiting requests that are deferred, i.e. were skipped by the scheduling
        # scan or enqueued in a blocked status.
        self.deferred_waiting: set[Request] = set()
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # IDs of requests preempted since the last call to schedule().
        self.reset_preempted_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Grammar compilation failures to finish as per-request errors in
        # update_from_output.
        self.grammar_compile_error_reqs: dict[str, RequestError] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = vllm_config.model_config.supports_multimodal_inputs
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        manager_cls_obj = vllm_config.ec_manager_config.get_encoder_cache_manager_obj()
        if manager_cls_obj is None:
            manager_cls_obj = (
                EncoderDecoderCacheManager
                if self.is_encoder_decoder
                else EncoderCacheManager
            )
        self.encoder_cache_manager = manager_cls_obj.create_manager(
            cache_size=encoder_cache_size, vllm_config=vllm_config
        )
        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.use_eagle_block_drop = False
        self.sawtooth_spec_prefill_supported = bool(
            speculative_config is not None
            and speculative_config.method == "dspark"
            and not speculative_config.enable_adaptive_verification
            and not speculative_config.num_speculative_tokens_per_batch_size
        )
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self._balance_plain_decode = (
            self.sawtooth_native_decode_stagger
            and speculative_config is None
            and self.parallel_config.pipeline_parallel_size == 2
            and self.parallel_config.data_parallel_size == 1
            and self.pcp_world_size > 1
            and SawtoothConfig.from_vllm_config(vllm_config).enable_round_slot_scheduling
        )
        self._decode_graph_caps = ()
        self._phase_measured_cost = (
            self.sawtooth_enabled and self.sawtooth_spec_prefill_supported
            and getattr(getattr(vllm_config.model_config, "hf_text_config", None),
                        "num_hidden_layers", None) == 40
            and SawtoothConfig.from_vllm_config(vllm_config).layer_boundaries == (0, 10, 20, 32, 40)
        )
        if self._balance_plain_decode and self.parallel_config.pcp_shard_decode_requests:
            sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
            if not vllm_config.model_config.enforce_eager:
                # One query row per request, decoded on one PCP owner.
                self._decode_graph_caps = tuple(sorted({
                    min(rows * self.pcp_world_size, self.max_num_running_reqs)
                    for rows in sizes if rows > 0
                }))
        elif (
            self.sawtooth_native_decode_stagger
            and self.sawtooth_spec_prefill_supported
            and self.parallel_config.pipeline_parallel_size == 2
            and self.parallel_config.data_parallel_size == 1
            and self.pcp_world_size > 1
            and self.parallel_config.pcp_shard_decode_requests
            and not vllm_config.model_config.enforce_eager
            and SawtoothConfig.from_vllm_config(vllm_config).enable_round_slot_scheduling
        ):
            self._decode_graph_caps = self._spec_decode_graph_caps(vllm_config)
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        # DSV41 SWA bounded replay: groups that declare a replay window are rebuilt
        # after a prefix hit by recomputing its trailing tokens. One window
        # for all such groups, so the rewind matches every group's allocation.
        self.prefix_replay_group_ids = tuple(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.kv_cache_spec.prefix_replay_tokens > 0
        )
        replay_windows = {
            kv_cache_config.kv_cache_groups[group_id].kv_cache_spec.prefix_replay_tokens
            for group_id in self.prefix_replay_group_ids
        }
        assert len(replay_windows) <= 1, (
            f"Prefix replay windows should agree: {sorted(replay_windows)}"
        )
        self.prefix_replay_tokens = replay_windows.pop() if replay_windows else 0
        self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
        # The model runner skips drafting in steps where no scheduled request
        # can use the drafts. Only drafters with their own forward pass reserve
        # lookahead slots.
        self.can_skip_drafts = self.num_lookahead_tokens > 0
        self.dynamic_sd_lookup: list[int] | None = None
        if speculative_config is not None:
            if speculative_config.num_speculative_tokens_per_batch_size:
                self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                    vllm_num_speculative_tokens=self.num_spec_tokens,
                )
            self.use_eagle = speculative_config.uses_target_hidden_states
            self.use_eagle_block_drop = speculative_config.use_eagle_block_drop()
            if (
                speculative_config.needs_eagle_block_drop()
                and speculative_config.disable_eagle_block_drop
            ):
                logger.warning(
                    "EAGLE trailing prefix-cache block dropping is disabled. "
                    "This is experimental and may affect speculative-token "
                    "acceptance rates."
                )

        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        if self.num_hash_lookahead_tokens:
            # Lookahead hashes prove the boundary token, so EAGLE needs no drop.
            self.use_eagle_block_drop = False

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.hash_block_size = hash_block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            num_prefill_lookahead=self.num_prefill_lookahead,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=1,
            scheduler_block_size=self.block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            watermark=self.scheduler_config.watermark,
            enable_mamba_shared_prefix_checkpoint=(
                self.cache_config.enable_mamba_shared_prefix_checkpoint
            ),
        )
        # Mamba managers already account for their speculative state blocks.
        num_spec_decode_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        self._spec_decode_step_blocks = sum(
            cdiv(num_spec_decode_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager.kv_cache_spec, MambaSpec)
        )
        # Bind after construction so connectors can access the cache manager.
        if self.connector is not None:
            self.connector.bind_kv_cache_manager(self.kv_cache_manager)

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # Scheduler iteration counter. Drives the PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0
        # DP prefill balancing: Flag to track whether the last cadence-aligned
        # prefill batch fully drained the waiting queue. Prefill throttling
        # is disabled in this case.
        self.prefill_capacity_bound = False
        # The DP engine core drives this cadence from a counter shared across
        # ranks; an engine without one never throttles, so apply the interval
        # locally, timed from the last prefill-carrying step. Three regimes:
        #   1. no DP -- local cadence applies;
        #   2. dense DP rank -- `reconfigure_for_independent_dp_rank` already
        #      set data_parallel_size=1, so each rank gets its own cadence.
        #      Intended, but a behaviour change: this used to be a no-op;
        #   3. MoE DP rank (size > 1) -- the engine core drives it, no-op here.
        self.local_prefill_interval = (
            self.scheduler_config.prefill_schedule_interval
            if self.parallel_config.data_parallel_size == 1
            else 1
        )
        if self.local_prefill_interval > 1:
            # Neither the hold nor its release is otherwise visible in logs or
            # stats, which makes a misapplied cadence hard to diagnose.
            logger.info_once(
                "Prefill cadence: applying prefill_schedule_interval=%d "
                "locally (this engine is not DP-coordinated); prefill is held "
                "until %d executed steps have passed since the last "
                "prefill-carrying step.",
                self.local_prefill_interval,
                self.local_prefill_interval,
            )
        # A full interval back, so the first step is never gated.
        self.last_prefill_step = -self.local_prefill_interval
        # Steps that actually scheduled tokens. `current_step` counts every
        # schedule() call including empty ones, so it would expire the hold
        # early; it keeps its own meaning (next_decode_eligible_step).
        self.num_executed_steps = 0
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )
        # Cache-aware admission needs a prefix cache to consult, and reorders by
        # position, which only a FCFS queue has.
        self.cache_aware_window = (
            self.scheduler_config.cache_aware_admission_window
            if self.policy == SchedulingPolicy.FCFS
            and self.cache_config.enable_prefix_caching
            else 0
        )
        self.cache_aware_threshold = (
            self.scheduler_config.cache_aware_admission_threshold
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        # TODO: Support models with multiple Mamba specs that require different
        # prefill checkpoint alignments instead of selecting the first one.
        self.mamba_prefill_checkpoint_alignment = next(
            (
                group.kv_cache_spec.prefill_checkpoint_alignment
                for group in kv_cache_config.kv_cache_groups
                if isinstance(group.kv_cache_spec, MambaSpec)
            ),
            None,
        )
        self.mamba_has_prefill_checkpoint_blocks = self.has_mamba_layers and all(
            not isinstance(group.kv_cache_spec, MambaSpec)
            or group.kv_cache_spec.num_prefill_checkpoint_blocks > 0
            for group in kv_cache_config.kv_cache_groups
        )
        # Fine-grained hits reuse the prompt's hash-aligned Mamba checkpoint.
        # Split there only if the backend cannot save it within the final chunk.
        self.mamba_partial_cache_hit = (
            self.need_mamba_block_aligned_split
            and self.hash_block_size < self.block_size
            and self.kv_cache_manager.coordinator.enable_partial_hash_hits
        )
        # Opt-in: also stop at the junction, where an eagle sibling resumes. The
        # manager decides whether it can check-point there (per-group eagle bit,
        # no MTP re-prefill tail); splitting for a stop it would refuse costs a
        # forward pass and displaces the block-boundary stop.
        self.mamba_shared_prefix_checkpoint = (
            self.mamba_partial_cache_hit
            and self.kv_cache_manager.mamba_shared_prefix_checkpoint
        )

        # Counts of non-empty steps scheduled / processed. update_from_output
        # is called once per scheduled step in FIFO order, so these stay in sync.
        self.sched_step_seq = 0
        self.processed_step_seq = 0
        # FIFO of (fence_seq, blocks): blocks become safe to free once
        # processed_step_seq >= fence_seq.
        self.deferred_frees: deque[tuple[int, list[KVCacheBlock]]] = deque()
        # Request id -> (fence_seq, num_external_tokens, connector prefix cache
        # queries, hits): async KV loads started once processed_step_seq >=
        # fence_seq.
        self.deferred_loads: dict[str, tuple[int, int, int, int]] = {}

        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.aux_output_connector = (
            AuxOutputSchedulerConnector(self.kv_cache_manager, self.connector)
            if vllm_config.aux_output_config.enabled
            else None
        )
        self.return_sampling_mask = vllm_config.model_config.return_sampling_mask

        self._pause_state: PauseState = PauseState.UNPAUSED

        # Remaining-block reservations of in-flight prefills gate async loads.
        # Parked async KV loads can number thousands, so theirs are cached until
        # they are scheduled; prefill chunks are few and summed on demand.
        self._inflight_prefills: set[Request] = set()
        self._parked_reservations: dict[Request, int] = {}
        self._parked_reserved_blocks = 0

        # Requests with an async KV load, by stage (KV_FETCH_STAGES).
        # None when not tracked (no KV connector, or no stats or load cap).
        self._kv_fetch_stages: dict[Request, str] | None = (
            {}
            if self.connector is not None
            and (self.log_stats or self.scheduler_config.max_num_inflight_kv_loads)
            else None
        )
        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)
        self._aborted_kv_loads: set[str] = set()

    def _drafts_unused(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> bool:
        """Whether the drafts proposed for `request` after this step are sure to
        go unused.

        Drafts proposed after a step are verified in the request's next decode
        step. They go unused when no such step follows, in two cases:

        1. This step is a non-final prefill chunk. It samples no token, and the
           scheduler drops drafts proposed after a prefill chunk.
        2. This step samples the request's last output token: even if every
           draft is rejected, the request reaches `max_tokens` and finishes.

        Stop tokens and stop strings also end requests, but they cannot be known
        in advance. This returns True only when it is sure.

        The model runner proposes no drafts (K=0) in a step where this is True
        for every scheduled request on every DP rank.

        Args:
            request: A request scheduled in this step.
            num_computed_tokens: Tokens computed before this step, including
                prefix-cache and KV-connector hits for a newly admitted request.
            num_new_tokens: Tokens scheduled for this step.

        """
        # Case 1: a non-final prefill chunk stops before the request's last
        # known token, so this step samples nothing.
        if num_computed_tokens + num_new_tokens < request.num_tokens:
            return True

        # Case 2: this step samples the request's last output token. Drafts may
        # all be rejected, so count only the output tokens the request is sure
        # to have once this step finishes: the verified ones, plus one from each
        # step that samples. This step samples one.
        min_num_output_tokens = request.num_output_tokens + 1
        if request.num_output_placeholders > 0:
            # Async scheduling: a step that samples is still in flight, and it
            # adds one more.
            min_num_output_tokens += 1
        # Reaching max_tokens finishes the request, so no step verifies the drafts.
        return min_num_output_tokens >= request.max_tokens

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """Clip a prefill chunk so it ends where Mamba state must be cached.

        In "align" cache mode reusable SSM states are materialized at block
        boundaries, plus mandatory early stops (the prompt's partial-tail hash
        boundary, a detected shared-prefix junction). If a block is larger
        than the configured prefill chunk limit, intermediate chunks keep
        private running state until they reach the next cacheable position.
        """
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Split only during prefill: `request.num_tokens - 1` extends this to
        # resumed requests replaying their output tokens.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens

        block_size = self.cache_config.block_size
        # The last block-aligned position whose state can be cached. With
        # Eagle, FullAttn prunes the last matching block, so back off one
        # block to avoid a Mamba cache miss.
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        last_cache_position = get_mamba_prefill_checkpoint_position(
            request.num_tokens,
            block_size,
            self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )

        end = start + num_new_tokens
        checkpoint_position = get_mamba_prefill_checkpoint_position(
            prefill_end,
            ckpt_block_size,
            drop_eagle_block=self.use_eagle_block_drop,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )
        use_internal_checkpoint = (
            self.mamba_has_prefill_checkpoint_blocks
            and end >= prefill_end
            and is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                mamba_block_size=block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
        )
        if use_internal_checkpoint:
            last_cache_position = 0
        # Invariant: slot p holds the state after exactly (p + 1) * block_size
        # tokens. State is written at chunk ends, so chunk ends must be block
        # aligned. Exempt: the prompt's last chunk, whose slot decode advances
        # to the boundary. A block too wide for one chunk advances sub-block
        # and re-aligns at the next boundary.
        if end < prefill_end:
            max_prefill_tokens = self.max_num_scheduled_tokens
            long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
            if long_prefill_threshold > 0:
                max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
            aligned_end = end // block_size * block_size
            if aligned_end > start or block_size <= max_prefill_tokens:
                end = aligned_end

        next_block_boundary = (start // block_size + 1) * block_size
        tail_boundary = (
            get_mamba_prefill_checkpoint_position(
                request.num_prompt_tokens,
                self.hash_block_size,
                self.use_eagle_block_drop,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
            if self.mamba_partial_cache_hit and not use_internal_checkpoint
            else 0
        )
        junction = request.shared_prefix_boundary
        # Block-floored: a sub-block junction's state is not separately cacheable.
        block_floored = start + (junction - start) // block_size * block_size
        # Past the prompt the manager writes nothing, so fall back to the
        # block-floored stop rather than dropping it: a resumed request replaying
        # output tokens can still observe a junction there.
        junction_stop = (
            junction
            if self.mamba_shared_prefix_checkpoint
            and junction <= request.num_prompt_tokens
            else block_floored
        )
        stops = (
            # Same invariant: a chunk starting mid-block stops at the boundary
            # rather than running past it.
            next_block_boundary
            if start % block_size != 0 and not use_internal_checkpoint
            else 0,
            # Never run past the last cacheable block boundary mid-chunk.
            last_cache_position,
            # Stop at the prompt checkpoint unless the backend saves it internally.
            tail_boundary
            if last_cache_position < tail_boundary < request.num_prompt_tokens
            else 0,
            # Marconi shared-prefix junction: cache its state so sibling
            # requests sharing the prefix can reuse it.
            junction_stop if start < junction < end else 0,
        )
        # Stop at the earliest mandatory position strictly inside the chunk.
        end = min((s for s in stops if start < s < end), default=end)
        return max(end - start, 0)

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        connector = self.connector
        if connector is not None and connector.supports_divergent_local_hybrid_hits:
            return self.kv_cache_manager.get_computed_blocks_for_connector(
                request, max_cache_hit_length
            )

        blocks, num_local, shared_prefix_boundary = (
            self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
        )
        return blocks, num_local, shared_prefix_boundary, False

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        """Never end a prefill chunk within num_prefill_lookahead of the
        prefill end.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).
        """
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        return max(num_new_tokens, 0)

    def sawtooth_can_schedule(self, request: Request) -> bool:
        if not request.num_in_flight_tokens:
            return True
        # A PP2 verification successor may share a prompt batch only after
        # its full-width producer's tail has entered the FIFO. Keep the
        # producer event, token lease and the worker position snapshot.
        pd_successor = (
            self.sawtooth_defer_dependent_decode
            and not self.sawtooth_spec_decode_only
            and self.sawtooth_native_spec_async
            and self.sawtooth_native_decode_stagger
            and self.sawtooth_allow_early_admission
            and self.decode_stagger == 2
            and self.parallel_config.pipeline_parallel_size == 2
            and self.pcp_world_size > 1
            and self.num_spec_tokens > 0
            and request.num_in_flight_tokens == self.num_spec_tokens + 1
            and request.num_output_placeholders == self.num_spec_tokens + 1
            and len(request.spec_token_ids) == self.num_spec_tokens
            and self.current_step >= request.next_decode_eligible_step
            and self._sawtooth_is_decode(request, 1)
            and not request.is_prefill_chunk
            and not request.use_structured_output
            and not request.resumable
            and not request.mm_features
            and not request.num_stale_output_tokens
            and self.sawtooth_request_ledger.can_overlap_spec(request.request_id)
        )
        # Verification can shorten the prior interval. The opt-in async path
        # retains an exact successor lease and rebases only rejected suffixes;
        # other speculative paths still require host acceptance first.
        if self.num_spec_tokens and not (
            self.sawtooth_request_ledger.can_overlap_prefill(request.request_id)
            or (
                self.sawtooth_native_spec_async
                and self._sawtooth_is_decode(request, 1)
                and (
                    self.sawtooth_spec_decode_only
                    or pd_successor
                    or (
                        not self.waiting and not self.kv_holding_waiting
                        and all(self._sawtooth_is_decode(req, 1) for req in self.running)
                    )
                )
                and self.sawtooth_request_ledger.can_overlap_spec(request.request_id)
            )
        ):
            return False
        if (self.sawtooth_defer_dependent_decode and not pd_successor
                and not self.sawtooth_spec_decode_only) and self._sawtooth_is_decode(
            request, 1
        ):
            # A pending sampled token must not gate an otherwise ready P batch.
            return False
        return bool(
            (
                self.sawtooth_allow_early_admission
                or self.sawtooth_request_ledger.can_overlap_prefill(request.request_id)
            )
            and not request.is_finished()
            and not request.use_structured_output
            and not request.resumable
            and self.sawtooth_request_ledger.can_advance(request.request_id)
        )

    def sawtooth_mark_head_enqueued(self, output: SchedulerOutput) -> None:
        for step in (output.sawtooth_request_steps or {}).values():
            self.sawtooth_request_ledger.mark_head_enqueued(step)

    def sawtooth_mark_tail_enqueued(self, output: SchedulerOutput) -> None:
        for step in (output.sawtooth_request_steps or {}).values():
            self.sawtooth_request_ledger.mark_tail_enqueued(step)

    def _sawtooth_running_tokens(self, request: Request, step: int) -> int:
        """Pure admission guards shared by lookahead and actual scheduling.

        KV/encoder allocation and waiting-status promotion remain exclusively
        in schedule(); a positive result is a candidate, not a resource promise.
        """
        if (
            self._pause_state == PauseState.PAUSED_ALL
            or request.is_finished()
            or (self.sawtooth_spec_decode_only
                and not self._sawtooth_is_decode(request, 1))
            or step < request.next_decode_eligible_step
            or not self.sawtooth_can_schedule(request)
            or request.num_computed_tokens
            >= self.max_model_len - self.num_sampled_tokens_per_step
            or (
                request.num_output_placeholders > 0
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            )
        ):
            return 0
        return max(
            0,
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens,
        )

    def _sawtooth_is_decode(self, request: Request, num_tokens: int) -> bool:
        # The fallback supports old direct fixtures. Real V2 admissions always
        # snapshot the worker boundary in _update_after_schedule below.
        prefill_len = self._sawtooth_prefill_lens.get(
            request.request_id, request.num_prompt_tokens
        )
        return (
            0 < num_tokens <= 1 + self.num_spec_tokens
            and request.num_computed_tokens >= prefill_len
        )

    def _sawtooth_running_candidates(self, step: int, *, defer_prefills: bool = False):
        for request in self.running:
            count = self._sawtooth_running_tokens(request, step)
            if count and not (defer_prefills and request.is_prefill_chunk):
                yield request, count

    def sawtooth_has_decode_candidate(self) -> bool:
        """Read-only hint for the next schedule call, never allocate or promote."""
        return self.sawtooth_enabled and any(
            self._sawtooth_is_decode(request, count)
            for request, count in self._sawtooth_running_candidates(
                self.current_step + 1
            )
        )

    def _sawtooth_waiter_ready(self, request: Request) -> bool:
        """Readiness hint only; native admission owns promotion and KV updates."""
        if request.num_in_flight_tokens or (
            request.num_stale_output_tokens > 0 and not request.drop_stale_output
        ):
            return False
        if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return True
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured = request.structured_output_request
            grammar = structured.grammar if structured is not None else None
            return grammar is not None and not isinstance(grammar, Exception)
        return False

    def _sawtooth_worker_limit(self) -> int:
        return self.max_num_running_reqs - len(self._sawtooth_retiring)

    def sawtooth_has_prefill_candidate(self, *, require_eligible: bool = False) -> bool:
        """A waiting P may still be blocked; one native admission may try it."""
        if not self.sawtooth_enabled:
            return False
        if self._pause_state == PauseState.PAUSED_ALL:
            return False
        if self._pause_state == PauseState.UNPAUSED:
            if not require_eligible and (self.waiting or self.kv_holding_waiting):
                return True
            if require_eligible and (
                len(self.running) + self.num_waiting_for_streaming_input
                < self._sawtooth_worker_limit()
            ):
                for queue in (self.waiting, self.kv_holding_waiting):
                    if any(self._sawtooth_waiter_ready(request) for request in queue):
                        return True
        # Checking whether P exists need not probe every D lease (each
        # full-width successor can otherwise rescan the whole running list).
        # Match _sawtooth_running_tokens exactly for positive candidate sizes.
        if self.num_spec_tokens and self.sawtooth_native_spec_async:
            for request in self.running:
                count = (request.num_tokens_with_spec + request.num_output_placeholders
                         - request.num_computed_tokens)
                if count > 0 and not self._sawtooth_is_decode(request, count):
                    if self._sawtooth_running_tokens(request, self.current_step + 1):
                        return True
            return False
        return any(
            not self._sawtooth_is_decode(request, count)
            for request, count in self._sawtooth_running_candidates(
                self.current_step + 1
            )
        )

    def _sawtooth_is_pair_head(self) -> bool:
        if self.sawtooth_pair_head is not None:
            return self.sawtooth_pair_head
        return self._sawtooth_prefill_batches % 2 == 0

    def _sawtooth_prefill_overlap_supported(self, *, pair: bool = False) -> bool:
        """Shared prerequisites; each admission policy keeps its own guards."""
        return (
            self.sawtooth_enabled
            and self.sawtooth_request_ledger.allow_prefill_overlap
            and self.scheduler_config.enable_chunked_prefill
            and not self.need_mamba_block_aligned_split
            # A fixed DSpark drafter reads only the next known prompt token.
            # Scope this exception to pair planning, never to KV reclamation.
            and (
                not self.num_prefill_lookahead
                or (
                    pair
                    and self.sawtooth_spec_prefill_supported
                    and self.num_prefill_lookahead == 1
                    and self.num_spec_tokens > 0
                    and self.parallel_config.pipeline_parallel_size == 2
                    and self.parallel_config.data_parallel_size == 1
                    and self.sawtooth_pair_head is not None
                    and self.policy == SchedulingPolicy.FCFS
                    and not self.cache_aware_window
                    and self.local_prefill_interval == 1
                    and self.aux_output_connector is None
                )
            )
            and (not self.num_spec_tokens or self.sawtooth_spec_prefill_supported)
            and self.connector is None
        )

    def _sawtooth_chunk_admission_enabled(self) -> bool:
        return (
            self._sawtooth_prefill_overlap_supported()
            and self.sawtooth_balance_prefill_pairs
            and not self.scheduler_reserve_full_isl
            and (
                (not self.num_lookahead_tokens and not self.num_spec_tokens)
                or self.sawtooth_spec_prefill_supported
            )
            and self.ec_connector is None
            and self.lora_config is None
        )

    def _sawtooth_required_blocks(
        self, request: Request, start: int, end: int, blocks, **kwargs
    ) -> int:
        """Use the allocator's geometry for read-only admission estimates."""
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(end + self.num_lookahead_tokens, self.max_model_len),
            new_computed_blocks=blocks,
            num_encoder_tokens=0,
            total_computed_tokens=start,
            num_local_computed_tokens=start,
            num_tokens_main_model=end,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            **kwargs,
        )

    def _sawtooth_chunk_kv_limit(
        self, request: Request, start: int, count: int, blocks, free: int
    ) -> int:
        """Find a fitting chunk with the allocator's block geometry."""

        def fits(tokens: int) -> bool:
            return (
                self._sawtooth_required_blocks(request, start, start + tokens, blocks)
                <= free
            )

        if free < 0:
            return 0
        if fits(count):
            return count
        # Verification/padded APC tails must retain their complete query width.
        if self.num_spec_tokens and (
            start >= self._sawtooth_prefill_end(request)
            or start + count > self._sawtooth_prefill_end(request)
        ):
            return 0
        low, high = 0, count
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
        return low

    def _sawtooth_prefill_end(self, request: Request) -> int:
        if request.status == RequestStatus.RUNNING:
            return self._sawtooth_prefill_lens.get(
                request.request_id, request.num_prompt_tokens
            )
        # A resumed V2 worker receives all known tokens, including old outputs.
        return request.num_tokens

    # Inlined into the scheduler. A forecast is never a claim on a token or a slot.
    def _sawtooth_pd_cut(self, first, total, limit, ready, ends):
        """Move the P cut only if fewer next-step decode rows would be skewed."""
        from bisect import bisect_right

        # A sample on head t can next decode at t+2. Those due on t+1
        # contribute to t+3 instead. A pending sample is never made eligible.
        partner = 0
        width = self.num_spec_tokens + 1
        for req in self.running:
            if not self._sawtooth_is_decode(req, 1):
                continue
            due = req.next_decode_eligible_step
            if self.num_spec_tokens and (
                req.num_in_flight_tokens or req.num_output_placeholders
                or len(req.spec_token_ids) != self.num_spec_tokens
                or req.num_tokens + width >= req.num_prompt_tokens + req.max_tokens
                or req.num_computed_tokens + width >= self.max_model_len
            ):
                # No prediction across an unresolved acceptance or a short tail.
                return first
            if (
                req.is_finished() or req.num_stale_output_tokens or req.use_structured_output
                or req.resumable or req.has_encoder_inputs or req.mm_features
                or req.num_computed_tokens + 2 >= self.max_model_len
                or req.num_tokens + req.num_output_placeholders - req.num_computed_tokens != 1
                or req.num_tokens + req.num_output_placeholders + 1
                >= req.num_prompt_tokens + req.max_tokens
                or due not in (self.current_step, self.current_step + 1)
                or (due == self.current_step and req.num_in_flight_tokens)
            ):
                return first
            partner += int(due > self.current_step)

        # 'limit' already excludes all currently ready D rows. Do not borrow
        # a row from D on either head, nor reduce the total prompt budget.
        stripe = 2 * self.pcp_world_size
        shift = first // 8
        partner_limit = limit + width * (ready - partner)
        low = max(stripe, first - shift, total - partner_limit)
        high = min(limit, first + shift, total - stripe)
        if low >= high or not low <= first <= high:
            return first
        count = bisect_right(ends, total)
        if not count:
            return first
        at = bisect_right(ends, first)
        delta = ready - partner + 2 * at - count
        if abs(delta) <= 1:
            return first

        # Consider only FCFS prefix boundaries. Never strand a newly split
        # prompt in the replay window or create a sub-stripe piece.
        best, skew = first, abs(delta)
        for i in range(count + 1):
            diff = abs(ready - partner + 2 * i - count)
            if diff >= skew:
                continue
            left = ends[i - 1] if i else 0
            right = ends[i] if i < count else total
            if i > at:
                cut = left
            else:
                # Prefer an existing boundary. If it is too far away, retain
                # enough of this prompt for a useful partner chunk.
                cut = left if low <= left else right - max(stripe, self.block_size)
                if cut != left and cut - left < self.prefix_replay_tokens + stripe:
                    continue
            if low <= cut <= high and left <= cut < right:
                best, skew = cut, diff
        return best


    def _sawtooth_pd_enabled(self):
        return (
            self._balance_plain_decode
            and getattr(self, "decode_stagger", 1) == 2
            and self.sawtooth_pipeline_capacity >= 3
            and self.sawtooth_pair_head is not None
            and self._pause_state == PauseState.UNPAUSED
            and not self.num_spec_tokens and not self.sawtooth_spec_decode_only
            and not self.num_waiting_for_streaming_input
            and not self.kv_holding_waiting and not self.async_kv_waiting
            and not self.cache_aware_window and self.local_prefill_interval == 1
            and self.aux_output_connector is None
            and self.policy == SchedulingPolicy.FCFS
            and not self.scheduler_config.long_prefill_token_threshold
            and self._sawtooth_chunk_admission_enabled()
            and len(self.running) + len(self.waiting) >= 2 * self.pcp_world_size
        )


    def _sawtooth_pd_handoff(self, step):
        """Forecast the first two pure heads after the last actual P, once.

        In mixed batches, dependent D waits behind independent P. On exit
        there can be three cohorts: overdue, due now, and due next step.
        Only an ordinary, newly due D may yield one admission to the partner.
        """
        if self.waiting or not self._sawtooth_pd_enabled():
            return None
        fingerprint, flexible = [], []
        ready = 0
        for r in self.running:
            due = r.next_decode_eligible_step
            state = self.sawtooth_request_ledger.requests.get(r.request_id)
            if (
                state is None or r.status != RequestStatus.RUNNING
                or r.is_prefill_chunk or not self._sawtooth_is_decode(r, 1)
                or r.is_finished() or r.num_stale_output_tokens or r.use_structured_output
                or r.resumable or r.has_encoder_inputs or r.mm_features
                or r.num_computed_tokens + 2 >= self.max_model_len
                or r.num_tokens + r.num_output_placeholders - r.num_computed_tokens != 1
                or r.num_tokens + r.num_output_placeholders + 1
                >= r.num_prompt_tokens + r.max_tokens
                or not step - 1 <= due <= step + 1
            ):
                return None
            fingerprint.append((r.request_id, state.generation, r.num_computed_tokens, due))
            # The previous mixed head can leave independent rows one step
            # overdue. Keep every such row and every new first-D row eligible.
            if due <= step:
                ready += 1
                if due == step and r.num_in_flight_tokens <= 1 and (
                    r.num_computed_tokens > self._sawtooth_prefill_end(r)
                ):
                    flexible.append(r.request_id)

        excess = ready - self._decode_graph_pair_cap(len(fingerprint))
        if excess <= 0 or excess > len(flexible):
            return None
        return step, fingerprint, frozenset(flexible[-excess:])


    def _sawtooth_pd_apply(self, cap, budget):
        """Single-use hint. Revalidate at admission, never change request state."""
        hint, self._pd_next = self._pd_next, None
        n = len(self.running)
        if (
            hint[0] != self.current_step or self.sawtooth_defer_dependent_decode
            or cap < n or budget < n or n != len(hint[1])
            or hint != self._sawtooth_pd_handoff(self.current_step)
        ):
            return None
        kv = self.kv_cache_manager
        free = kv.block_pool.get_num_free_blocks() - kv.watermark_blocks
        for r in self.running:
            if r.next_decode_eligible_step > self.current_step:
                continue
            if self._sawtooth_running_tokens(r, self.current_step) != 1:
                return None
            start = r.num_computed_tokens
            free -= self._sawtooth_required_blocks(
                r, start, start + 1, kv.empty_kv_cache_blocks.blocks
            )
            if free < 0:
                return None
        return hint[2]

    _replay_mode = "broad"
    _phase_measured_cost = False

    def _refill_window(self, limit, available, ends, decode):
        """Only use productive, already-ready verification pairs.

        Collect a short run of independent APC refills when other requests are
        near completion. No spins, synthetic rows, reordering, KV reservations
        or changes to the eligibility and rollback protocol.
        """
        if self._replay_mode not in ("window","wave","pair","broad"):
            return False
        wide = self._replay_mode in ("wave","pair","broad")
        double = self._replay_mode == "broad"
        pcp = self.pcp_world_size
        q = self.num_spec_tokens + 1
        if (not self.waiting or self._inflight_prefills or not ends
                or len(ends) != len(self.waiting) or available != ends[-1]
                or not self.sawtooth_native_spec_async
                or not self.sawtooth_native_decode_stagger or self.decode_stagger != 2
                or not self.sawtooth_spec_prefill_supported or self.num_prefill_lookahead != 1
                or self.policy != SchedulingPolicy.FCFS or self.connector is not None
                or self.scheduler_reserve_full_isl or self.sawtooth_pipeline_capacity < 3
                or self.kv_holding_waiting or self.async_kv_waiting
                or self.num_waiting_for_streaming_input or not self._decode_graph_caps
                or len(decode) > self._decode_graph_caps[-1]):
            return False
        # Bound both service time and scheduler steps. A new arrival must
        # never renew the oldest waiter's deadline. Clearing the queue or
        # cancelling its head cannot transfer an old token or KV lease.
        pairs, seconds = (12, 0.85) if wide else (6, 0.45)
        first = self.waiting.peek_request()
        now = time.monotonic()
        state = getattr(self, "_refill_window_state", None)
        if state is not None and state[0] is first:
            if self.current_step >= state[1] or now >= state[2]:
                return False
        else:
            state = (first, self.current_step + pairs*2, now + seconds)
        # An extra whole prompt must fit. Stop early if admitting the
        # queued work now would fill a useful part of an execution pair.
        prev = 0
        for req, end in zip(self.waiting, ends):
            count = end - prev
            prev = end
            if (req.status != RequestStatus.WAITING or req.num_preemptions
                    or req.num_in_flight_tokens or req.num_computed_tokens
                    or req.num_prompt_tokens < 4*count or req.max_tokens <= 1
                    or req.use_structured_output or req.resumable or req.has_encoder_inputs
                    or req.mm_features or req.num_stale_output_tokens or req.is_finished()
                    or self.sawtooth_request_ledger.has_split_tail(req.request_id)):
                return False
        # In two-head mode amortize two eager launches, subject to both budgets.
        # Never reserve a future prompt or delay beyond the same deadline.
        if available + max(ends[0], available // len(ends)) > (limit*3//2 if double else limit):
            return False
        if not wide and available * 3 >= 2*limit:
            return False
        # Predict arrivals conservatively. An estimate cannot authorize
        # an early token; the original scheduler owns every decision.
        due = closing = 0
        for req in self.running:
            if (req.status != RequestStatus.RUNNING or req.is_prefill_chunk
                    or not self._sawtooth_is_decode(req,1) or req.is_finished()
                    or req.num_stale_output_tokens or req.resumable or req.mm_features
                    or req.use_structured_output or req.has_encoder_inputs
                    or req.next_decode_eligible_step > self.current_step + 1):
                return False
            left = req.max_tokens - req.num_output_tokens
            if 0 < left <= q * pairs:
                closing += 1
            if (req.next_decode_eligible_step == self.current_step + 1
                    and left > q + req.num_output_placeholders
                    and req.num_computed_tokens + q < self.max_model_len
                    and len(req.spec_token_ids) == q-1
                    and req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens == q
                    and (not req.num_in_flight_tokens or (
                        req.num_in_flight_tokens == req.num_output_placeholders == q
                        and self.sawtooth_request_ledger.can_overlap_spec(req.request_id)))):
                due += 1
        if not closing or not pcp <= due <= self._decode_graph_caps[-1]:
            return False
        self._refill_window_state = state
        return True

    def _sawtooth_pair_budget(self, limit: int) -> int | None:
        """Balance prompt tokens across two heads, including mixed P/D pairs.

        KV estimates are conservative hints, not allocations or reservations.
        Normal admission still validates every request, including the partner.
        """
        if (
            not self._sawtooth_prefill_overlap_supported(pair=True)
            or not self.sawtooth_balance_prefill_pairs
            or self._pause_state != PauseState.UNPAUSED
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.scheduler_config.long_prefill_token_threshold
        ):
            return None
        pair_head = self._sawtooth_is_pair_head()
        if pair_head and not self.sawtooth_split_prefill_tail:
            return None

        spec_pair = bool(self.num_prefill_lookahead)
        if spec_pair:
            # A D-only partner needs no forecast or prefix-cache lookup.
            if not pair_head:
                if self._sawtooth_pair_next_budget == 0:
                    return 0
                if self._sawtooth_pair_next_budget is None:
                    return None
            elif not self.sawtooth_defer_dependent_decode:
                return None

        # Only ready decode candidates reserve room. Their admission still uses
        # the normal token budget; no future sample or arrival is awaited.
        decode = [
            (request, count)
            for request, count in self._sawtooth_running_candidates(self.current_step)
            if self._sawtooth_is_decode(request, count)
        ]
        limit = max(0, limit - sum(count for _, count in decode))
        if not pair_head:
            if self._sawtooth_pair_next_budget is None:
                return None
            return min(limit, self._sawtooth_pair_next_budget)
        if not limit:
            return 0

        manager = self.kv_cache_manager
        decode_blocks = 0
        if spec_pair or self._sawtooth_chunk_admission_enabled():
            for request, count in decode:
                if not spec_pair:
                    # Only the ordinary chunk allocator reclaims completed KV.
                    manager.coordinator.remove_skipped_blocks(
                        request.request_id,
                        max(0, request.num_computed_tokens - request.num_in_flight_tokens),
                        num_prompt_tokens=request.num_prompt_tokens,
                    )
                end = request.num_computed_tokens + count
                decode_blocks += self._sawtooth_required_blocks(
                    request,
                    request.num_computed_tokens,
                    end,
                    manager.empty_kv_cache_blocks.blocks,
                )
        free = max(0, manager.block_pool.get_num_free_blocks() - decode_blocks)
        available = 0
        waiting_slots = (
            self._sawtooth_worker_limit()
            - len(self.running)
            - self.num_waiting_for_streaming_input
        )
        seen: set[str] = set()
        # Drain KV-holding waiters before admitting new requests.
        # Observe the existing FCFS/KV lookahead once. Keep forecast state
        # local to this head, including the APC replay work the worker sees.
        # Forecast only the cut. Plain decode's one-row hold/release policy
        # does not apply to speculative leases or their rollback windows.
        plan_pd = self.sawtooth_defer_dependent_decode and (
            self._sawtooth_pd_enabled()
            or (
                spec_pair
                and self.sawtooth_native_spec_async
                and self.sawtooth_native_decode_stagger
                and self.decode_stagger == 2
                and self.pcp_world_size > 1
                and self.sawtooth_pipeline_capacity >= 3
                and not self.kv_holding_waiting
                and not self.async_kv_waiting
                and not self.num_waiting_for_streaming_input
                and len(self.running) + len(self.waiting) >= 2 * self.pcp_world_size
            )
        )
        finish_at = []
        replay_work = 0
        waiting = itertools.chain(self.kv_holding_waiting, self.waiting)
        for request in itertools.chain(self.running, waiting):
            if request.request_id in seen:
                continue
            seen.add(request.request_id)
            if spec_pair and (
                request.has_encoder_inputs or request.mm_features
                or request.use_structured_output or request.resumable
                or request.num_stale_output_tokens
            ):
                return None
            if (
                request.is_finished()
                or request.has_encoder_inputs
                or request.use_structured_output
                or request.resumable
                or request.num_stale_output_tokens
            ):
                plan_pd = False
                continue
            running = request.status == RequestStatus.RUNNING
            if plan_pd and (
                request.mm_features or request.max_tokens <= 1
                or request.status not in (RequestStatus.WAITING, RequestStatus.RUNNING)
                or (not running and (request.num_in_flight_tokens or request.num_computed_tokens))
            ):
                plan_pd = False
            blocks = manager.empty_kv_cache_blocks.blocks
            start = request.num_computed_tokens
            if running:
                if not self._sawtooth_running_tokens(request, self.current_step):
                    if plan_pd and start < self._sawtooth_prefill_end(request):
                        plan_pd = False
                    continue
            else:
                if (
                    waiting_slots <= 0
                    or request.num_in_flight_tokens
                    or request.status
                    not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                ):
                    continue
                if start == 0 and manager.prefix_cache_lookup_enabled(request):
                    # Read-only lookup: get_computed_blocks also emits cache
                    # events, which must remain tied to real admission.
                    blocks, hit_tokens, _ = manager.coordinator.find_longest_cache_hit(
                        request.block_hashes,
                        request.get_max_cache_hit_length() if spec_pair
                        else request.num_tokens - 1,
                    )
                    if spec_pair and 0 < hit_tokens <= self.prefix_replay_tokens:
                        blocks = manager.empty_kv_cache_blocks.blocks
                        hit_tokens = 0
                    # Match allocate_slots: retained groups can have hits
                    # beyond the common reusable prefix. Do not count those.
                    if manager.retained_hit_group_ids:
                        groups = list(blocks)
                        for group_id in manager.retained_hit_group_ids:
                            block_size = manager.coordinator.single_type_managers[
                                group_id
                            ].block_size
                            groups[group_id] = groups[group_id][
                                : (hit_tokens + block_size - 1) // block_size
                            ]
                        blocks = tuple(groups)
                    start += hit_tokens
            end = self._sawtooth_prefill_end(request)
            # APC replay costs input rows but does not grow the adopted hit.
            replay = (
                min(start, self.prefix_replay_tokens)
                if spec_pair and not running and not request.num_computed_tokens
                else 0
            )
            count = min(max(0, end - start + replay), 2 * limit - available)
            if not count:
                continue
            watermark = manager.watermark_blocks if not running else 0
            if self._sawtooth_chunk_admission_enabled():
                count = self._sawtooth_chunk_kv_limit(
                    request, start, count, blocks, free - watermark
                )
                if not count:
                    plan_pd = False
                    break
                if count < min(end - start, 2 * limit - available):
                    plan_pd = False
            target = start + max(0, count - replay)
            # Honor full-sequence admission for a waiting request. Sum costs
            # conservatively: shared cache hits may be charged more than once.
            full = not running and self.scheduler_reserve_full_isl
            if full:
                target = min(request.num_tokens, self.max_model_len)
            needed = self._sawtooth_required_blocks(
                request, start, target, blocks, apply_admission_cap=full
            )
            watermark = manager.watermark_blocks if not running else 0
            if needed + watermark > free:
                # FCFS admission may stop at this waiter; don't count successors.
                plan_pd = False
                break
            free -= needed
            available += count
            if plan_pd:
                if not running and not spec_pair:
                    replay_work += min(start, self.prefix_replay_tokens)
                if target == end and (not spec_pair or start + count - replay >= end):
                    finish_at.append(available + replay_work)
            if not running:
                waiting_slots -= 1
            if available == 2 * limit:
                break
        self._replay_offer = (available,len(finish_at),free,limit)
        if available < 2:
            return None
        # Idle pipeline, single complete cache-hit remainder. If early
        # admission is safe, do not force a second launch just to pair this
        # prompt. A later arrival is admitted normally and is never awaited.
        if (
            spec_pair and self.sawtooth_allow_early_admission
            and self.sawtooth_native_spec_async and not self.running
            and self.sawtooth_available_batches == self.sawtooth_pipeline_capacity
            and len(self.waiting) == 1 and not self.kv_holding_waiting
            and not self.async_kv_waiting and not self.num_waiting_for_streaming_input
            and self.policy == SchedulingPolicy.FCFS and self.connector is None
            and available <= limit
        ):
            lone = self.waiting.peek_request()
            if (lone.status == RequestStatus.WAITING and not lone.num_preemptions
                    and not lone.num_in_flight_tokens and not lone.num_computed_tokens
                    and lone.num_prompt_tokens > available):
                self._sawtooth_pair_candidate = None
                return available
        # On a busy DSpark pair, dividing one fitting refill turns BOTH
        # full-decode graphs into mixed eager batches. Pack the prompt rows
        # on the current head, preserving the full-width D partner. This
        # only changes the forecast: real KV and lease checks still apply.
        if (
            spec_pair and plan_pd
            and (available <= limit or (
                self._replay_mode == "broad" and available < 2*limit
                and finish_at and finish_at[-1] == available
            ))
            and len(decode) >= 2 * self.pcp_world_size
            and all(n == self.num_spec_tokens + 1 for _, n in decode)
            # Require a second independent cohort. This is only a hint;
            # the partner rechecks every request, including rollbacks.
            and sum(
                req.next_decode_eligible_step == self.current_step + 1
                and not req.is_finished()
                and self._sawtooth_is_decode(req, 1)
                for req in self.running
            ) >= self.pcp_world_size
        ):
            if self._refill_window(limit, available, finish_at, decode):
                self._replay_reason = "use_ready_decode"
                self._sawtooth_pair_candidate = 0
                return 0
            if (self._replay_mode in ("pair","broad")
                    and len(finish_at) >= 2 and finish_at[-1] == available
                    and 3*available >= 2*limit):
                # Minimize the worst head. P edges stay in FCFS order, D
                # verification rows (including drafts) stay indivisible.
                q = self.num_spec_tokens + 1
                ready = len(decode)
                due = sum(r.next_decode_eligible_step == self.current_step + 1
                          and not r.is_finished() and self._sawtooth_is_decode(r,1)
                          for r in self.running)
                b_limit = min(limit, limit + (ready-due)*q)
                cut = min((x for x in finish_at[:-1]
                           if 2*self.pcp_world_size <= x <= limit
                           and 2*self.pcp_world_size <= available-x <= b_limit),
                          key=lambda x: abs(2*x-available+(ready-due)*q), default=0)
                if cut:
                    self._replay_reason = "independent"
                    self._sawtooth_pair_candidate = available - cut
                    return cut
            if available <= limit:
                self._replay_reason = "compact"
                self._sawtooth_pair_candidate = 0
                return available
        first = min(limit, (available + 1) // 2)
        if plan_pd and finish_at:
            first = self._sawtooth_pd_cut(first, available, limit, len(decode), finish_at)
            # The partner can have fewer ready D rows. Its own scheduling
            # pass still applies min(current_limit, pair_next_budget).
            self._sawtooth_pair_candidate = available - first
            return first
        self._sawtooth_pair_candidate = min(limit, available - first)
        return first

    def _sawtooth_split_tail_tokens(
        self, request: Request, start: int, count: int, scheduled: dict[str, int]
    ) -> int:
        """Split only an odd final prefill batch with no live partner."""
        if self.num_spec_tokens and (
            start >= self._sawtooth_prefill_end(request)
            or start + count > self._sawtooth_prefill_end(request)
        ):
            return count
        if self._sawtooth_pair_prefill_budget is not None:
            if self._sawtooth_is_decode(request, count):
                return count
            used = sum(
                tokens
                for rid, tokens in scheduled.items()
                if not self._sawtooth_is_decode(self.requests[rid], tokens)
            )
            cap = min(count, max(0, self._sawtooth_pair_prefill_budget - used))
            if self.num_prefill_lookahead and cap < count:
                return self._reserve_prefill_lookahead(request, start, cap)
            return cap
        if (
            not self._sawtooth_prefill_overlap_supported()
            or self._sawtooth_pair_budget_active
            or not self.sawtooth_split_prefill_tail
            # Preserve even-numbered heads across cohort boundaries.
            or not self._sawtooth_is_pair_head()
            # Preserve normal packing when this batch already contains work.
            # A tail inside a populated batch is not an isolated batch.
            or bool(scheduled)
            or count < 2
            or request.has_encoder_inputs
            or request.use_structured_output
            or request.resumable
            or self.sawtooth_request_ledger.has_split_tail(request.request_id)
        ):
            return count
        prefill_end = self._sawtooth_prefill_end(request)
        if start + count != prefill_end:
            return count

        # Include in-flight requests with unscheduled prefill: retirement can
        # make them eligible before this cohort's continuations are submitted.
        for other in self.running:
            if other is request or other.is_finished():
                continue
            other_end = self._sawtooth_prefill_lens.get(
                other.request_id, other.num_prompt_tokens
            )
            if (
                other.num_computed_tokens + scheduled.get(other.request_id, 0)
                < other_end
            ):
                self._sawtooth_tail_candidates[request.request_id] = False
                return count
        if (
            self._pause_state == PauseState.UNPAUSED
            and len(self.running)
            + self.num_waiting_for_streaming_input
            + int(request not in self.running)
            < self._sawtooth_worker_limit()
        ):
            for queue in (self.waiting, self.kv_holding_waiting):
                for other in queue:
                    if (
                        other is not request
                        and other.status
                        in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                        and not other.num_in_flight_tokens
                        and other.num_computed_tokens < other.num_prompt_tokens
                        and not (
                            other.num_stale_output_tokens > 0
                            and not other.drop_stale_output
                        )
                    ):
                        self._sawtooth_tail_candidates[request.request_id] = False
                        return count

        # Commit the marker only if allocation actually admits this request.
        self._sawtooth_tail_candidates[request.request_id] = True
        return (count + 1) // 2

    def _sawtooth_can_pack_prefill_tail(self, scheduled: dict[str, int]) -> bool:
        """Let a chunked prompt's tail share its unused budget with prefill."""
        if (
            not self.sawtooth_enabled
            or not self.scheduler_config.enable_chunked_prefill
        ):
            return False
        has_tail = False
        for request_id, count in scheduled.items():
            request = self.requests[request_id]
            start = request.num_computed_tokens
            end = self._sawtooth_prefill_lens.get(request_id, request.num_prompt_tokens)
            if start >= end:
                return False
            has_tail |= start > 0 and start + count == end
        return has_tail

    def _sawtooth_finishing_prefill(self, scheduled: dict[str, int]) -> bool:
        if (
            not self.sawtooth_enabled
            or not self.scheduler_config.enable_chunked_prefill
            or len(self.running) != 1
            or self.num_waiting_for_streaming_input
            or self.connector is not None
        ):
            return False
        request = self.running[0]
        if (
            request.max_tokens != 1
            or request.num_output_tokens
            or request.is_finished()
            or request.resumable
            or request.use_structured_output
        ):
            return False
        if scheduled:
            return (
                len(scheduled) == 1
                and request.request_id in scheduled
                and self._sawtooth_can_pack_prefill_tail(scheduled)
            )
        # A full tail leaves no room in its own batch. Its submitted head can
        # instead partner the next request's head in another logical batch.
        # This relaxes admission only; the allocator still owns A's live KV.
        end = self._sawtooth_prefill_lens.get(
            request.request_id, request.num_prompt_tokens
        )
        return self.sawtooth_request_ledger.has_enqueued_final_prefill(
            request.request_id, end
        )

    # Inlined as a Scheduler method by build.py. No extra import on the worker.
    def _spec_decode_graph_caps(self, config: VllmConfig) -> tuple[int, ...]:
        """Mirror uniform target graph dispatch. Sizes are local requests, not tokens."""
        from vllm.config.compilation import (
            CUDAGraphMode,
            decode_cudagraph_capture_max_tokens,
            decode_cudagraph_capture_shapes,
        )
        cc = config.compilation_config
        q = self.num_spec_tokens + 1
        if cc.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            return ()
        shapes = decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or (),
            config.get_decode_cudagraph_query_lens(q),
            decode_cudagraph_capture_max_tokens(cc),
        )
        limit = min(self.max_num_running_reqs, self.max_num_scheduled_tokens // q,
                    self.scheduler_config.max_num_batched_tokens // q)
        return tuple(sorted({min(local * self.pcp_world_size, limit)
                             for local, width in shapes if width == q and limit > 0}))

    def _phase_decode_cap(self, cap: int, budget: int, *, in_window: bool) -> int:
        """Restrict only a confirmed D head. Never issue or move a scheduled row."""
        if (
            not self.sawtooth_enabled or not self.sawtooth_native_spec_async
            or not self.sawtooth_native_decode_stagger or self.decode_stagger != 2
            or self.sawtooth_pair_head is not True or self.sawtooth_pipeline_capacity < 3
            or self.pcp_world_size <= 1
            # Same frozen-cohort condition as PairEngine._schedule. An
            # already issued head still needs a real slot, never invented here.
            or (self.sawtooth_available_batches < 2 and not (
                in_window and self.sawtooth_available_batches == 1
                and self.sawtooth_split_prefill_tail
            ))
            or self.parallel_config.pipeline_parallel_size != 2
            or self.parallel_config.data_parallel_size != 1
            or not self.sawtooth_spec_prefill_supported or not self._decode_graph_caps
            or self.num_prefill_lookahead != 1 or self.sawtooth_spec_decode_only
            or self._pause_state != PauseState.UNPAUSED or self.policy != SchedulingPolicy.FCFS
            or self.kv_holding_waiting or self.async_kv_waiting
            or self.num_waiting_for_streaming_input or self._inflight_prefills
            or self.connector is not None or self.ec_connector is not None
            or self.lora_config is not None or self.cache_aware_window
            or self.aux_output_connector is not None or self.local_prefill_interval != 1
            or self.scheduler_config.long_prefill_token_threshold
            or getattr(self, "_pd_next", None) is not None
            or bool(self.waiting) != in_window
            or (in_window and self._replay_reason != "use_ready_decode")
            or (not in_window and self.sawtooth_defer_dependent_decode)
        ):
            return cap
        n = len(self.running)
        pcp = self.pcp_world_size
        width = self.num_spec_tokens + 1
        if n < 2 * pcp or cap < pcp or n > 2 * self._decode_graph_caps[-1]:
            return cap
        step = self.current_step
        ready = sum(r.next_decode_eligible_step <= step for r in self.running)
        if ready <= (n + 1) // 2 or (in_window and n - ready < pcp):
            return cap
        from vllm.v1.core.sched.saw_phase_cost import plan as phase_pair_plan
        target = phase_pair_plan(
            self._decode_graph_caps, pcp, width, n, ready, cap,
            self._phase_measured_cost,
        )
        if target is None or target >= cap or max(target, n - target) * width > budget:
            return cap
        # No partner spill outside a refill window. Native cadence and
        # rollback remain authoritative; never shrink a previously issued head.
        if not in_window and n - target > self._decode_graph_pair_cap(n):
            return cap
        found = 0
        for req in self.running:
            due = req.next_decode_eligible_step
            if (req.status != RequestStatus.RUNNING or req.is_finished()
                    or req.is_prefill_chunk or req.use_structured_output or req.resumable
                    or req.has_encoder_inputs or req.mm_features or req.num_stale_output_tokens
                    or not self._sawtooth_is_decode(req, 1)
                    or due not in (step, step + 1)
                    or len(req.spec_token_ids) != width - 1
                    or req.num_tokens_with_spec + req.num_output_placeholders
                    - req.num_computed_tokens != width
                    or req.num_computed_tokens + width >= self.max_model_len
                    or req.num_computed_tokens + width - req.num_output_placeholders
                    >= req.num_prompt_tokens + req.max_tokens
                    or self.sawtooth_request_ledger.has_split_tail(req.request_id)):
                return cap
            if req.num_in_flight_tokens or req.num_output_placeholders:
                if (req.num_in_flight_tokens != width or req.num_output_placeholders != width
                        or not self.sawtooth_allow_early_admission
                        or not self.sawtooth_request_ledger.can_overlap_spec(req.request_id)):
                    return cap
            if due == step:
                if self._sawtooth_running_tokens(req, step) != width:
                    return cap
                found += 1
        if found != ready:
            return cap
        return target

    def _spec_pair_admission(self, live: list[Request]) -> int:
        # Size only new admissions, never move issued rows across broadcast
        # slots. The second cohort still passes the normal stagger/lease checks.
        n = len(live)
        half = (n + 1) // 2
        cap = self._decode_graph_pair_cap(n)
        from bisect import bisect_left

        tiers = self._decode_graph_caps
        if not tiers or half > tiers[-1]:
            return half
        high = tiers[bisect_left(tiers, half)]
        if cap == half == high:
            return half
        q = self.num_spec_tokens + 1
        if (
            self.sawtooth_pipeline_capacity < 3
            or not self.sawtooth_spec_prefill_supported
            or self.async_kv_waiting or self.num_waiting_for_streaming_input
            or self.connector is not None or self.ec_connector is not None
            or self.lora_config is not None or self.policy != SchedulingPolicy.FCFS
            or self._pause_state != PauseState.UNPAUSED
            or any(
                r.is_prefill_chunk or r.num_stale_output_tokens or r.has_encoder_inputs
                or r.mm_features or len(r.spec_token_ids) != q - 1
                or r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens != q
                or r.num_computed_tokens + q >= self.max_model_len
                or r.num_computed_tokens + q - r.num_output_placeholders
                >= r.num_prompt_tokens + r.max_tokens
                for r in live
            )
        ):
            return half
        # A ceiling alone cannot shrink an existing stagger. At a
        # pair boundary, use the smaller graph first if both current cohorts
        # would otherwise pad to the larger graph. Do not edit an issued
        # SchedulerOutput, draft state, order, or the eligibility clock.
        small = n - cap
        step = self.current_step
        ready = sum(r.next_decode_eligible_step <= step for r in live)
        # Preserve an existing unequal partner if it fits the very
        # same graph capacities. Avoid spilling its last row to a third head.
        if (self.sawtooth_pair_head is False
                and cap < ready <= min(high, n - self.pcp_world_size)):
            return ready
        if (self.sawtooth_pair_head is True
                and not self.sawtooth_defer_dependent_decode
                and not self.sawtooth_spec_decode_only
                and not self.cache_aware_window
                and self.aux_output_connector is None
                and self.local_prefill_interval == 1
                and len(live) == len(self.running)):
            if small < ready < cap and all(
                r.next_decode_eligible_step in (step, step + 1)
                and r.status == RequestStatus.RUNNING
                and (r.next_decode_eligible_step > step or (
                    self._sawtooth_running_tokens(r, step) == q
                    and (
                        (not r.num_in_flight_tokens and not r.num_output_placeholders)
                        or (
                            # Limit fresh admissions only. The one active producer
                            # must already own a full-width enqueued tail. Existing
                            # rollback and live-generation guards still apply.
                            self.sawtooth_allow_early_admission
                            and r.num_in_flight_tokens == r.num_output_placeholders == q
                            and self.sawtooth_request_ledger.can_overlap_spec(r.request_id)
                        )
                    )
                ))
                for r in live
            ):
                # The partner sees the ordinary FCFS queue, including all
                # skipped rows. No second reduction for an overdue request.
                return small
        return cap

    def _decode_graph_pair_cap(self, n: int) -> int:
        """Minimize total padded rows without increasing the larger graph.

        Only cap new admissions. If multiple splits use the same graphs,
        prefer the smallest imbalance. Never defer a request to fill a graph.
        """
        from bisect import bisect_left

        half = (n + 1) // 2
        tiers = self._decode_graph_caps
        if not tiers or n < 2 * self.pcp_world_size or half > tiers[-1]:
            return half
        large = tiers[bisect_left(tiers, half)]
        small = tiers[bisect_left(tiers, max(self.pcp_world_size, n - large))]
        return max(half, n - small)

    def _plain_decode_pair_cap(self, cap: int, budget: int) -> int:
        """Limit only new PP2 admissions. Never split an issued SchedulerOutput."""
        n = len(self.running)
        target = self._decode_graph_pair_cap(n)
        if (
            n < 2 * self.pcp_world_size
            or target >= cap
            or budget < n
            or self.sawtooth_pipeline_capacity < 3
            or self.sawtooth_pair_head is None
            or self._pause_state != PauseState.UNPAUSED
            or self.waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or self.sawtooth_defer_dependent_decode
            or self.sawtooth_spec_decode_only
            or self.num_spec_tokens
            or self.connector is not None
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.policy != SchedulingPolicy.FCFS
        ):
            return cap

        step = self.current_step
        # Steady state: stagger alone bounds this head. Avoid a second
        # eligibility/ledger walk when the cap cannot change the selection.
        if sum(r.next_decode_eligible_step > step for r in self.running) >= n - target:
            return cap

        # Keep FCFS and native stagger. A row held back at step t can join
        # the previous cohort at t+1. Restore ordinary admission if overdue.
        for req in self.running:
            due = req.next_decode_eligible_step
            if (
                req.is_finished()
                or req.is_prefill_chunk
                or not self._sawtooth_is_decode(req, 1)
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_stale_output_tokens
                or req.num_in_flight_tokens > 1
                or (
                    req.num_tokens_with_spec + req.num_output_placeholders
                    - req.num_computed_tokens != 1
                )
                or req.num_computed_tokens + 1 >= self.max_model_len
                or req.num_computed_tokens + 2 - req.num_output_placeholders
                >= req.num_prompt_tokens + req.max_tokens
                or due > step + 1
                or due < step
            ):
                return cap
            # For a second head, its partner cannot be due yet. Both tails
            # must be enqueued before the engine admits the next pair.
            if (
                req.num_in_flight_tokens
                and (self.sawtooth_pair_head or due <= step)
                and not self.sawtooth_can_schedule(req)
            ):
                return cap
        return target

    def _sawtooth_request_cap(self, defer_prefills: bool) -> int:
        """Leave independent requests for the other free pipeline slots.

        Count only waiting requests that can fit in the remaining request
        capacity. An arbitrarily large backlog must not turn a full running
        set back into one batch. This is a request cap, not a token cap: long
        prefill chunks retain the configured token budget.
        """
        if self.sawtooth_enabled and self.sawtooth_pipeline_capacity > 1:
            live = [request for request in self.running if not request.is_finished()]
            if (
                live
                and not (self.waiting or self.kv_holding_waiting)
                and all(self._sawtooth_is_decode(request, 1) for request in live)
            ):
                # Two staggered decode microbatches share the live requests.
                # Keep all three physical slots, including the wrap consumer.
                # Never count an ineligible request as runnable or wait for it.
                if (
                    self.sawtooth_native_spec_async
                    and self.sawtooth_native_decode_stagger
                    and self.decode_stagger == 2
                    and self.parallel_config.pipeline_parallel_size == 2
                    and self.pcp_world_size > 1
                    and len(live) >= 2 * self.pcp_world_size
                    and not any(r.use_structured_output or r.resumable for r in live)
                ):
                    return min(self.max_num_running_reqs, self._spec_pair_admission(live))
                return self.max_num_running_reqs
        if self.sawtooth_spec_decode_only:
            return self.max_num_running_reqs
        slots = self.sawtooth_available_batches
        if not self.sawtooth_enabled or slots <= 1:
            return self.max_num_running_reqs

        eligible = 0
        has_decode = False
        has_prefill = False
        for request, count in self._sawtooth_running_candidates(
            self.current_step, defer_prefills=defer_prefills
        ):
            is_decode = self._sawtooth_is_decode(request, count)
            has_decode |= is_decode
            has_prefill |= not is_decode
            eligible += 1

        waiting_capacity = max(
            0,
            self._sawtooth_worker_limit()
            - len(self.running)
            - self.num_waiting_for_streaming_input,
        )
        for queue in (self.kv_holding_waiting, self.waiting):
            if waiting_capacity == 0:
                break
            for request in queue:
                if waiting_capacity == 0:
                    break
                if not self._sawtooth_waiter_ready(request) or (
                    defer_prefills
                    and request.num_computed_tokens < request.num_tokens - 1
                ):
                    continue
                has_prefill = True
                eligible += 1
                waiting_capacity -= 1

        # Cohort splitting must not leave ready P/D apart while token budget
        # remains. Pure workloads retain their pipeline batching policy.
        if has_decode and has_prefill:
            return self.max_num_running_reqs

        # A blocked waiter can become ready during the regular admission loop.
        # Keep that opportunity even when the initial estimate was zero.
        slots = max(1, slots)
        return max(1, (eligible + slots - 1) // slots)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._sawtooth_tail_candidates.clear()
        self._sawtooth_pair_candidate = None
        self._sawtooth_pair_budget_active = False
        self._sawtooth_pair_prefill_budget = None
        self.current_step += 1
        self._replay_offer = None
        self._replay_reason = "unplanned"
        if (getattr(self, "_refill_window_state", None) is not None
                and (not self.waiting or self.waiting.peek_request() is not self._refill_window_state[0])):
            self._refill_window_state = None

        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
        # Whether a waiting request was admitted with prompt left to compute.
        # Separate from `prefill_scheduled`, which covers only the running loop.
        prefill_admitted = False
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)
        defer_prefills = defer_prefills or self.sawtooth_spec_decode_only
        request_cap = self._sawtooth_request_cap(defer_prefills)
        pair_budget = (
            None
            if defer_prefills
            else self._sawtooth_pair_budget(min(token_budget, input_budget))
        )
        spec_d_only = bool(
            self.num_spec_tokens and self.num_prefill_lookahead and pair_budget == 0
        )
        self._replay_defer = defer_prefills
        if pair_budget is not None:
            self._sawtooth_pair_prefill_budget = pair_budget
            if not spec_d_only:
                request_cap = self.max_num_running_reqs
            self._sawtooth_pair_budget_active = True

        # The request cap was estimated before the refill forecast. A waiting
        # prompt is compatible with a confirmed D/D window, never with a
        # speculative forecast alone. Keep the original cap for mixed work.
        if (self.num_spec_tokens and not defer_prefills
                and self.sawtooth_pair_head is True
                and ((spec_d_only and self._replay_reason == "use_ready_decode")
                     or (not self.waiting and pair_budget is None))):
            request_cap = self._phase_decode_cap(
                request_cap, min(token_budget, input_budget), in_window=spec_d_only
            )

        # A zero prefill budget for the partner used to lift the request cap.
        # Keep the prefill policy intact and constrain only plain decode here.
        if (
            self._balance_plain_decode
            and getattr(self, "decode_stagger", 1) == 2
            and not defer_prefills
        ):
            request_cap = self._plain_decode_pair_cap(
                request_cap, min(token_budget, input_budget)
            )

        pd_hold = None
        if getattr(self, "_pd_next", None) is not None:
            if defer_prefills:
                self._pd_next = None
            else:
                pd_hold = self._sawtooth_pd_apply(
                    request_cap, min(token_budget, input_budget)
                )

        admission_trace = get_sawtooth_schedule_trace()
        admission = None
        if self.sawtooth_enabled and admission_trace.enabled:
            admission = admission_snapshot(
                self,
                request_cap,
                token_budget,
                defer_prefills,
            )

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        num_eligible_reqs = num_running + num_waiting
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the input budget so it never
            # cuts a request below max_num_batched_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold, input_budget // num_eligible_reqs
            )

        # Local prefill cadence: hold prefill until the interval since the last
        # prefill-carrying step has elapsed, so decode runs in longer
        # uninterrupted stretches. Mirrors the DP gate above, including its
        # capacity escape: once a release step cannot drain the waiting queue,
        # throttling stops (#44558, test_throttle_capacity_bound_guard_admits).
        # Without that escape a backed-up engine holds both admissions and
        # in-flight chunks for interval-1 of every interval steps, capping
        # prefill at roughly one budget per interval and growing the waiting
        # queue without bound.
        if (
            not defer_prefills
            and self.local_prefill_interval > 1
            and not self.prefill_capacity_bound
            # This call becomes executed step num_executed_steps + 1 if it
            # schedules anything, and last_prefill_step is stamped on the same
            # convention below.
            and (self.num_executed_steps + 1) - self.last_prefill_step
            < self.local_prefill_interval
            and any(not r.is_prefill_chunk for r in self.running)
        ):
            defer_prefills = True

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            at_request_cap = len(num_scheduled_tokens) >= request_cap
            if at_request_cap and not self._sawtooth_can_pack_prefill_tail(
                num_scheduled_tokens
            ):
                if admission is not None:
                    admission["running_stop"] = "request_cap"
                break
            request = self.running[req_index]
            if pd_hold and request.request_id in pd_hold:
                req_index += 1
                continue
            if self.sawtooth_enabled:
                candidate_tokens = self._sawtooth_running_tokens(
                    request, self.current_step
                )
                is_decode = self._sawtooth_is_decode(request, candidate_tokens)
                if (
                    not candidate_tokens
                    or (at_request_cap and is_decode)
                    or (spec_d_only and not is_decode)
                ):
                    req_index += 1
                    continue
            if input_budget <= draft_slots:
                break

            if (
                not self.sawtooth_enabled
                and request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if (
                (not self.sawtooth_enabled or self.sawtooth_native_decode_stagger)
                and self.current_step < request.next_decode_eligible_step
            ):
                # V2+PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            if (
                self.ec_connector is not None
                and request.mm_features
                and not self.ec_connector.ensure_cache_available(
                    request,
                    request.num_computed_tokens - request.num_output_placeholders,
                )
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )

            # Apply Mamba alignment before encoder caps.
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            duplicate_encoder_inputs: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=self.num_prefill_lookahead,
                )

            # Multi-module MTP: avoid ending a prefill chunk within
            # num_prefill_lookahead of the prefill end.
            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )
            num_new_tokens = self._sawtooth_split_tail_tokens(
                request,
                request.num_computed_tokens,
                num_new_tokens,
                num_scheduled_tokens,
            )

            if (
                self.sawtooth_enabled and self.num_spec_tokens
                and self._sawtooth_pair_budget_active and is_decode
                and num_new_tokens != candidate_tokens
            ):
                # Never shorten an issued verification row set for a P cut.
                req_index += 1
                continue
            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # 5. Insufficient budget to keep a multi-module MTP prefill
                #    chunk out of the prefill-lookahead window.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                        delay_cache_blocks=self.sawtooth_enabled,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break

                    # An opportunistic decode offer must not evict prompt work.
                    if self.sawtooth_spec_decode_only or spec_d_only:
                        break
                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    preemptible = self.running
                    if self.sawtooth_enabled:
                        preemptible = [
                            r for r in self.running if not r.num_in_flight_tokens
                        ]
                        if not preemptible:
                            break
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            preemptible,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = preemptible[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if (
                        self.policy == SchedulingPolicy.PRIORITY
                        or self.sawtooth_enabled
                    ):
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            restored = num_scheduled_tokens.pop(preempted_req_id)
                            token_budget += restored
                            input_budget += restored + draft_slots
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if (
                    self.policy == SchedulingPolicy.PRIORITY
                    and request.status == RequestStatus.PREEMPTED
                ):
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                encoder_compute_budget = new_encoder_compute_budget
            if encoder_inputs_to_schedule or external_load_encoder_input:
                self._allocate_encoder_inputs(
                    request,
                    (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                    duplicate_encoder_inputs,
                )

        # Record the LoRAs of all running requests, including those not
        # scheduled in this step, which can join a later batch.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in self.running
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        if (not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL
                and not self.sawtooth_spec_decode_only and not spec_d_only):
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                holds_blocks = self._holds_kv_blocks(request_to_skip)
                if holds_blocks and from_queue is not self.kv_holding_waiting:
                    step_started_kv_loads.append(request_to_skip)
                elif holds_blocks:
                    step_skipped_kv_holding.appendleft(request_to_skip)
                elif from_queue is self.async_kv_waiting:
                    step_skipped_async_kv.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            active_limit = self.max_num_active_reqs
            if self.sawtooth_enabled and self._sawtooth_retiring:
                active_limit = min(active_limit, self._sawtooth_worker_limit())
                if len(self.running) + self.num_waiting_for_streaming_input >= active_limit:
                    logger.info_once(
                        "Sawtooth deferred replacement while a finished request "
                        "still owns an in-flight runner index"
                    )
            # No waiting request can fill a spent P budget. Avoid probing
            # every queued prefix and changing its replay metadata in vain.
            waiting_p = None
            if self.num_prefill_lookahead and pair_budget is not None:
                waiting_p = pair_budget - sum(
                    n for rid, n in num_scheduled_tokens.items()
                    if not self._sawtooth_is_decode(self.requests[rid], n)
                )
            while waiting_p is None or waiting_p > 0:
                at_request_cap = len(num_scheduled_tokens) >= request_cap
                if at_request_cap and not self._sawtooth_can_pack_prefill_tail(
                    num_scheduled_tokens
                ):
                    if admission is not None:
                        admission["waiting_stop"] = "request_cap"
                    break
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= active_limit or token_budget <= 0
                )
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                elif take_async_kv and self._pause_state == PauseState.UNPAUSED:
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue or (
                    not loads_only and input_budget <= draft_slots
                ):
                    break

                request = request_queue.peek_request()
                request_id = request.request_id
                if at_request_cap and self._sawtooth_is_decode(request, 1):
                    skip_request(request_queue)
                    continue

                ready_to_schedule = self._handle_blocked_waiting_request(request)
                if not ready_to_schedule:
                    skip_request(request_queue)
                    continue

                if request.num_stale_output_tokens and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    if request.resumable and self.num_hash_lookahead_tokens:
                        # Resident KV can retain a discarded streaming token's
                        # hash. Recomputing KV must use the current token sequence.
                        request.block_hashes.clear()
                        request.update_block_hashes()
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = (
                        self.aux_output_connector.max_cache_hit(request)
                        if self.aux_output_connector is not None
                        else None
                    )
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size
                        block_aligned_local = (
                            num_new_local_computed_tokens - partial_tail
                        )
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, block_aligned_local
                            )
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        if self.prefix_replay_tokens and not (
                            ext_tokens and self._load_restores_replay_window(request)
                        ):
                            # DSV41 SWA bounded replay recomputes the hit's last
                            # window, from the block holding its first
                            # token; the sliding-window groups retire
                            # whole blocks below the window of the hit's
                            # next token. Hits end on a block boundary, or
                            # a hit ending one token short of one would
                            # retire the block the replay starts in. A load
                            # that carries the window replays nothing.
                            ext_tokens -= ext_tokens % self.block_size
                            load_kv_async = load_kv_async and ext_tokens > 0

                        if partial_tail and ext_tokens > partial_tail:
                            # Remote strictly exceeds the full local hit: drop the
                            # sub-block tail so no CoW is needed, and let the load
                            # cover it. Trim the partial block out of the local
                            # computed blocks so it is not adopted from the cache.
                            new_computed_blocks = (
                                self.kv_cache_manager.truncate_computed_blocks(
                                    new_computed_blocks, block_aligned_local
                                )
                            )
                            num_new_local_computed_tokens = block_aligned_local
                            num_external_computed_tokens = ext_tokens
                        elif partial_tail:
                            # Remote does not exceed the full local hit: keep the
                            # local sub-block tail and load nothing external.
                            num_external_computed_tokens = 0
                            # Nothing to load remotely -> not an async-load step;
                            # clearing avoids the `load_kv_async` assert below.
                            load_kv_async = False
                        else:
                            num_external_computed_tokens = ext_tokens

                        if self.aux_output_connector is not None:
                            num_external_computed_tokens = (
                                self.aux_output_connector.cap_external_hit(
                                    request,
                                    num_new_local_computed_tokens,
                                    num_external_computed_tokens,
                                )
                            )
                            load_kv_async &= num_external_computed_tokens > 0

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No external tokens back the deeper local hit, so its
                            # resume boundary would have no valid Mamba state.
                            # Reconcile to the boundary every group agrees on.
                            (
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                request.shared_prefix_boundary,
                            ) = self.kv_cache_manager.get_computed_blocks(
                                request, max_cache_hit_length
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens
                    # DSV41 SWA bounded replay: a KV load that carries the
                    # window is taken as is; any other hit no longer than the
                    # replayed window would be recomputed in full and save
                    # nothing.
                    window_loaded = bool(
                        num_external_computed_tokens
                    ) and self._load_restores_replay_window(request)
                    if (
                        not window_loaded
                        and 0 < num_computed_tokens <= self.prefix_replay_tokens
                    ):
                        new_computed_blocks = (
                            self.kv_cache_manager.empty_kv_cache_blocks
                        )
                        num_new_local_computed_tokens = 0
                        num_external_computed_tokens = 0
                        connector_prefix_cache_hits = 0
                        num_computed_tokens = 0
                        load_kv_async = False

                    # Include encoder inputs needed to replay the prefix tail.
                    ec_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        ec_computed_tokens = max(
                            0, num_computed_tokens - self.prefix_replay_tokens
                        )
                    if self._ec_transfer_pending(request, ec_computed_tokens):
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats and request.num_preemptions <= 0:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                    self._set_kv_fetch_stage(
                        request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                    if self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if (load_kv_async and not self._admits_inflight_kv_load()) or (
                    loads_only and not load_kv_async
                ):
                    # Past --max-num-inflight-kv-loads, or needs a running slot
                    # while none is free. It waits at the head of its queue;
                    # other queues may still admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    if did_prefix_cache_lookup:
                        # Fresh admission: local and/or sync external hit.
                        num_replay_tokens = self._mark_prefix_replay(
                            request, num_computed_tokens, window_loaded
                        )
                        num_computed_tokens -= num_replay_tokens
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    # Not for diffusion where draft tokens can't be padded.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and self.num_sampled_tokens_per_step > 0
                        and num_new_tokens == 1
                        and not prefill_scheduled
                        and (scheduled_running_reqs or num_computed_tokens > 0)
                    ):
                        padded_num_tokens = 1 + self.num_spec_tokens
                        # Pad only when there is room for the sampled token(s).
                        if (
                            num_computed_tokens
                            + padded_num_tokens
                            + self.num_sampled_tokens_per_step
                            <= self.max_model_len
                        ):
                            if padded_num_tokens > request_token_budget:
                                # Prefer to not schedule than schedule un-padded.
                                break
                            num_new_tokens = padded_num_tokens
                            pad_spec_decode = True

                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0

                    # Apply Mamba alignment before encoder caps.
                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break
                        if (
                            pad_spec_decode
                            and num_new_tokens != 1 + self.num_spec_tokens
                        ):
                            # Alignment clipped the placeholder rows. The split
                            # aligns prefill chunks, but the padded tail rows are
                            # speculative positions, not prefill tokens. A padded
                            # request must keep all 1 + num_spec rows or the
                            # sampler's row count stops matching its query rows,
                            # so drop the padding instead of shortening it.
                            num_new_tokens = 1
                            pad_spec_decode = False

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                            duplicate_encoder_inputs,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=self.num_prefill_lookahead,
                        )

                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )
                    if (
                        self._sawtooth_chunk_admission_enabled()
                        and not request.has_encoder_inputs
                        and not request.use_structured_output
                        and not request.resumable
                        and not num_external_computed_tokens
                        and not num_replay_tokens
                    ):
                        manager = self.kv_cache_manager
                        watermark = manager.watermark_blocks if self.running else 0
                        num_new_tokens = self._sawtooth_chunk_kv_limit(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            new_computed_blocks.blocks,
                            manager.block_pool.get_num_free_blocks() - watermark,
                        )
                    num_new_tokens = self._sawtooth_split_tail_tokens(
                        request,
                        num_computed_tokens,
                        num_new_tokens,
                        num_scheduled_tokens,
                    )

                    if (
                        request.has_encoder_inputs
                        and not self.scheduler_config.enable_chunked_prefill
                        and not self.is_mm_encoder_only
                        and num_new_tokens > 0
                        and num_new_tokens < request.num_tokens - num_computed_tokens
                    ):
                        # Encoder cache pressure must not split a prompt that
                        # requires full prefill. Release references acquired by hits.
                        self.encoder_cache_manager.free(request)
                        num_new_tokens = 0

                    if num_new_tokens == 0:
                        # The request cannot be scheduled. Requeue it so it does
                        # not stall the requests behind it.
                        skip_request(request_queue)
                        continue

                # During async KV load, no forward pass is run yet.
                # Allocate speculative lookahead slots later to avoid
                # mismatching local and remote block counts.
                limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                reserved_blocks = 0
                if load_kv_async:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations)
                    # plus its own spec decode step blocks, to avoid deadlock and
                    # predictable preemptions.
                    reserved_blocks = (
                        self._inflight_prefill_reserved_blocks()
                        + self._spec_decode_step_blocks
                    )

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_tokens_past_hit,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async or self.sawtooth_enabled,
                    skip_zeroing_group_ids=(
                        self.connector.get_loaded_kv_cache_group_ids(request)
                        if load_kv_async and self.connector is not None
                        else ()
                    ),
                    num_encoder_tokens=num_encoder_tokens,
                    # A sole one-token request finishes in this batch or an
                    # older in-flight batch. Keep its KV until normal retirement;
                    # the next request must still fit its current chunk.
                    full_sequence_must_fit=(
                        self.scheduler_reserve_full_isl
                        and not self._sawtooth_finishing_prefill(num_scheduled_tokens)
                    ),
                    reserved_blocks=reserved_blocks,
                    has_scheduled_reqs=bool(self.running),
                )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    defer_load = (
                        load_kv_async
                        and self.defer_async_loads
                        and self.sched_step_seq > self.processed_step_seq
                    )
                    if defer_load:
                        request.last_sched_seq = self.sched_step_seq
                        self.deferred_loads[request_id] = (
                            self.sched_step_seq,
                            num_external_computed_tokens,
                            connector_prefix_cache_queries,
                            connector_prefix_cache_hits,
                        )
                    else:
                        self.connector.update_state_after_alloc(
                            request,
                            self.kv_cache_manager.get_blocks(request_id),
                            num_external_computed_tokens,
                        )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                        and not defer_load
                    ):
                        preempted = request.num_preemptions > 0
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=preempted,
                            # The connector knows the tier only after the load
                            # plan above exists.
                            hits_by_source=(
                                self.connector.get_external_cache_hit_sources(
                                    request, connector_prefix_cache_hits
                                )
                                if connector_prefix_cache_hits and not preempted
                                else None
                            ),
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request, num_new_local_computed_tokens
                    )

                if load_kv_async:
                    # This path deliberately does not reach `prefill_admitted`
                    # below, so it does not restart the prefill cadence:
                    # `num_new_tokens` was set to 0 above, so the step carries
                    # no prefill compute for this request. The interval is
                    # timed from steps that actually prefilled; refreshing it
                    # here would start the cadence from a step that did none.
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(
                            request, num_computed_tokens
                        )
                    self._reserve_parked(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens + draft_slots
                if waiting_p is not None:
                    waiting_p -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                self._set_kv_fetch_stage(request, None)
                drafts_needed = drafts_needed or not self._drafts_unused(
                    request, num_computed_tokens, num_new_tokens
                )
                if pad_spec_decode:
                    assert num_new_tokens == 1 + self.num_spec_tokens
                    scheduled_spec_decode_tokens[request_id] = [
                        -1
                    ] * self.num_spec_tokens
                # Must use the SAME predicate as the deferral gate in the
                # waiting loop (`num_computed_tokens < num_tokens - 1`).
                # Stamping on `< num_prompt_tokens` instead let a request with
                # exactly one token left pass the gate on a held step and still
                # restart the interval -- which is every full prefix-cache hit,
                # and every remote-KV resume, since those set
                # num_computed_tokens = num_tokens - 1.
                prefill_admitted |= num_computed_tokens < request.num_tokens - 1
                # Track requests still prefilling after this chunk. A promoted load
                # also stays tracked until _update_after_schedule drops it.
                if (
                    num_computed_tokens + num_new_tokens < request.num_tokens
                    or request in self._parked_reservations
                ):
                    self._inflight_prefills.add(request)
                self._unreserve_parked(request)
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    self._allocate_encoder_inputs(
                        request,
                        (encoder_inputs_to_schedule or [])
                        + external_load_encoder_input,
                        duplicate_encoder_inputs,
                    )

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if step_skipped_async_kv:
                self.async_kv_waiting.prepend_requests(step_skipped_async_kv)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        # Count this step before stamping the cadence below, so that
        # last_prefill_step includes the step that carried the prefill.
        if total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1

        # Restart the cadence interval from any step that carried prefill,
        # whether a new admission or a running chunk.
        if self.local_prefill_interval > 1 and (prefill_scheduled or prefill_admitted):
            self.last_prefill_step = self.num_executed_steps

        assert token_budget >= 0
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        if self.sawtooth_enabled:
            assert len(self.running) + self.num_waiting_for_streaming_input <= self._sawtooth_worker_limit()
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(
            self.running
        )

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in scheduled_new_reqs
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Mamba "align" boundary states must be handed off with exact block ids;
        # they cannot be reconstructed from a connector's append-only block
        # table. Drained every step so stale offers cannot accumulate.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()

        kv_connector_block_state = None
        if self.connector is not None:
            # Any request scheduled this step can become a connector job now,
            # not only the ones that were allocated blocks: a store save lands
            # on the step that fills a block, which allocated none.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(
                req_id for req_id in boundary_state_offloads if req_id in self.requests
            )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        kv_cache_block_copies, cow_retained_blocks = (
            self.kv_cache_manager.take_kv_cache_block_copies()
        )
        if kv_cache_block_copies:
            # The copies run with this step's execution; the first non-empty
            # step at or after it gets seq `sched_step_seq + 1` (0-token steps
            # do not advance the seq), and its completion implies the copies
            # have run.
            self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
        pending_kv_cache_block_copies = kv_cache_block_copies or None

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]

        scheduled_encoder_input_stats = None
        if (
            self.log_stats
            and self.observability_config.enable_logging_iteration_details
        ):
            scheduled_encoder_input_stats = self._make_scheduled_encoder_input_stats(
                scheduled_encoder_inputs
            )

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            scheduled_encoder_input_stats=scheduled_encoder_input_stats,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            kv_cache_block_copies=pending_kv_cache_block_copies,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = (
                self.aux_output_connector.build_connector_meta(
                    scheduler_output, self.requests
                )
            )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            if admission is not None:
                admission.update(
                    pair_head=self.sawtooth_pair_head,
                    prefill_budget=pair_budget,
                    spec_d_only=spec_d_only,
                    selected=dict(num_scheduled_tokens),
                    selected_kinds={
                        rid: "D"
                        if self._sawtooth_is_decode(self.requests[rid], n)
                        else "P"
                        for rid, n in num_scheduled_tokens.items()
                    },
                    remaining_token_budget=token_budget,
                    remaining_input_budget=input_budget,
                    preempted_req_ids=[r.request_id for r in preempted_reqs],
                )
                admission_trace.emit("scheduler.admission", admission)
            self._update_after_schedule(scheduler_output)
        if (
            self._balance_plain_decode and self.sawtooth_defer_dependent_decode
            and not defer_prefills and not preempted_reqs and not self.waiting
            and not self._inflight_prefills and scheduler_output.sawtooth_request_steps
            and any(
                step.token_start < self._sawtooth_prefill_end(self.requests[rid])
                for rid, step in scheduler_output.sawtooth_request_steps.items()
            )
        ):
            self._pd_next = self._sawtooth_pd_handoff(self.current_step + 1)
        return scheduler_output

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
        if not self.needs_kv_cache_zeroing:
            return None
        return new_block_ids_to_zero or None

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.

        drop_stale_output: drop (rather than deliver) any in-flight output; used
        by reset_prefix_cache, whose same-step resume would otherwise deliver
        tokens out of order, and for connectors with a pending KV hand-off,
        which the preemption's block free would leave without valid KV.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        if self.sawtooth_enabled and request.num_in_flight_tokens:
            raise RuntimeError("Cannot preempt a live virtual pipeline step")
        if self.sawtooth_enabled:
            self.sawtooth_request_ledger.forget(request.request_id)
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        # Async scheduling: mark all in-flight output as stale. Its tokens are
        # still delivered on return (dropping them would perturb spec-decode
        # acceptance) but must not mutate the reset counters; each step drains
        # its share in update_from_output. num_in_flight_tokens already
        # includes any undrained stale share, so assign rather than accumulate.
        # An undrained drop-mode share stays dropped: its positions have
        # already been resampled.
        request.drop_stale_output = drop_stale_output or (
            request.drop_stale_output and request.num_stale_output_tokens > 0
        )
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        if self.sawtooth_enabled:
            for data in scheduler_output.scheduled_new_reqs:
                assert data.prefill_token_ids is not None
                self._sawtooth_prefill_lens[data.req_id] = len(data.prefill_token_ids)
            # Snapshot before advancing optimistic counters. The bool is copied
            # unchanged with every virtual-round SchedulerOutput replacement.
            scheduler_output.sawtooth_has_decode = any(
                self._sawtooth_is_decode(self.requests[rid], count)
                for rid, count in num_scheduled_tokens.items()
            )
            # Count accepted prefill heads, including packed batches, once.
            # Empty probes, decode and virtual continuations do not advance parity.
            has_prefill = any(
                not self._sawtooth_is_decode(self.requests[rid], count)
                for rid, count in num_scheduled_tokens.items()
            )
            if num_scheduled_tokens and (
                self.sawtooth_pair_head is not None or has_prefill
            ):
                # Publish a plan only after successful admission. Empty probes
                # do not consume the partner budget or advance pair parity.
                if (
                    self._sawtooth_is_pair_head()
                    and not has_prefill
                    and self.sawtooth_balance_prefill_pairs
                ):
                    # 纯 D 开头时，第二块只允许已就绪的 D，不拆小 P 凑对。
                    # 这里限制的是 P 预算，D 仍按原依赖和 token 预算准入。
                    # 无可用 D 则空调度，推进本批；P 留到下一对重新算预算。
                    self._sawtooth_pair_next_budget = 0
                else:
                    self._sawtooth_pair_next_budget = (
                        self._sawtooth_pair_candidate
                        if self._sawtooth_is_pair_head()
                        and has_prefill
                        and self._sawtooth_pair_budget_active
                        else None
                    )
            if has_prefill:
                self._sawtooth_prefill_batches += 1
            scheduler_output.sawtooth_request_steps = {
                rid: self.sawtooth_request_ledger.admit(
                    rid,
                    self.requests[rid].num_computed_tokens,
                    count,
                    self.requests[rid].num_computed_tokens + count
                    >= self.requests[rid].num_tokens
                    + self.requests[rid].num_output_placeholders,
                    split_tail=self._sawtooth_tail_candidates.get(rid, False),
                    num_speculative_tokens=len(
                        scheduler_output.scheduled_spec_decode_tokens.get(rid, ())
                    ),
                    async_spec=bool(
                        self.sawtooth_native_spec_async
                        and self._sawtooth_is_decode(self.requests[rid], count)
                        and count == 1 + len(
                            scheduler_output.scheduled_spec_decode_tokens.get(rid, ())
                        )
                        and not self.requests[rid].use_structured_output
                        and not self.requests[rid].resumable
                    ),
                )
                for rid, count in num_scheduled_tokens.items()
            }
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self.defer_block_free:
                # Record the in-flight step, to fence deferred block freeing.
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )
            # Drop from the in-flight-prefill set once it's no longer prefilling.
            if not request.is_prefill_chunk:
                self._inflight_prefills.discard(request)

        if self.sawtooth_enabled:
            scheduler_output.sawtooth_token_ends = {
                rid: self.requests[rid].num_computed_tokens
                for rid in num_scheduled_tokens
            }

        # Clear the finished and preempted request IDs.
        # NOTE: We shouldn't just clear() here because it will also affect
        # the scheduler output.
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """
        if self.sawtooth_enabled:
            # Resumable input stays terminal-gated. A new worker request-state
            # allocation must receive a new generation, even for the same ID.
            self.sawtooth_request_ledger.forget(session.request_id)

        # Keep all output tokens but the final sampled one.
        keep_end = session.num_tokens - 1
        assert keep_end >= session.num_computed_tokens
        del session._all_token_ids[keep_end:]
        del session.block_hashes[keep_end // self.hash_block_size :]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        extend_from_slice(
            session.prompt_token_ids,
            session._all_token_ids,
            session.num_prompt_tokens,
            keep_end,
        )

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        session.prefix_cache_hit_limit = session.get_prefix_cache_hit_limit()
        session.max_tokens = update.max_tokens
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []

        for req in running_reqs:
            req_id = req.request_id
            req_ids.append(req_id)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            new_token_ids=new_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _reject_on_encoder_cache_embed_mismatch(
        self,
        request: Request,
        input_id: int,
        identifier: str,
        cached_num_encoder_embeds: int,
        requested_num_encoder_embeds: int,
    ) -> bool:
        if cached_num_encoder_embeds == requested_num_encoder_embeds:
            return False
        logger.warning(
            "Encoder cache entry for multimodal identifier %r holds %d "
            "embeddings, but request %s input %d expects %d. A client-provided "
            "multimodal UUID may have been reused for different content.",
            identifier,
            cached_num_encoder_embeds,
            request.request_id,
            input_id,
            requested_num_encoder_embeds,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return True

    def _allocate_encoder_inputs(
        self,
        request: Request,
        input_ids: list[int],
        duplicate_input_ids: list[int],
    ) -> None:
        for input_id in input_ids:
            self.encoder_cache_manager.allocate(request, input_id)
            if self.ec_connector is not None:
                self.ec_connector.update_state_after_alloc(request, input_id)

        for input_id in duplicate_input_ids:
            self.encoder_cache_manager.check_and_update_cache(request, input_id)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, [], []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []
        duplicate_encoder_inputs = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule: dict[str, int] = {}
        num_embeds_to_schedule = 0

        encoder_window_end = (
            num_computed_tokens + num_new_tokens + shift_computed_tokens
        )
        lo, hi = get_mm_features_in_window(
            mm_features,
            start=num_computed_tokens,
            end=encoder_window_end,
        )
        # For encoder-decoder, all inputs sit at start_pos=0, so lo=0 always.
        if self.is_encoder_decoder:
            lo = 0

        for i in range(lo, hi):
            mm_feature = mm_features[i]
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and not self.is_encoder_decoder
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                if num_computed_tokens < start_pos:
                    # Account for EAGLE shift when rolling back to avoid
                    # encoder cache miss. This ensures the scheduled range
                    # stops before start_pos even with the shift.
                    num_new_tokens = max(
                        0, start_pos - (num_computed_tokens + shift_computed_tokens)
                    )
                else:
                    # The chunk starts on or inside the item (a prefix cache hit
                    # can end inside it), so there is nothing to roll back to.
                    # Schedule nothing until the rest of the item fits.
                    num_new_tokens = 0
                break

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    scheduled_num_encoder_embeds = mm_hashes_to_schedule[
                        item_identifier
                    ]
                    if self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        scheduled_num_encoder_embeds,
                        num_encoder_embeds,
                    ):
                        return [], 0, encoder_compute_budget, [], []
                    # The same encoder input has already been scheduled in the
                    # current step.
                    duplicate_encoder_inputs.append(i)
                    continue

                cached_num_encoder_embeds = (
                    self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                )
                if cached_num_encoder_embeds is not None and (
                    self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        cached_num_encoder_embeds,
                        num_encoder_embeds,
                    )
                ):
                    return [], 0, encoder_compute_budget, [], []

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input. No drafter shift here: its read-ahead into
                    # this unencoded input falls back to token embeddings.
                    num_new_tokens = min(
                        num_new_tokens, start_pos - num_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
            duplicate_encoder_inputs,
        )

    def _make_scheduled_encoder_input_stats(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> ScheduledEncoderInputStats | None:
        stats = ScheduledEncoderInputStats()

        for req_id, input_ids in scheduled_encoder_inputs.items():
            request = self.requests.get(req_id)
            if request is None:
                continue

            for input_id in input_ids:
                mm_feature = request.mm_features[input_id]
                stats.num_inputs += 1
                stats.output_tokens += mm_feature.mm_position.get_num_embeds()

        return stats if stats.num_inputs else None

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        prompt_token_id_logprobs_dict = (
            model_runner_output.prompt_token_id_logprobs_dict
        )
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        # Every GPU write enqueued by this and earlier steps has completed, so it is
        # safe to return deferred-free blocks to the pool.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
            self._drain_deferred_loads()

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids: set[str] = set()
        if kv_connector_output and kv_connector_output.failed_recving:
            failed_kv_load_req_ids.update(
                self._handle_failed_recving(kv_connector_output.failed_recving)
            )
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids.update(
                self._handle_invalid_blocks(
                    kv_connector_output.invalid_block_ids,
                    num_scheduled_tokens,
                )
            )
        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        # Stopped resumable requests to re-enqueue, in output order.
        continuing_reqs: list[Request] = []
        # The worker's output order follows its batch, not num_scheduled_tokens.
        req_indices = {
            req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
        }
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            output_is_stale = False
            if request is not None:
                if self.sawtooth_enabled:
                    self.sawtooth_request_ledger.settle(
                        scheduler_output.sawtooth_request_steps[req_id],
                        request.num_in_flight_tokens - num_tokens_scheduled,
                    )
                request.num_in_flight_tokens -= num_tokens_scheduled
                if self.sawtooth_enabled:
                    if request.is_finished():
                        # Abort retains request/KV ownership until the final
                        # device result, so a continuation cannot use a new slot.
                        if request.num_in_flight_tokens == 0:
                            self._free_request(request)
                        continue
                    if not self.num_spec_tokens:
                        self.kv_cache_manager.cache_blocks(
                            request,
                            scheduler_output.sawtooth_token_ends[req_id],
                        )
                # Drain any stale share (see _preempt_request) in lockstep.
                if request.num_stale_output_tokens > 0:
                    output_is_stale = True
                    request.num_stale_output_tokens -= num_tokens_scheduled
                    assert request.num_stale_output_tokens >= 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            # Drop-mode stale output (same-step resume) is discarded entirely.
            if output_is_stale and request.drop_stale_output:
                continue

            req_index = req_indices[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = num_draft_tokens - num_accepted
                # Rejections roll back num_computed_tokens (and, under async
                # scheduling, num_output_placeholders, which covers the spec
                # tokens). A stale rejection count predates the preemption
                # rollback and must not apply.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
                    if self.sawtooth_enabled:
                        self.sawtooth_request_ledger.reject(
                            scheduler_output.sawtooth_request_steps[req_id],
                            num_rejected,
                        )
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )
                if request.spec_decode_metrics is not None:
                    # Exclude grammar-invalidated drafts from the proposed
                    # count, mirroring make_spec_decoding_stats; the accepted
                    # bucket (j) is unaffected.
                    adj_draft_tokens = num_draft_tokens
                    if scheduler_output.num_invalid_spec_tokens:
                        adj_draft_tokens -= (
                            scheduler_output.num_invalid_spec_tokens.get(req_id, 0)
                        )
                    request.spec_decode_metrics.observe(
                        num_draft_tokens=adj_draft_tokens,
                        num_accepted=num_accepted,
                        detailed=self.spec_decode_metrics_level == "detailed",
                    )

            if self.sawtooth_enabled and self.num_spec_tokens:
                self.kv_cache_manager.cache_blocks(
                    request,
                    min(
                        self.sawtooth_request_ledger.requests[req_id].completed_end,
                        request.num_tokens,
                    ),
                )

            if (
                self.sawtooth_enabled
                and request.status == RequestStatus.RUNNING
                and not output_is_stale
            ):
                # A dependent decode may wait while other requests prefill.
                # Reclaim expired windows at completion instead of waiting for
                # this request's next allocation. Exclude every in-flight token
                # and apply speculative rollback first to preserve live readers.
                self.kv_cache_manager.remove_skipped_blocks(
                    request_id=req_id,
                    processed_computed_tokens=max(
                        0, request.num_computed_tokens - request.num_in_flight_tokens
                    ),
                    num_prompt_tokens=request.num_prompt_tokens,
                )

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_sampling_mask = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            ec_transfer_params = None
            prefill_stats = None
            watermarking = None
            status_before_stop = request.status

            # Check for stop and update request status.
            if new_token_ids:
                has_output_placeholders = request.num_output_placeholders > 0
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=output_is_stale
                )
                if (
                    not self.sawtooth_enabled
                    and not output_is_stale
                    and status_before_stop == RequestStatus.RUNNING
                    and (
                        has_output_placeholders
                        or self.num_spec_tokens > 0
                        or (
                            self.has_mamba_layers
                            and not self.scheduler_config.async_scheduling
                            and self.cache_config.enable_prefix_caching
                        )
                    )
                ):
                    # Publish finalized states before retirement or completion.
                    self.kv_cache_manager.cache_blocks(
                        request,
                        request.num_computed_tokens - request.num_in_flight_tokens,
                    )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True
            elif (
                self.is_mm_encoder_only
                and request.num_computed_tokens >= request.num_prompt_tokens
            ):
                # An encoder instance runs the encoder and publishes the
                # embeddings instead of sampling, so it stops as soon as the
                # whole prompt is consumed. Encoder inputs are never scheduled
                # past a multi-modal item the encoder cache could not admit, so
                # a consumed prompt also means every item in it was encoded.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if new_token_ids and not self.structured_output_manager.accept_tokens(
                request, new_token_ids
            ):
                logger.error(
                    "Unexpected: grammar rejected tokens %s for request %s. "
                    "Terminating request.",
                    new_token_ids,
                    req_id,
                )
                request.status = RequestStatus.FINISHED_ERROR
                request.resumable = False
                stopped = True

            routed_experts = None
            should_emit_output = bool(
                new_token_ids or pooler_output is not None or stopped
            )
            if self.aux_output_connector is not None and should_emit_output:
                routed_experts = self.aux_output_connector.take_output(
                    request, model_runner_output.aux_output_connector_output
                )
            if should_emit_output:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(
                        self.kv_cache_manager.estimate_cached_tokens(request)
                    )
                    params = request.sampling_params
                    if params is not None and self.vllm_config.watermark_config:
                        # Report the flag after enforcement; the sampler skips
                        # greedy and trace replay rows.
                        watermarking = bool(
                            params.watermarking
                            and params.temperature != 0
                            and params.trace_decode_token_ids is None
                        )

            # Extract sample logprobs before stop handling can replace the
            # sampling parameters for a streaming continuation.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    if (
                        prefill_stats is not None
                        and kv_transfer_params is not None
                        and kv_transfer_params.get("do_remote_prefill")
                    ):
                        # P-side cache hits, so D can report them in
                        # prompt_tokens_details instead of its own (~100%)
                        # hit rate from the KV transfer.
                        kv_transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
                else:
                    continuing_reqs.append(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            if self.return_sampling_mask:
                sampling_masks = model_runner_output.sampling_masks
                if new_token_ids and sampling_masks is not None:
                    new_sampling_mask = sampling_masks.slice_request(
                        req_index, len(new_token_ids)
                    )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
            if should_emit_output:
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_sampling_mask=new_sampling_mask,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        prompt_token_id_logprobs=prompt_token_id_logprobs,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=prefill_stats,
                        spec_decode_metrics=(
                            request.spec_decode_metrics
                            if finish_reason is not None
                            else None
                        ),
                        kv_transfer_params=kv_transfer_params,
                        ec_transfer_params=ec_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                        watermarking=watermarking,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors
                assert prompt_token_id_logprobs is None

        # Remove stopped requests from their queues, then enqueue the ones
        # that continue, so each ends up in exactly one queue.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            self.waiting.remove_requests(stopped_preempted_reqs)
            self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
            self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
            self.deferred_waiting.difference_update(stopped_preempted_reqs)
        for request in continuing_reqs:
            self._enqueue_waiting_request(request)

        request_errors = self.grammar_compile_error_reqs
        self.grammar_compile_error_reqs = {}
        error_req_ids = set(request_errors)
        error_req_ids.update(self.encoder_cache_mismatch_reqs)
        self.encoder_cache_mismatch_reqs.clear()
        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            error_req_ids.update(failed_kv_load_req_ids)
        if self.ec_connector is not None:
            # An encoder input the connector can no longer obtain. Failing is
            # retryable: re-issuing the request re-runs the encode.
            error_req_ids.update(self.ec_connector.take_unavailable_requests())

        if error_req_ids:
            error_reqs = self.finish_requests(
                error_req_ids, RequestStatus.FINISHED_ERROR
            )
            for request in error_reqs:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        error=request_errors.get(request.request_id),
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # EC Connector: update state from worker-side EC connector output.
        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)

        # Worker-side KV connector stats from the model runner output.
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.connector:
            # Scheduler-side KV connector stats collected after connector update.
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )

        # Worker-side EC connector stats from the model runner output.
        ec_connector_stats: ECConnectorStats | None = (
            ec_connector_output.ec_connector_stats if ec_connector_output else None
        )
        if self.ec_connector:
            # Scheduler-side EC connector stats collected after connector update.
            scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
            if (
                scheduler_ec_connector_stats is not None
                and not scheduler_ec_connector_stats.is_empty()
            ):
                ec_connector_stats = (
                    ec_connector_stats.aggregate(scheduler_ec_connector_stats)
                    if ec_connector_stats is not None
                    else scheduler_ec_connector_stats
                )

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats,
                kv_connector_stats,
                cudagraph_stats,
                perf_stats,
                ec_connector_stats=ec_connector_stats,
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        return engine_core_outputs

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        """Whether an encoder input this request needs is still in transit."""
        return (
            self.ec_connector is not None
            and bool(request.mm_features)
            and not self.ec_connector.ensure_cache_available(
                request, num_computed_tokens
            )
        )

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    @staticmethod
    def _holds_kv_blocks(request: Request) -> bool:
        # Whether a request currently has kv blocks allocated.
        # While always the case when status is WAITING_FOR_REMOTE_KVS
        # or WAITING_FOR_STREAMING_REQ, there are such cases where it's
        # WAITING or PREEMPTED.
        return (
            request.num_computed_tokens > 0
            # num_computed_tokens is reset to 0 if kv transfer fails for requests in
            # WAITING_FOR_REMOTE_KVS state, before their allocated blocks are freed.
            or request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.add(request)
        if self._holds_kv_blocks(request):
            self.kv_holding_waiting.add_request(request)
        elif (
            self.connector is not None
            and self.scheduler_config.max_num_inflight_kv_loads
            and self.connector.may_load_async(request)
        ):
            self.async_kv_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _reorder_waiting_by_cached_prefix(self) -> None:
        """Move waiting requests with a cached prefix to the front of the window.

        Reordering is confined to the slots held by plain waiting requests, so a
        request in a blocked status or one already partially computed keeps its
        exact position and nothing is moved past it. That keeps this a
        reordering among peers rather than a change in priority, and leaves the
        queue beyond the window untouched.
        """
        if len(self.waiting) < 2:
            return
        if self.kv_cache_manager.usage < self.cache_aware_threshold:
            return

        head = list(itertools.islice(self.waiting, self.cache_aware_window))
        slots = [
            i
            for i, request in enumerate(head)
            if request.status == RequestStatus.WAITING
            and not request.num_computed_tokens
        ]
        if len(slots) < 2:
            return

        # Deepest cached prefix first, arrival order breaking ties.
        get_num_cached = self.kv_cache_manager.get_num_cached_tokens
        cached = {i: get_num_cached(head[i]) for i in slots}
        order = sorted(slots, key=lambda i: (-cached[i], i))
        if order == slots:
            return

        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        # One pass to drop the whole window, then re-insert in the new order;
        # removing each request individually would be quadratic.
        self.waiting.remove_requests(head)
        for request in reversed(reordered):
            self.waiting.prepend_request(request)

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        """self.waiting or self.async_kv_waiting, whichever head goes first."""
        async_kv = self.async_kv_waiting
        if not take_async_kv or not async_kv:
            return self.waiting
        if not self.waiting:
            return async_kv
        async_head, head = async_kv.peek_request(), self.waiting.peek_request()
        if self.policy == SchedulingPolicy.PRIORITY:
            return async_kv if async_head < head else self.waiting
        return async_kv if async_head.arrival_time < head.arrival_time else self.waiting

    def _admits_inflight_kv_load(self) -> bool:
        """Whether a new async KV load stays within --max-num-inflight-kv-loads."""
        limit = self.scheduler_config.max_num_inflight_kv_loads
        return limit is None or (
            self._kv_fetch_counts[KV_FETCH_IN_PROGRESS]
            + self._kv_fetch_counts[KV_FETCH_COMPLETED_WAITING]
            + len(self._aborted_kv_loads)
            < limit
        )

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        # Drop the finished turn's in-flight work and resume from the
        # materialized frontier.
        safe_frontier = request.num_computed_tokens - request.num_output_placeholders
        assert safe_frontier >= 0
        request.num_computed_tokens = safe_frontier
        request.spec_token_ids = []
        request.drop_stale_output = True
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        num_new_tokens = len(new_token_ids)
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                # num_computed_tokens covers all new tokens but the last one.
                # Keep that true after trimming: resumable requests resume from it.
                if not is_stale:
                    request.num_computed_tokens -= len(new_token_ids) - num_new
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break

        if not is_stale and request.num_output_placeholders > 0:
            # Resolve all returned tokens, including those trimmed at a stop.
            request.num_output_placeholders -= num_new_tokens
            assert request.num_output_placeholders >= 0
        return new_token_ids, stopped

    def _get_encoder_input_updates(
        self,
        scheduled: dict[str, int],
        new_requests: list[NewRequestData],
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> dict[str, dict[int, MultiModalKwargsItem | None]]:
        # Installations (including resume/streaming) replace worker features.
        # SHM descriptors follow the processor cache's separate ACK protocol;
        # EngineCore cannot replay their resolved tensors.
        for new_request in new_requests:
            if not new_request.mm_features:
                continue
            self._pending_encoder_input_ids[new_request.req_id] = {
                i
                for i, feature in enumerate(new_request.mm_features)
                if feature.data is not None and "address" not in feature.data
            }

        updates: dict[str, dict[int, MultiModalKwargsItem | None]] = {}
        for req_id in scheduled:
            request = self.requests[req_id]
            pending = self._pending_encoder_input_ids.get(req_id)
            if pending is None:
                continue
            encoding = scheduled_encoder_inputs.get(req_id, ())
            if not pending and not encoding:
                continue
            for input_id in encoding:
                data = request.mm_features[input_id].data
                if (
                    input_id not in pending
                    and data is not None
                    and "address" not in data
                ):
                    # A running request may rewind without being reinstalled.
                    updates.setdefault(req_id, {})[input_id] = data
                    pending.add(input_id)

            # schedule() advances progress before execution. Exclude in-flight
            # prefill and speculative placeholders to obtain confirmed progress.
            computed = request.num_computed_tokens - max(
                request.num_output_placeholders, request.num_in_flight_tokens
            )
            for input_id in list(pending):
                if input_id in encoding:
                    continue
                position = request.mm_features[input_id].mm_position
                if position.offset + position.length <= computed or (
                    self.is_encoder_decoder and computed > 0
                ):
                    updates.setdefault(req_id, {})[input_id] = None
                    pending.remove(input_id)
        return updates

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self._free_encoder_input(request, input_id)
            elif (
                start_pos + num_tokens
                <= request.num_computed_tokens - request.num_output_placeholders
            ):
                # Processed, stored in the decoder KV cache, and past the
                # placeholder range with no pending rejection that could roll
                # back into it. The drafter only reads ahead of
                # num_computed_tokens, so it cannot reference this input either.
                self._free_encoder_input(request, input_id)

    def _free_encoder_input(self, request: Request, input_id: int) -> None:
        self.encoder_cache_manager.free_encoder_input(request, input_id)
        if self.ec_connector is not None:
            self.ec_connector.update_state_after_free(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
                request, spec_token_ids
            )

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Preserve draft slots; rejection sampling handles grammar violations.
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), (
            len(self.waiting)
            + len(self.kv_holding_waiting)
            + len(self.async_kv_waiting)
        )

    def get_kv_cache_usage(self) -> float:
        """Returns the fraction of the KV cache currently in use (0.0-1.0)."""
        return self.kv_cache_manager.usage

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            if self.connector is not None:
                # Before enqueueing: may_load_async can use what this records.
                self.connector.on_new_request(request)
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.spec_decode_metrics_level != "none":
                request.spec_decode_metrics = RequestSpecDecodeMetrics.new(
                    self.num_spec_tokens
                )
            if self.connector is not None:
                kv_transfer_params = request.kv_transfer_params
                if kv_transfer_params and kv_transfer_params.get("do_remote_prefill"):
                    # Count P/D requests on arrival: connector matching is
                    # skipped while all run slots are taken.
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            List of requests that were aborted. Will not include any that were
            already finished.

        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.kv_holding_waiting.remove_requests(waiting_requests_to_remove)
            self.async_kv_waiting.remove_requests(waiting_requests_to_remove)
            self.deferred_waiting.difference_update(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # A deferred load never started, so it will not report done.
                delay_free_blocks = (
                    self.deferred_loads.pop(request.request_id, None) is None
                    and request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)
            if delay_free_blocks:
                self._aborted_kv_loads.add(request.request_id)

        return valid_requests

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        assert request.is_finished()

        if self.sawtooth_enabled and request.num_in_flight_tokens:
            # Keep worker slots and all KV blocks alive across virtual rounds.
            self._sawtooth_retiring.add(request.request_id)
            return None, None

        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self._set_kv_fetch_stage(request, None)
        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)

        # EC Connector: mirror the KV hook. The contract requires firing
        # before the encoder cache is freed so the connector can inspect
        # per-request state (e.g. which mm_hashes it recorded during
        # save_caches()) and emit ec_transfer_params for the response body.
        ec_xfer_params: dict[str, Any] | None = None
        if self.ec_connector is not None:
            ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
            connector_delay_free_blocks |= ec_delay_free

        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.sawtooth_enabled:
            # The runner processes finished_req_ids before new admissions.
            self._sawtooth_retiring.discard(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        if self.sawtooth_enabled:
            self.sawtooth_request_ledger.forget(request.request_id)
            self._sawtooth_prefill_lens.pop(request.request_id, None)
        self._free_request_blocks(request)
        del self.requests[request.request_id]
        if self.sawtooth_enabled and not self.requests:
            self._sawtooth_prefill_batches = 0
            self._sawtooth_pair_next_budget = None

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        logger.info("setting pause state to %s", pause_state.name)
        self._pause_state = pause_state

    def _request_blocks_can_be_freed(self, request: Request) -> bool:
        # We must defer freeing blocks if an async kv connector may
        # write to them immediately (not ordered with GPU stream).
        return not self.defer_block_free or (
            request.last_sched_seq <= self.processed_step_seq
        )

    def _free_request_blocks(self, request: Request):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        if self._request_blocks_can_be_freed(request):
            self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _free_cow_retained_blocks(
        self, blocks: list[KVCacheBlock], fence_seq: int
    ) -> None:
        """Release CoW copy retentions, deferring their return to the block
        pool while the step that runs the copy may still be in flight.
        """
        if not self.defer_block_free or fence_seq <= self.processed_step_seq:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            return
        self.deferred_frees.append((fence_seq, blocks[::-1]))

    def _drain_deferred_frees(self):
        """Return deferred blocks whose fence step has completed.

        Fences are appended in near-monotonic order (a CoW retention fence
        can lead request-free fences by one step), so stop at the first
        pending one; any satisfied entry behind it is merely freed later.
        """
        while self.deferred_frees:
            fence, _ = self.deferred_frees[0]
            if fence > self.processed_step_seq:
                break
            _, blocks = self.deferred_frees.popleft()
            # Free in reverse order so that the tail blocks are evicted first.
            self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))

    def _drain_deferred_loads(self) -> None:
        """Start deferred async loads whose fence step has completed."""
        for request_id, (fence, num_tokens, queries, hits) in list(
            self.deferred_loads.items()
        ):
            if fence > self.processed_step_seq:
                break
            del self.deferred_loads[request_id]
            assert self.connector is not None
            request = self.requests[request_id]
            self.connector.update_state_after_alloc(
                request, self.kv_cache_manager.get_blocks(request_id), num_tokens
            )
            if self.connector_prefix_cache_stats is not None and queries != 0:
                preempted = request.num_preemptions > 0
                self.connector_prefix_cache_stats.record(
                    num_tokens=queries,
                    num_hits=hits,
                    preempted=preempted,
                    hits_by_source=(
                        self.connector.get_external_cache_hit_sources(request, hits)
                        if hits and not preempted
                        else None
                    ),
                )

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        num_running, num_waiting = self.get_request_counts()
        if self._pause_state == PauseState.PAUSED_NEW:
            # Requests holding KV blocks still drain; queued ones stay queued.
            num_waiting = len(self.kv_holding_waiting)
        num_waiting -= self.num_waiting_for_streaming_input
        return num_waiting + num_running

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        if self.connector is None:
            return False
        # Finished requests waiting on delayed connector cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_running, num_waiting = self.get_request_counts()
        return len(self.requests) > (num_running + num_waiting)

    def has_requests(self) -> bool:
        # Override the interface default to also keep the engine alive while a
        # connector still has pending push work (e.g. push-mode WRITE transfers
        # in flight after all "live" requests have finished). Without this hook
        # the engine would quiesce before the connector can drain completions.
        # TODO: replace with a more general mechanism for connectors to keep
        # the scheduler alive.
        return (
            self.has_unfinished_requests()
            or self.has_finished_requests()
            or (self.connector is not None and self.connector.has_pending_push_work())
            or (
                self.ec_connector is not None
                and self.ec_connector.has_pending_push_work()
            )
        )

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if self.sawtooth_enabled and any(
            request.num_in_flight_tokens for request in self.requests.values()
        ):
            return False
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp, drop_stale_output=True)

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        if reset_successful and self.aux_output_connector is not None:
            self.aux_output_connector.reset()

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
        ec_connector_stats: ECConnectorStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.to_dict() if kv_connector_stats else None
        )
        ec_connector_stats_payload = (
            ec_connector_stats.data if ec_connector_stats else None
        )
        num_running, num_waiting = self.get_request_counts()
        num_deferred = len(self.deferred_waiting)
        return SchedulerStats(
            num_running_reqs=num_running,
            num_waiting_reqs=num_waiting - num_deferred,
            num_skipped_waiting_reqs=num_deferred,
            num_kv_fetch_reqs_by_stage=self._kv_fetch_counts.copy(),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            ec_connector_stats=ec_connector_stats_payload,
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        logger.debug_once("[shutdown] Scheduler: start")
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

        if self.ec_connector is not None:
            self.ec_connector.shutdown()

        logger.debug_once("[shutdown] Scheduler: complete")

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def get_ec_connector(self) -> ECConnectorBase | None:
        return self.ec_connector

    def get_kv_event_publisher_config(self) -> KVEventsConfig | None:
        return self.kv_event_publisher.get_publisher_config()

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        finished_partial_tails: list[tuple[int, int, int]] = []
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None and kv_transfer_config.is_kv_producer:
            finished_partial_tails = (
                self.kv_cache_manager.finalize_partial_tail_offloads(request)
            )

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector, on the processed-token basis (see `allocate_slots`).
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
            request_id=request.request_id,
            num_computed_tokens=request.num_computed_tokens,
        )
        partial_tail_delay = False
        if finished_partial_tails:
            partial_tail_delay = self.connector.register_finished_partial_tail(
                request,
                block_ids,
                finished_partial_tails,
            )

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            delay_free, kv_xfer_params = self.connector.request_finished(
                request, block_ids[0]
            )
        else:
            delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
                request, block_ids
            )
        return delay_free or partial_tail_delay, kv_xfer_params

    def _request_remaining_blocks(self, request: Request) -> int:
        """Blocks `request` still needs to hold its full sequence and be promoted."""
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        num_tokens = full_num_tokens
        if self.num_spec_tokens:
            num_tokens += 1 + self.num_spec_tokens + self.num_lookahead_tokens
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )

    def _set_kv_fetch_stage(self, request: Request, stage: str | None) -> None:
        kv_fetch_stages = self._kv_fetch_stages
        if kv_fetch_stages is not None:
            prev_stage = kv_fetch_stages.pop(request, None)
            if prev_stage is not None:
                self._kv_fetch_counts[prev_stage] -= 1
            if stage is not None:
                kv_fetch_stages[request] = stage
                self._kv_fetch_counts[stage] += 1

    def _inflight_prefill_reserved_blocks(self) -> int:
        """Num blocks in-flight prefills still need to finish (their reservation)."""
        return self._parked_reserved_blocks + sum(
            self._request_remaining_blocks(req) for req in self._inflight_prefills
        )

    def _reserve_parked(self, request: Request) -> None:
        """Cache a parked async KV load's reservation. Set when parked and refreshed
        at promotion, the only points where the load's held blocks change."""
        if self.kv_cache_config.hisparse_host_num_blocks is not None:
            # HiSparse's depends on free host blocks, so it is summed on demand.
            self._inflight_prefills.add(request)
            return
        blocks = self._request_remaining_blocks(request)
        cached = self._parked_reservations.get(request, 0)
        self._parked_reserved_blocks += blocks - cached
        self._parked_reservations[request] = blocks

    def _unreserve_parked(self, request: Request) -> None:
        self._parked_reserved_blocks -= self._parked_reservations.pop(request, 0)

    def _load_restores_replay_window(self, request: Request) -> bool:
        """Whether the KV connector's load for ``request`` restores every DSV41
        SWA bounded-replay group, as a P/D transfer of the request's own blocks
        does; a prefix-cache store holds no window."""
        assert self.connector is not None
        return bool(self.prefix_replay_group_ids) and set(
            self.prefix_replay_group_ids
        ).issubset(self.connector.get_loaded_kv_cache_group_ids(request))

    def _mark_prefix_replay(
        self, request: Request, num_hit_tokens: int, window_loaded: bool
    ) -> int:
        """Record where a prefix hit's replay starts and return the number of
        hit tokens to recompute; the caller rewinds the computed count by it.

        The replayed tokens are the hit's last window (see
        ``Request.replay_start``): the worker rebuilds their sliding-window KV
        and leaves their cached KV alone. A hit whose KV load carries the
        window replays nothing.
        """
        if not self.prefix_replay_tokens:
            return 0
        if window_loaded:
            request.replay_start = 0
            return 0
        num_replay_tokens = min(self.prefix_replay_tokens, num_hit_tokens)
        request.replay_start = num_hit_tokens - num_replay_tokens
        return num_replay_tokens

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        load_failed = request.request_id in self.failed_recving_kv_req_ids
        if load_failed:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
                if self.needs_kv_cache_zeroing:
                    # The failed load left the blocks beyond the valid
                    # prefix unwritten and their zeroing was skipped; zero
                    # them before they are recomputed locally.
                    self.kv_cache_manager.record_blocks_for_zeroing(
                        request.request_id, request.num_computed_tokens
                    )
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                # (Freed blocks are re-recorded for zeroing when
                # reallocated, so the skipped blocks need no handling.)
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

        # DSV41 SWA bounded replay recomputes the tail of a hit loaded without
        # its window, or of a failed load, which may have lost it; the replay
        # covers the last token. Otherwise a full prompt hit re-computes that
        # token so the next one can be sampled.
        num_replay_tokens = self._mark_prefix_replay(
            request,
            request.num_computed_tokens,
            window_loaded=not load_failed
            and self._load_restores_replay_window(request),
        )
        if num_replay_tokens > 0:
            request.num_computed_tokens -= num_replay_tokens
        elif request.num_computed_tokens == request.num_tokens:
            request.num_computed_tokens = request.num_tokens - 1
        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """Returns True if scheduling of this request should proceed, False if
        it should be skipped for this step."""
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # Check whether async loading requests are finished.
            request_id = request.request_id
            if request_id not in self.finished_recving_kv_req_ids:
                logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
                return False
            # Promote request to waiting or preempted.
            self._update_waiting_for_remote_kv(request)
            self._reserve_parked(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING

        elif request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            # Check whether grammar compilation has finished.
            struct_output_req = request.structured_output_request
            if not struct_output_req or struct_output_req.grammar is None:
                return False
            if isinstance(struct_output_req.grammar, Exception):
                self.grammar_compile_error_reqs[request.request_id] = RequestError(
                    code="validation_error",
                    message=f"Invalid structured outputs: {struct_output_req.grammar}",
                )
                return False
            # Grammar is ready, promote to waiting state.
            request.status = RequestStatus.WAITING

        elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # Streaming input request waiting for more input.
            assert not request.streaming_queue
            return False

        return True

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """
        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
                self._aborted_kv_loads.discard(req_id)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.

        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # One block-id list per KV cache group; single-group layouts are
            # enforced by _handle_invalid_blocks.
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Fail closed for layouts whose block IDs are not globally unique."""
        affected_req_ids: set[str] = set()
        for req_id in failed_req_ids:
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                affected_req_ids.add(req_id)
                if self.recompute_kv_load_failures:
                    request.num_computed_tokens = 0
                    self.failed_recving_kv_req_ids.add(req_id)
        return set() if self.recompute_kv_load_failures else affected_req_ids

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.

        """
        if len(self.kv_cache_config.kv_cache_groups) > 1:
            # Block IDs are only unique within a group, so a flat set of
            # invalid block IDs cannot be mapped back to requests.
            raise RuntimeError(
                "A KV connector reported block-level load failures "
                "(invalid_block_ids) which is not supported for models "
                "with multiple KV cache groups. "
                "Connectors must report failed requests via "
                "KVConnectorTransferResults.failed_recving instead."
            )

        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.kv_holding_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
