"""vLLM 0.32 offload connector with an opt-in read-only scheduler trace.

The parent implements GPU/CPU movement. Binding the pool allows observation
of the local match before an external fetch without touching references or
changing reclamation order. GPU prefix retention remains vLLM's own policy.
"""

import json
import logging
import time

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector


logger = logging.getLogger("vllm.cachehorizon")


class HorizonOffloadingConnector(OffloadingConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        options = vllm_config.kv_transfer_config.kv_connector_extra_config
        if options.get("gpu_retention", False):
            raise ValueError(
                "GPU retention unavailable: block reuse watchers and generations cannot be certified"
            )
        super().__init__(vllm_config, role, kv_cache_config)
        self._trace = options.get("trace_scheduler", False)
        self._last_match = None

    def bind_gpu_block_pool(self, gpu_block_pool):
        super().bind_gpu_block_pool(gpu_block_pool)
        if self._trace:
            logger.info(
                "CH_POOL %s",
                json.dumps(
                    dict(
                        blocks=len(gpu_block_pool.blocks),
                        free=gpu_block_pool.get_num_free_blocks(),
                        custom_retention=False,
                    )
                ),
            )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        demand = time.monotonic_ns() if self._trace else None
        matched, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if self._trace:
            sample = (request.request_id, num_computed_tokens, matched, asynchronous)
            if sample != self._last_match:
                logger.info(
                    "CH_MATCH %s",
                    json.dumps(
                        dict(
                            request=request.request_id,
                            local=num_computed_tokens,
                            external=matched,
                            asynchronous=asynchronous,
                            demand_ns=demand,
                            lookup_done_ns=time.monotonic_ns(),
                        )
                    ),
                )
                self._last_match = sample
        return matched, asynchronous

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        if self._trace:
            for request_id in connector_output.finished_recving or ():
                logger.info(
                    "CH_READY %s", json.dumps(dict(request=request_id, observed_ns=time.monotonic_ns()))
                )
