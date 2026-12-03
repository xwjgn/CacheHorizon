"""Read-only diagnostic on pinned vLLM 0.32's private deferred-save map.

This probe compares what a public candidate screen sees with live upstream
fences. It never changes references, queue position, transfer state or policy.
"""

import json
import logging

from proj21_vllm.connector import HorizonOffloadingConnector


class RetentionFenceProbe(HorizonOffloadingConnector):
    def bind_gpu_block_pool(self, gpu_block_pool):
        super().bind_gpu_block_pool(gpu_block_pool)
        self._observed_pool = gpu_block_pool
        self._reported = set()

    def _inspect(self):
        pool = self._observed_pool
        fences = self.scheduler._block_id_to_pending_jobs
        if not fences or len(self._reported) >= 64:
            return
        free_ids = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
        for block_id, jobs in fences.items():
            block = pool.blocks[block_id]
            if block.ref_cnt or block.is_null or not block.block_hash or block_id not in free_ids:
                continue
            if not pool.cached_block_hash_to_block.contain(block.block_hash, block_id):
                continue
            key = (block_id, tuple(sorted(jobs)))
            if key not in self._reported:
                self._reported.add(key)
                logging.getLogger("vllm.cachehorizon").info(
                    "CH_DEFERRED %s",
                    json.dumps(
                        dict(
                            block_id=block_id,
                            ref_cnt=block.ref_cnt,
                            hash=block.block_hash.hex(),
                            mapped=True,
                            in_free_queue=True,
                            pending_job_ids=list(key[1]),
                        )
                    ),
                )

    def build_connector_meta(self, scheduler_output):
        self._inspect()
        return super().build_connector_meta(scheduler_output)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self._inspect()
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_connector_output(self, connector_output):
        # Check before upstream consumes finished DMA jobs and drops the fence.
        self._inspect()
        return super().update_connector_output(connector_output)
