"""Show why public free-block metadata cannot certify a safe refresh in 0.32.0.

Uses the installed BlockPool, no GPU. Real scheduler binding and token matches
are observed independently by proj21_vllm.connector in the engine trials.
"""

from dataclasses import fields
from importlib.metadata import version
import json
from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock


def trial(watched):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    (block,) = pool.get_new_blocks(1)
    req = SimpleNamespace(block_hashes=[b"same-prefix"])

    def publish():
        pool.cache_full_blocks(req, [block], 0, 1, 16, 0)

    def observe():
        return dict(
            block_id=block.block_id,
            hash=block.block_hash.hex(),
            ref_cnt=block.ref_cnt,
            is_null=block.is_null,
            group_map=pool.get_cached_block(b"same-prefix", [0]) == [block],
            queue=[b.block_id for b in pool.free_block_queue.get_all_free_blocks()],
        )

    publish()
    callbacks = []
    if watched:
        pool.unpin_blocks([block], lambda b: callbacks.append(b.block_id))
    else:
        pool.free_blocks([block])
    before = observe()
    assert pool.get_new_blocks(1)[0] is block
    publish()  # Reassign the identical prefix to the same physical block in a new lifetime.
    pool.free_blocks([block])
    return dict(before=before, after_reallocation=observe(), callbacks=callbacks)


if __name__ == "__main__":
    plain, watched = trial(False), trial(True)
    assert plain["before"] == watched["before"] == watched["after_reallocation"]
    assert plain["callbacks"] == [] and watched["callbacks"] == [1]
    names = [f.name for f in fields(KVCacheBlock)]
    assert "generation" not in names
    print(
        json.dumps(
            dict(
                vllm=version("vllm"), plain=plain, watched=watched, fields=names, custom_gpu_retention=False
            ),
            indent=2,
        )
    )
