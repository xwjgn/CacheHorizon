"""Inputs of the P1 discrete-event simulation: hardware, SLO, requests.

Every hardware number is a stated assumption until P0 microbenchmarks on the
rented GPU server replace it (DEVELOPMENT.md section 6.2: simulated bandwidth
and service times must name their source or be marked as assumptions).
``HardwareProfile.SOURCES`` records that label per field and is written into
each result manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any

__all__ = ["GiB", "HardwareProfile", "SloSpec", "SimRequest"]

GiB = 1 << 30


@dataclass(frozen=True)
class HardwareProfile:
    """One GPU server: SSD, PCIe H2D link, host staging memory and the GPU."""

    kv_bytes_per_token: int = 147456
    block_tokens: int = 16
    # SSD (host side). Reads land in host staging memory.
    ssd_read_bytes_per_s: float = 3.0e9
    ssd_write_bytes_per_s: float = 2.0e9
    ssd_op_latency_s: float = 100e-6
    # Host to GPU copies of KV (pinned memory).
    h2d_bytes_per_s: float = 20e9
    h2d_op_latency_s: float = 20e-6
    # Largest transfer one I/O operation carries, in blocks.
    chunk_blocks: int = 16
    # Host memory holding SSD reads until their H2D copy finishes.
    staging_bytes: int = 8 * GiB
    # Hard mechanism limit, the same for every scheduler: prefetched data of
    # requests not yet dispatched may hold at most this share of staging, so
    # demand reads of dispatched requests can always make progress.
    prefetch_staging_fraction: float = 0.5
    # SSD write-back (blocks demoted from CPU to SSD). Hard limit, the same for
    # every scheduler: once the pending write backlog reaches this size, writes
    # go first. Below it the scheduler's write policy decides (default: reads
    # first, the first P1 round's rule).
    writeback_buffer_bytes: int = 4 * GiB
    # GPU iteration model (vLLM-style continuous batching, chunked prefill):
    # time = step_base + prefill_tokens / prefill_rate + decode_context * cost.
    prefill_tokens_per_s: float = 10000.0
    step_base_s: float = 0.010
    decode_ctx_s_per_token: float = 1.6e-7
    max_batched_tokens: int = 2048
    max_running: int = 64
    # GPU KV space for dispatched requests, in tokens: gates dispatch and each
    # iteration's new tokens (recompute preemption when full; see sim.engine).
    kv_capacity_tokens: int = 80000

    SOURCES = {
        "kv_bytes_per_token": "derived: Qwen3-4B-Instruct-2507 BF16, 2x36 layers x 8 KV heads x 128 x 2 B (EXECUTION_PLAN 4)",
        "block_tokens": "trace: 16-token hash blocks",
        "ssd_read_bytes_per_s": "assumption: PCIe Gen4 NVMe, large reads, below spec sheet; calibrate in P0",
        "ssd_write_bytes_per_s": "assumption; calibrate in P0",
        "ssd_op_latency_s": "assumption",
        "h2d_bytes_per_s": "assumption: pinned H2D on PCIe Gen4 x16; calibrate in P0",
        "h2d_op_latency_s": "assumption",
        "chunk_blocks": "design choice: 36 MiB per I/O operation at 2.25 MiB blocks",
        "staging_bytes": "assumption: 8 GiB of a 128 GiB host (research plan 4)",
        "prefetch_staging_fraction": "design choice (mechanism, same for all schedulers)",
        "writeback_buffer_bytes": "design choice (mechanism, same for all schedulers)",
        "prefill_tokens_per_s": "assumption: 4B model, about 80 TFLOPS effective on a 24 GB card; calibrate in P0",
        "step_base_s": "assumption: weight read per iteration, about 8 GB at about 0.9 TB/s",
        "decode_ctx_s_per_token": "derived from assumptions: 147456 B per token at about 0.9 TB/s",
        "max_batched_tokens": "assumption: vLLM chunked-prefill token budget",
        "max_running": "assumption: vLLM max_num_seqs",
        "kv_capacity_tokens": "derived from assumptions: about 11 GiB KV budget / 144 KiB (EXECUTION_PLAN 4)",
    }

    INT_FIELDS = frozenset({
        "kv_bytes_per_token", "block_tokens", "chunk_blocks", "staging_bytes",
        "writeback_buffer_bytes", "max_batched_tokens", "max_running", "kv_capacity_tokens",
    })

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"HardwareProfile.{f.name} must be a positive number")
            if f.name in self.INT_FIELDS and not isinstance(value, int):
                raise ValueError(f"HardwareProfile.{f.name} must be an int")
        if self.prefetch_staging_fraction > 1:
            raise ValueError("prefetch_staging_fraction must be in (0, 1]")
        if self.chunk_blocks * self.block_bytes > self.staging_bytes * self.prefetch_staging_fraction:
            raise ValueError("one chunk must fit in the prefetch share of staging")

    def with_overrides(self, **changes: float) -> "HardwareProfile":
        """A copy with some fields changed, as read from TOML.

        TOML writes large sizes as floats (``8e9``); integral floats are
        accepted for integer fields, anything else is rejected.
        """
        values: dict[str, Any] = {}
        for name, value in changes.items():
            if name in self.INT_FIELDS and isinstance(value, float):
                if not value.is_integer():
                    raise ValueError(f"HardwareProfile.{name} must be an integer, got {value}")
                value = int(value)
            values[name] = value
        return replace(self, **values)

    @property
    def block_bytes(self) -> int:
        return self.kv_bytes_per_token * self.block_tokens

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SloSpec:
    """Per-request service objectives (assumptions fixed before testing).

    The TTFT target grows with the prompt: ``ttft_base_s + ttft_per_token_s *
    input_tokens``; a request meets its SLO when its TTFT is within that
    target and its mean time per output token is within ``tpot_s``.
    """

    ttft_base_s: float = 1.0
    ttft_per_token_s: float = 3.0e-4
    tpot_s: float = 0.25

    def ttft_target(self, input_tokens: int) -> float:
        return self.ttft_base_s + self.ttft_per_token_s * input_tokens

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SimRequest:
    """One request of the simulated workload.

    ``segments`` lists the reused prefix as runs ``(tier, blocks)`` in prefix
    order, tier 0/1/2 = GPU/CPU/SSD, taken from a fixed-placement logical
    replay. ``output_tokens`` sets how long the request decodes; it is ground
    truth for the simulator and never reaches a scheduler.
    ``ssd_write_blocks`` is how many blocks the replay demoted into the SSD
    tier when this request's blocks were admitted (write-back traffic).
    """

    rid: int
    arrival: float
    input_tokens: int
    output_tokens: int
    segments: tuple[tuple[int, int], ...] = ()
    ssd_write_blocks: int = 0
    category: str = ""

    def __post_init__(self) -> None:
        if self.input_tokens <= 0 or self.output_tokens < 0 or self.ssd_write_blocks < 0:
            raise ValueError("input_tokens > 0, output_tokens >= 0, ssd_write_blocks >= 0 required")
        for tier, blocks in self.segments:
            if tier not in (0, 1, 2) or blocks <= 0:
                raise ValueError("segments are (tier in 0..2, blocks > 0) runs")

    def reused_blocks(self) -> int:
        return sum(blocks for _, blocks in self.segments)
