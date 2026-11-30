"""Physical storage owned by proj21: CPU page pool, staging buffers, SSD extents.

Ownership follows docs/ARCHITECTURE.md section 3: SSD extents and the CPU page
and staging pools are allocated and released only through this package. The
core migration transaction decides when space may be reclaimed and then
calls ``free`` here. torch is imported only inside functions, so the package
imports and its allocator tests run on any machine without a GPU.

``proj21_storage.memory`` (the in-memory ``TierBackend``) is not imported here
because it builds on ``proj21_core.tiers``; import it explicitly.
"""

from .cpu_pool import CpuPagePool, HostArena, StagingLease, StagingPool
from .errors import InvalidFreeError, InvariantError, ShortIOError, StaleAllocationError, StorageError
from .extent import Extent, ExtentAllocator
from .size_class import LARGE, PageHandle, SizeClassAllocator
from .ssd_file import FaultPlan, SsdExtentStore, SsdFile

__all__ = [
    "CpuPagePool",
    "Extent",
    "ExtentAllocator",
    "FaultPlan",
    "HostArena",
    "InvalidFreeError",
    "InvariantError",
    "LARGE",
    "PageHandle",
    "ShortIOError",
    "SizeClassAllocator",
    "SsdExtentStore",
    "SsdFile",
    "StaleAllocationError",
    "StagingLease",
    "StagingPool",
    "StorageError",
]
