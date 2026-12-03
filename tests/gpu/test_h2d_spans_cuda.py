"""Actual pinned CPU and RTX slot bytes for one DMA serving three logical blocks."""
import importlib.util
import unittest

CUDA=False
if importlib.util.find_spec("torch"):
    import torch
    CUDA=torch.cuda.is_available()

@unittest.skipUnless(CUDA,"requires CUDA")
class CudaH2DSpans(unittest.TestCase):
    def test_one_dma_three_logical_versions_and_exact_bytes(self):
        from proj21_core.tiers import IoStatus
        from proj21_hf.layer_slots import LayerSlotBackend
        from proj21_storage.cpu_pool import HostArena
        n=65536
        arena=HostArena(3*n,"pinned")
        self.assertTrue(arena.pinned)
        generator=torch.Generator().manual_seed(271828)
        arena.tensor.copy_(torch.randint(0,256,(3*n,),generator=generator,dtype=torch.uint8))
        gpu=LayerSlotBackend(6*n,device="cuda",slots=2,asynchronous=True,coalesce_h2d=True)
        with gpu.using(0):
            targets=[gpu.reserve(n) for _ in range(3)]
            ops=[gpu.submit_write(targets[i],arena.view(i*n,n)) for i in range(3)]
        self.assertEqual(gpu.counters()["copies_h2d"],1)
        self.assertEqual(gpu.counters()["logical_h2d"],3)
        self.assertFalse(gpu.cancel(ops[1]))
        gpu.wait(ops[1])
        done=gpu.poll_completions()
        self.assertEqual([c.op_id for c in done],ops)
        self.assertTrue(all(c.status is IoStatus.DONE and c.nbytes==n for c in done))
        for i,res in enumerate(targets):
            self.assertTrue(torch.equal(gpu.tensor(res).cpu(),arena.tensor_view(i*n,n)))
            gpu.release(res)
        self.assertEqual(gpu.usage().allocated_bytes,0)
