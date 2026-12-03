"""Assert that the multi-block CUDA gather allocates only its final K and V."""
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from proj21_hf.single_gather import gather_kv


@unittest.skipUnless(HAS_TORCH and torch.cuda.is_available(), "needs CUDA")
class SingleGatherCuda(unittest.TestCase):
    def test_cuda_bytes_and_owned_output(self):
        with torch.inference_mode():
            parts = [torch.randn(1024, 2, 1, 8, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
            for part in parts:
                part[-1].fill_(-7)
            # Exercise dispatch before recording the allocator peak.
            del_warm = gather_kv(parts[:1])
            del del_warm
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            keys, values = gather_kv(parts)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            expected = sum(x.numel() * x.element_size() for x in parts)
            self.assertGreaterEqual(peak, expected)
            self.assertLessEqual(peak, expected + (1 << 20))
            rows = torch.cat(parts)
            for part in parts:
                part.zero_()
            for component, found in enumerate((keys, values)):
                self.assertTrue(found.is_contiguous())
                self.assertTrue(torch.equal(found, rows[:, component].permute(1, 2, 0, 3)))
