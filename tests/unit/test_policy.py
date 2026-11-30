import random
import unittest

from proj21_core.policy import POLICIES, ARCPolicy, LFUPolicy, LRUPolicy, make_policy


class CommonContract(unittest.TestCase):
    def test_random_operations_keep_the_contract(self):
        for name in POLICIES:
            for capacity in (0, 1, 3, 8):
                with self.subTest(policy=name, capacity=capacity):
                    rng = random.Random(capacity)
                    policy = make_policy(name, capacity)
                    model: set[int] = set()
                    for _ in range(3000):
                        key = rng.randrange(20)
                        if key in model and rng.random() < 0.3:
                            policy.remove(key)
                            model.discard(key)
                        elif key in model:
                            policy.touch(key)
                        else:
                            evicted = policy.insert(key)
                            model.add(key)
                            for victim in evicted:
                                self.assertIn(victim, model)
                                model.discard(victim)
                            self.assertEqual(len(evicted), len(set(evicted)))
                        self.assertEqual(set(policy.keys()), model)
                        self.assertEqual(len(policy), len(model))
                        self.assertLessEqual(len(policy), capacity)
                        for k in model:
                            self.assertIn(k, policy)

    def test_errors_and_zero_capacity(self):
        for name in POLICIES:
            with self.subTest(policy=name):
                self.assertEqual(make_policy(name, 0).insert("a"), ["a"])
                policy = make_policy(name, 2)
                policy.insert("a")
                with self.assertRaises(ValueError):
                    policy.insert("a")
                with self.assertRaises(KeyError):
                    policy.touch("missing")
                with self.assertRaises(KeyError):
                    policy.remove("missing")
                with self.assertRaises(ValueError):
                    make_policy(name, -1)
        with self.assertRaises(ValueError):
            make_policy("mru", 4)
        with self.assertRaises(ValueError):
            LRUPolicy(True)


class LRUOrder(unittest.TestCase):
    def test_evicts_least_recent_and_touch_refreshes(self):
        policy = LRUPolicy(2)
        policy.insert("a")
        policy.insert("b")
        policy.touch("a")
        self.assertEqual(policy.insert("c"), ["b"])
        self.assertEqual(policy.insert("d"), ["a"])

    def test_remove_is_not_an_eviction(self):
        policy = LRUPolicy(2)
        policy.insert("a")
        policy.insert("b")
        policy.remove("a")
        self.assertEqual(policy.insert("c"), [])


class LFUOrder(unittest.TestCase):
    def test_lowest_count_then_least_recent(self):
        policy = LFUPolicy(3)
        for key in "abc":
            policy.insert(key)
        policy.touch("a")
        policy.touch("a")
        policy.touch("b")
        self.assertEqual(policy.count("a"), 3)
        self.assertEqual(policy.insert("d"), ["c"])
        # b (count 2) is older than d (count 1) but d has the lower count.
        self.assertEqual(policy.insert("e"), ["d"])
        policy.touch("e")  # e: 2, ties with b; b is less recent
        self.assertEqual(policy.insert("f"), ["b"])

    def test_counts_reset_after_leaving(self):
        policy = LFUPolicy(2)
        policy.insert("a")
        policy.touch("a")
        policy.remove("a")
        policy.insert("a")
        self.assertEqual(policy.count("a"), 1)


class ARCBehaviour(unittest.TestCase):
    def test_hit_moves_to_t2_and_survives_a_scan(self):
        policy = ARCPolicy(4)
        policy.insert("hot")
        policy.touch("hot")
        self.assertIn("hot", policy.t2)
        for i in range(20):
            policy.insert(f"scan{i}")
        self.assertIn("hot", policy)
        lru = LRUPolicy(4)
        lru.insert("hot")
        lru.touch("hot")
        for i in range(20):
            lru.insert(f"scan{i}")
        self.assertNotIn("hot", lru)

    def test_ghost_hit_in_b1_grows_t1_target(self):
        policy = ARCPolicy(2)
        policy.insert("a")
        policy.insert("b")
        policy.touch("b")          # b -> T2
        policy.insert("c")         # evicts a from T1 into B1
        self.assertIn("a", policy.b1)
        before = policy.p
        policy.insert("a")         # ghost hit: p grows, a enters T2
        self.assertGreater(policy.p, before)
        self.assertIn("a", policy.t2)

    def test_lists_stay_within_bounds(self):
        rng = random.Random(7)
        policy = ARCPolicy(5)
        for _ in range(5000):
            key = rng.randrange(30)
            if key in policy:
                if rng.random() < 0.2:
                    policy.remove(key)
                else:
                    policy.touch(key)
            else:
                policy.insert(key)
            lists = [set(policy.t1), set(policy.t2), set(policy.b1), set(policy.b2)]
            self.assertEqual(sum(map(len, lists)), len(set().union(*lists)))
            self.assertLessEqual(len(policy.t1) + len(policy.t2), 5)
            self.assertLessEqual(sum(map(len, lists)), 10)
            self.assertTrue(0 <= policy.p <= 5)


if __name__ == "__main__":
    unittest.main()
