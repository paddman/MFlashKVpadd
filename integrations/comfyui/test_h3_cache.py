import importlib.util
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "resident_cache", ROOT / "MFlashKV_H3_ROCm/resident_cache.py"
)
rc = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rc
spec.loader.exec_module(rc)


class Model:
    def __init__(self, label):
        self.label = label

    def clone(self):
        return Model(self.label)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "model.safetensors"
        self.path.write_bytes(b"test" * 8)
        self.calls = 0
        self.avail = 100000
        self.pool = rc.ResidentPool(1000, 500, lambda: self.avail)

    def key(self, kind="UNET", opts=()):
        return rc.ModelKey.build(kind, [self.path], opts)

    def load(self):
        self.calls += 1
        return Model(self.calls)

    def read(self, key=None, size=64):
        return self.pool.get(key or self.key(), self.load, lambda value: size, Model.clone)

    def test_reuse_across_workflows(self):
        a = self.read()
        b = self.read()
        self.assertIsNot(a, b)
        self.assertEqual(a.label, b.label)
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.pool.stats()["hits"], 1)
        self.assertEqual(self.pool.stats()["logical_weight_bytes"], 64)

    def test_different_model_and_quantization_get_distinct_entry(self):
        self.read()
        self.read(self.key("CLIP"))
        self.read(self.key("UNET", ("fp8",)))
        self.assertEqual(self.calls, 3)

    def test_invalidate_replaced_file_without_silent_old_eviction(self):
        self.read()
        self.path.write_bytes(b"new model contents")
        self.read()
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.pool.stats()["entries"], 2)

    def test_refuse_before_io_if_budget(self):
        p = rc.ResidentPool(10, 1, lambda: self.avail)
        with self.assertRaises(MemoryError):
            p.get(self.key(), self.load, lambda v: 64, Model.clone)
        self.assertEqual(self.calls, 0)

    def test_refuse_before_io_if_headroom(self):
        self.avail = 550
        with self.assertRaises(MemoryError):
            self.read()
        self.assertEqual(self.calls, 0)

    def test_failed_size_does_not_poison(self):
        with self.assertRaises(MemoryError):
            self.read(size=2000)
        self.assertEqual(self.pool.stats()["entries"], 0)
        self.read()
        self.assertEqual(self.calls, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
