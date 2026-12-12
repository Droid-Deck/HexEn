"""Weight-free checks for the Hexagon attention probes."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrprobe import numerics as n
from scripts.profile_npu_attention import emit, load_graph, prefix, probes, reference, save


class AttentionTests(unittest.TestCase):
    def test_quantizer_keeps_matmul_and_stock_graph(self):
        def op(name, kind, inputs, output):
            return dict(name=name, type=kind, inputs=inputs, outputs=[output],
                        params=[dict(name="beta", value=1.0)] if kind == "Softmax" else [])
        for target, block, bits in (("b384", "b11", 8), ("a512", "b31", 16)):
            nodes = [op("b00_score", "MatMul", [0, 1], 2),
                     op("b00_bias", "ElementWiseAdd", [2, 3], 4),
                     op("b00_pr", "Softmax", [4], 5),
                     op("b00_value", "MatMul", [5, 6], 7),
                     op(block + "_sc", "MatMul", [7, 8], 9),
                     op(block + "_pr", "Softmax", [9], 10),
                     op(block + "_at", "MatMul", [10, 11], 12)]
            ts = [[str(i), "0", str(bits), "0", "0.1", "12", "4", "1", "1", "64", "64", "-"]
                  for i in range(13)]
            prefixes, kernels, _ = probes(nodes, ts, target)
            core = kernels["global_narrow_core"]
            self.assertEqual([o["type"] for o in core], ["MatMul", "Softmax", "MatMul"])
            self.assertEqual(core[0], prefixes["narrow_logits"][-1])
            self.assertEqual(core[1]["inputs"], core[0]["outputs"])
            t = ts[core[1]["inputs"][0]]
            self.assertAlmostEqual(int(t[5]) * float(t[4]), 3)
            self.assertEqual(nodes[4]["outputs"], [9])
            self.assertEqual(nodes[5]["inputs"], [9])
            self.assertEqual(ts[9][4:6], ["0.1", "12"])

    def test_window_order(self):
        from nrprobe.blocks import physical_order
        logits = np.random.default_rng(111).uniform(-8, 8, (15, 64))
        order = physical_order()
        weights = n.exp_weight(logits[:, order])
        expected = n.publish(n.h(weights * n.h(1 / n.sum64(weights))[:, None]))
        np.testing.assert_array_equal(reference(logits, False)[:, order], expected)

    def test_global_padding_and_saturation(self):
        for size in (32, 64, 128):
            x = np.zeros((3, size), np.float32)
            exp0 = n.exp_weight(0, True)
            denom = n.h(size * exp0)
            expected = n.publish(exp0) * n.h(1 / denom)
            np.testing.assert_array_equal(reference(x, True), np.full_like(x, expected))
            x[:, 0] = 9
            x[:, 1] = -9
            np.testing.assert_array_equal(reference(x, True), reference(x * 2, True))

    def test_prefix_and_kernel_boundaries(self):
        def op(name, inputs, output):
            return dict(name=name, inputs=inputs, outputs=[output])
        ops = [op("start", [0], 1), op("unused", [0], 2),
               op("bias", [1, 3], 4), op("norm", [4], 5)]
        ts = [[str(i), role, "8", "0", "0.1", "12", "4", "1", "1", "1", "64", "-"]
              for i, role in enumerate("100302")]
        ts[3][-1] = "bias.raw"
        self.assertEqual(prefix(ops, 4), [ops[0], ops[2]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "axis_scales.json", {})
            self.assertEqual(emit(root, root / "cut", ops[2:], ts), 1)
            nodes, live = load_graph(root / "cut")
            self.assertEqual([x[1] for x in live], list("1302"))
            self.assertEqual(live[1][-1], "../bias.raw")
            self.assertEqual(nodes[0]["inputs"], [0, 1])
            self.assertEqual(nodes[1]["inputs"], [2])
            self.assertEqual(ts[1][1], "0")
            self.assertEqual(ops[2]["inputs"], [1, 3])
