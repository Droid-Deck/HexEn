"""Weight-free FFN scheduling, precision and lifetime checks."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from scripts import npu_ffn as ffn
from scripts import tune_npu_strips as tune


def fixture(project=False):
    nodes, ts = [], []
    full = (1, 24, 16, 32)

    def tensor(name, kind, dims=full):
        ts.append([name, kind, "16", "0", "0.25", "13", str(len(dims)), *map(str, dims), "-"])
        return len(ts) - 1

    def op(name, kind, inputs, params=None, dims=full):
        tid = tensor(name, "0", dims)
        nodes.append(dict(name=name, type=kind, inputs=inputs, params=params or [], outputs=[tid]))
        return tid

    low = tensor("low", "1", (1, 12, 8, 32))
    high = tensor("high", "1")
    resize = [dict(name=k, value=False) for k in ("align_corners", "half_pixel_centers")]
    up = op("m70_up", "ResizeNearestNeighbor", [low], resize)
    x = op("m70_madd", "ElementWiseAdd", [high, up])
    skip = op("b70_fskip", "ElementWiseMultiply", [x, tensor("gain", "3", (1, 1, 1, 32))])

    def projection(name, x, cin, cout):
        w = tensor(name + "_w", "3", (1, 1, cin, cout))
        b = tensor(name + "_b", "3", (cout,))
        params = [dict(name="stride", values=[1, 1]), dict(name="group", value=1),
                  dict(name="pad_amount", values=[0]*4)]
        return op(name, "Conv2d", [x, w, b], params, (*full[:3], cout))

    expanded = (*full[:3], 128)
    x = projection("b70_w1", x, 32, 128)
    sig = op("b70_act_sig", "Sigmoid", [x], dims=expanded)
    x = op("b70_act_sw", "ElementWiseMultiply", [x, sig], dims=expanded)
    y = projection("b70_w2", x, 128, 32)
    y = op("b70_fadd", "ElementWiseAdd", [y, skip])
    ends = [y]
    if project:
        sk = projection("b70_skhd_c", y, 32, 4)
        q, k, v = [projection("b70_" + branch + "_c", y, 32, 32) for branch in "qkv"]
        norm = [dict(name="axis", value=3), dict(name="epsilon", value=1e-6)]
        ends = [sk, v, op("b70_qn0", "L2Norm", [q], norm), op("b70_kn0", "L2Norm", [k], norm)]
    for i in ends:
        op("out_" + str(i), "Convert", [i], dims=ffn.shape(ts[i]))
        ts[-1][1] = "2"
    return nodes, ts


class TestFFN(unittest.TestCase):
    def test_project_before_join(self):
        original = fixture(project=True)
        n, t = deepcopy(original)
        policy = dict(tiles={"b70": 16}, merge=True, project=True)
        ffn.transform(n, t, policy)
        ffn.verify(*original, n, t, policy)
        joins = [op for op in n if op["type"] == "Concat"]
        self.assertEqual([op["name"] for op in joins], ["b70_skhd_c", "b70_v_c", "b70_qn0", "b70_kn0"])
        self.assertEqual(ffn.liveness(n, t, "b70")["bands"]["b70"]["join_bytes"],
                         24 * 16 * (4 + 3*32) * 2)
        joins[-1]["inputs"].reverse()
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            ffn.verify(*original, n, t, policy)
        n, t = deepcopy(original)
        next(op for op in n if op["name"] == "b70_kn0")["params"][0]["value"] = 1
        with self.assertRaisesRegex(ValueError, "normalization"):
            ffn.transform(n, t, policy)

    def test_shared_conversion_preserves_both_encodings(self):
        t = [[name, kind, bits, "0", "0.25", "13", "4", "1", "8", "8", "32", "-"]
             for name, kind, bits in [("src", "1", "16"), ("b03_xsk", "0", "8"), ("b03_xin", "0", "8")]]
        n = [dict(name=t[i][0], type="Convert", inputs=[0], outputs=[i], params=[]) for i in (1, 2)]
        n.append(dict(name="consumer", type="ElementWiseAdd", inputs=[1, 2], outputs=[], params=[]))
        original = deepcopy((n, t))
        policy = {"share_convert": True}
        ffn.transform(n, t, policy)
        ffn.verify(*original, n, t, policy)
        self.assertEqual(n[-1]["inputs"], [1, 1])
        original[1][2][5] = "11"
        with self.assertRaisesRegex(ValueError, "differently encoded"):
            ffn.transform(*original, policy)

    def test_stage_only_local_presets_and_preserve_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, home = Path(tmp) / "source", Path(tmp) / "trial"
            bundle.mkdir()
            home.mkdir()
            manifest = dict(graphs=[dict(name="a", weights_file="w"), dict(name="b")],
                            presets=[dict(id="single", pass1="a", is_2x=False),
                                     dict(id="double", pass1="a", pass2="a", is_2x=True),
                                     dict(id="mixed", pass1="a", pass2="b", is_2x=True)])
            tune.save(bundle / "unified_manifest.json", manifest)
            row = dict(exact=True, rejected=[], nodes=777)
            report = dict(timing_pick="trial", graph="a", complete=True, trials={"trial": row})
            self.assertEqual(tune.stage_winner(bundle, home, report), "single")
            result = tune.read(home / "unified_manifest.json")
            self.assertEqual(result["presets"], manifest["presets"][:2])
            # Windows runners may spell the temp directory with its short (8.3) name.
            self.assertEqual((home / result["graphs"][0]["weights_file"]).resolve(), (bundle / "w").resolve())
            self.assertEqual(tune.read(bundle / "unified_manifest.json"), manifest)
            row["nodes"] += 1
            with self.assertRaises(ValueError):
                tune.stage_winner(bundle, home, report)
            row["exact"] = False
            with self.assertRaises(ValueError):
                tune.stage_winner(bundle, home, report)

    def test_merge_and_residual_with_tail(self):
        for merge in (False, True):
            original = fixture()
            n, t = deepcopy(original)
            policy = dict(tiles={"b70": 16}, merge=merge)
            ffn.transform(n, t, policy)
            ffn.verify(*original, n, t, policy)
            self.assertEqual([ffn.shape(t[i])[1] for i in n[-2]["inputs"]], [16, 8])
            self.assertLess(ffn.liveness(n, t, "b70")["peak"]["graph"]["bytes"],
                            ffn.liveness(*original, "b70")["peak"]["graph"]["bytes"])
            if merge:
                self.assertEqual(n[0]["params"][0]["values"][3:5], [0, 8])
                bands = ffn.liveness(n, t, "b70")["bands"]["b70"]
                self.assertEqual(bands["count"], 2)
                self.assertEqual(bands["slices"], 4)
                self.assertEqual(bands["slice_bytes"], (12*8 + 24*16) * 32 * 2)
                self.assertEqual(bands["join_bytes"], 24 * 16 * 32 * 2)
                self.assertIn([8*16, 128, 32], bands["projection_shapes_mkn"])

    def test_reject_unsafe_region(self):
        for reason in ("resize", "stride", "spatial", "escape", "rows", "gelu", "weights"):
            n, t = fixture()
            if reason == "resize":
                n[0]["params"][0]["value"] = True
            elif reason == "stride":
                n[3]["params"][0]["values"][0] = 2
            elif reason == "spatial":
                n[4]["type"] = "AvgPool2d"
            elif reason == "escape":
                n[-1]["inputs"].extend(n[3]["outputs"])
            elif reason == "gelu":
                n[4]["type"] = "Gelu"
            elif reason == "weights":
                t[n[3]["inputs"][1]][7] = "3"
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                ffn.tile(n, t, "b70", 12 if reason == "rows" else 16, True)

    def test_reject_modified_band(self):
        original = fixture()
        policy = dict(tiles={"b70": 16}, merge=True)
        for change in ("range", "encoding", "order", "shape"):
            n, t = deepcopy(original)
            ffn.transform(n, t, policy)
            if change == "range":
                n[0]["params"][0]["values"][4] -= 1
            elif change == "encoding":
                t[n[1]["outputs"][0]][4] = "0.1"
            elif change == "order":
                n[-2]["inputs"].reverse()
            else:
                t[n[-3]["outputs"][0]][8] = "16"
            with self.subTest(change=change), self.assertRaises(ValueError):
                ffn.verify(*original, n, t, policy)

    def test_skip_reorder_is_lossless(self):
        n, t = [], []
        for i in (28, 30):
            src = len(t)
            t.append([f"in{i}", "1", "16", "0", "0.25", "13", "4", "1", "8", "8", "32", "-"])
            t.append([f"out{i}", "0", "8", *t[src][3:]])
            n.append(dict(name=f"m{i}_skc", type="Convert", inputs=[src], outputs=[src+1], params=[]))
        n.insert(0, dict(name="wide", inputs=[0, 2]))
        n.insert(1, dict(name="middle", inputs=[]))
        n.append(dict(name="merge", inputs=[1, 3]))
        original = deepcopy((n, t))
        policy = {"early_skip": True}
        ffn.transform(n, t, policy)
        self.assertEqual(n[3]["name"], "middle")
        ffn.verify(*original, n, t, policy)
        t[1][4] = "0.1"
        with self.assertRaises(ValueError):
            ffn.verify(*original, n, t, policy)

    def test_liveness_counts_inputs_and_excludes_weights(self):
        n, t = fixture()
        peak = ffn.liveness(n, t, "b70")["peak"]["graph"]
        self.assertEqual(peak["at"], "b70_act_sw")
        self.assertEqual(peak["bytes"], 24 * 16 * (3 * 128 + 32) * 2)
        n.reverse()
        with self.assertRaises(ValueError):
            ffn.liveness(n, t, "b70")
