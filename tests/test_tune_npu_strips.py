"""Weight-free checks of partitioning, guards, telemetry and schedule selection."""
import copy
from pathlib import Path
import tempfile
import unittest

from scripts import tune_npu_strips as tune


def fixture():
    nodes = []
    ts = []

    def tensor(name, dims):
        ts.append([name, "0", "16", "0", "0.25", "13", "4", *map(str, dims), "-"])
        return len(ts) - 1

    for key in "qkv":
        tensor(key, [1, 40, 24, 32])
        ts[-1][1] = "1"
    prior = tensor("prior", [1, 1, 64, 64])
    ts[-1][1] = "3"
    ends = []
    for k, (a, b) in enumerate(((0, 3), (3, 5))):
        outputs = []
        edges = [(0,), (1,), (2,), (0,), (3,), (4,), (1,), (6,), (7,), (2,),
                 (9,), (10,), (5, 8), (12,), (13,), (14, 11), (15,), (16,), (17,)]
        for j, dims in enumerate(tune.layout(b - a, 3)):
            key = f"b00_h0s{k}_{tune.OPS[j]}"
            params = []
            if j < 3:
                params = [{"values": [0, 1, 1, 8*a, 8*b, 1, 0, 24, 1, 0, 32, 1]}]
            if tune.TYPES[j] == "Transpose":
                params = [{"values": [0, 2, 1, 3]}]
            if j == 14:
                params = [{"name": "axis", "value": 3}, {"name": "beta", "value": 2}]
            inputs = [j] if j < 3 else [outputs[x] for x in edges[j]]
            if j == 13:
                inputs.append(prior)
            outputs.append(tensor(key, dims))
            nodes.append(dict(name=key, type=tune.TYPES[j], inputs=inputs,
                              outputs=[outputs[-1]], params=params))
        ends.append(outputs[-1])
    nodes.append(dict(name="b00_scat0", type="Concat", inputs=ends,
                      outputs=[tensor("out", [1, 40, 24, 32])], params=[{"value": 1}]))
    ts[-1][1] = "2"
    return nodes, ts


def trial(times, p95=12, spill=100, energy=None):
    return {"rounds": [dict(median_ms=t, p95_ms=p95, pattern_sha256="abc",
                            npu_mj=energy, soc_mj=None) for t in times],
            "exact": True, "spill_bytes": spill}


class TestStripSearch(unittest.TestCase):
    def test_compile_order_changes_only_finalization(self):
        from scripts.verify_qnn_order import compile_order
        session = dict(graphs=[dict(name=f"g_{w}", graph=f"graphs/g_{w}",
                                    graph_options=dict(dlbc=w!=320, opt_level=3))
                               for w in (320,384,448,512,640)],
                       bench_chains=[["g_384","g_640"]])
        original = copy.deepcopy(session)
        changed = compile_order(session)
        self.assertEqual(session, original)
        self.assertEqual(changed["graphs"], session["graphs"][-1:]+session["graphs"][:-1])
        self.assertEqual(changed["bench_chains"], session["bench_chains"])
        for priority in [("g_384","g_640"), ("g_640","g_384")]:
            order = compile_order(session,priority)
            self.assertEqual([g["name"] for g in order["graphs"]], [*priority,"g_320","g_448","g_512"])
            self.assertEqual(session,original)
        for bad in [changed,dict(graphs=[]),dict(graphs=session["graphs"]*2)]:
            with self.assertRaises(ValueError):
                compile_order(bad)

    def test_repartition_preserves_encodings_and_tail(self):
        nodes, ts = fixture()
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            tune.save(src / "graph.json", nodes)
            (src / "tensors.txt").write_text("\n".join(" ".join(t) for t in ts))
            tune.save(src / "axis_scales.json", {})
            dst = src / "trial"
            tune.emit_graph(src, dst, {"b00": 2})
            tune.check_plan(src, dst, {"b00": 2})
            n, t = tune.load_graph(dst)
            self.assertEqual(tune.inspect_block(n, t, "b00")[2], [2, 2, 1])
            self.assertEqual(len(n), 3 * 19 + 1)
            self.assertEqual(len(t), len(n) + 4)
            self.assertEqual(tune.load_graph(src), (nodes, ts))
            self.assertEqual(t[n[-1]["outputs"][0]], ts[-1])
            self.assertEqual(t[n[-2]["outputs"][0]][8], "8")
            self.assertTrue(all(x[4:6] == ["0.25", "13"] for x in t))

    def test_reject_changed_scale_slice_or_temperature(self):
        for change in ("scale", "slice", "beta", "order"):
            n, t = fixture()
            if change == "scale":
                t[n[20]["outputs"][0]][4] = "0.1"
            elif change == "slice":
                n[19]["params"][0]["values"][3] -= 8
            elif change == "beta":
                n[19 + 14]["params"][1]["value"] = 3
            else:
                n[-1]["inputs"].reverse()
            with self.assertRaises(ValueError):
                tune.reschedule(n, t, "b00", 2)

    def test_staging_selects_only_independent_presets(self):
        rows = [dict(id="1x_640", pass1="g_640", pass2="", is_2x=False),
                dict(id="2x_512_640", pass1="g_512", pass2="g_640", is_2x=True),
                dict(id="2x_512", pass1="g_512", pass2="g_512", is_2x=True),
                dict(id="1x_512", pass1="g_512", pass2="", is_2x=False)]
        self.assertEqual(tune.standalone_presets(dict(presets=rows), "g_640"), rows[:1])
        self.assertEqual(tune.standalone_presets(dict(presets=rows), "g_512"), rows[2:])

    def test_large_grids_keep_their_compile_policy(self):
        self.assertEqual(tune.DEFAULT_TARGETS, ("b384", "a512"))
        self.assertEqual(tune.opt_level("a640"), 2)
        self.assertEqual(tune.opt_level("b640"), 3)
        self.assertEqual(tune.opt_level("a384"), 3)
        self.assertEqual(tune.plans("a384")["e7d4"], {"b00": 7, "b70": 4})
        for target, decoder in [("a384","b70"), ("b640","b30")]:
            schedules = tune.npu_ffn.schedules(target)
            self.assertEqual(schedules["stock"], {})
            for n in (16,32):
                self.assertEqual(schedules[f"merge{n}"], {"ffn":{"tiles":{decoder:n},"merge":True}})
        self.assertEqual(tune.opt_level("b512"), 3)
        self.assertEqual(tune.opt_level("b448"), 3)
        self.assertEqual(tune.plans("b448")["e4d5"], {"b00": 4, "b30": 5})
        self.assertNotIn("e2d3", tune.plans("b448"))
        self.assertEqual(tune.plans("a640")["e3d4"], {"b00": 3, "b70": 4})
        self.assertEqual(tune.plans("b512")["e3d4"], {"b00": 3, "b30": 4})
        self.assertEqual(tune.plans("b512")["e3d5"], {"b00": 3, "b30": 5})
        for rows in [(5, 2), (3, 5)]:
            with self.assertRaises(ValueError):
                tune.plans("a640", [rows])

    def test_measurement_gates(self):
        stock = trial([10] * 4, energy=8)
        winner = trial([9] * 4, energy=7)
        for candidate in (trial([8] * 4, p95=13, energy=7), trial([8] * 4, spill=101, energy=7),
                          trial([8] * 4, energy=9), trial([8] * 4), trial([7, 7, 10, 10], energy=6),
                          trial([9.95] * 4, energy=6)):
            self.assertEqual(tune.rank(dict(stock=stock, other=candidate)), "stock")
        broken = copy.deepcopy(winner)
        broken["rounds"][1]["pattern_sha256"] = "different"
        self.assertEqual(tune.rank(dict(stock=stock, broken=broken)), "stock")
        self.assertEqual(tune.rank(dict(stock=stock, winner=winner)), "winner")

    def test_energy_coverage(self):
        samples = [dict(ts=i * 1000, power_mw={"NPU": 2000}) for i in range(5)]
        self.assertIsNone(tune.rail_estimate([], (0, 4000), 200, "NPU"))
        self.assertIsNone(tune.rail_estimate(samples, (0, 8000), 200, "NPU"))
        self.assertAlmostEqual(tune.rail_estimate(samples, (0, 4000), 200, "NPU"), 40)

    def test_reverse_rounds(self):
        labels = ["stock", "a", "b"]
        for i in (0, 2, 4):
            self.assertEqual(tune.order(labels, i), tune.order(labels, i+1)[::-1])
        self.assertNotEqual(tune.order(labels, 0), tune.order(labels, 2))


class TestLadderInstall(unittest.TestCase):
    """Exercise successful promotion and recovery using tiny dummy directories."""

    def run_install(self, failure=None):
        from unittest.mock import patch
        from scripts import finish_preseta_ladder as finish
        from scripts.attention_modes import MODES
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
            root = Path(scratch).resolve()
            work = root / "results/preseta_ladder"
            work.mkdir(parents=True)
            (root/"models").mkdir()
            targets = {m: root/"models"/m for m in MODES}
            stages = {m: work/m for m in MODES}
            for mode in MODES:
                for p, label in ((targets[mode], "old"), (stages[mode], "new")):
                    p.mkdir()
                    tune.save(p/"unified_manifest.json", {"preset":"preset-a","attention":mode,
                              "graphs":[{"name":"g_512","schedule":"d4merge16"}]})
                    (p/"version").write_text(label)
            def fingerprint(path):
                return (path/"version").read_text()
            stack.enter_context(patch.multiple(finish, ROOT=root, WORK=work,
                variant_path=lambda model, mode: targets[mode], fingerprint=fingerprint,
                resolve_default_bundle=lambda model: targets["stock"], validate=lambda *a: None))
            render = {str(i):"exact" for i in range(12)}
            report = dict(parity={"g_"+w:24 for w in finish.WIDTHS},
                          renders={k:dict(render) for k in (*MODES,"control")},
                          ms=render, rounds=[{},{}], fingerprints={m:"new" for m in MODES})
            if failure=="render":
                report["renders"]["stock"]["0"]="different"
            if failure=="stale":
                report["fingerprints"]["narrow"]="stale"
            if failure=="rename":
                real = Path.rename
                def rename(src,dst):
                    if src==stages["clipped"]:
                        raise OSError("injected failure")
                    return real(src,dst)
                stack.enter_context(patch.object(Path,"rename",rename))
            if failure:
                with self.assertRaises((OSError,ValueError)):
                    finish.install_verified(stages,report)
                for mode in MODES:
                    self.assertEqual(fingerprint(stages[mode]),"new")
                    self.assertEqual(fingerprint(targets[mode]),"old")
            else:
                previous = finish.install_verified(stages,report)
                for mode in MODES:
                    self.assertEqual(fingerprint(targets[mode]),"new")
                    self.assertEqual(fingerprint(previous/mode),"old")

    def test_ladder_reversible_install(self):
        self.run_install()

    def test_ladder_guards_and_rollback(self):
        for failure in ("render","stale","rename"):
            with self.subTest(failure=failure):
                self.run_install(failure)
