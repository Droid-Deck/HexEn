"""Weight-free regressions for graph boundaries, timing and opt-in selection."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import gap_graphs as g, gap_grid, gap_search, gap_screen, gap_combined
from scripts import gap_plan, gap_replay, gap_validate, gap_study, gap_playback


def tiny():
    # t1 fans out to both the pool and a distant residual. It must be
    # published only once and must bypass the middle part untouched.
    rows=[[f"v{i}",str(role),"16","0","0.125","32000","4","1","2","2","1","-"]
          for i,role in enumerate((1,0,0,0,2,3))]
    ops=[dict(name=name,inputs=ins,outputs=[i+1],type="Add",params=[])
         for i,(name,ins) in enumerate((("b00_end",[0,5]),("pool",[1]),("b04_end",[2,5]),("b70_end",[3,1])))]
    return ops,rows


class GapTests(unittest.TestCase):
    def test_skip_lifetime(self):
        ops,ts=tiny()
        parts=g.segment(ops,ts,(0,4))
        self.assertEqual([r for n,r in parts],[
            {0:"1",1:"2",5:"3"},{1:"1",2:"0",3:"2",5:"3"},{1:"1",3:"1",4:"2"}])
        self.assertEqual(ts[1][1],"0")
        self.assertEqual([n for nodes,_ in parts for n in nodes],ops)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for i,(nodes,roles) in enumerate(parts):
                emitted=folder/str(i)
                info=g.emit(folder,emitted,nodes,ts,roles,{})
                ns,live=g.q.load_graph(emitted)
                self.assertTrue(all(t[2:]==ts[int(t[0][1:])][2:] for t in live))
                self.assertTrue(all(0<=v<len(live) for n in ns for v in n["inputs"]+n["outputs"]))
                if i==2:
                    self.assertEqual(info["inputs"],{"v1":8,"v3":8})

    def test_reject_broken_partition(self):
        for cuts in ((4,0),(4,4),(70,)):
            with self.assertRaises(ValueError):
                g.segment(*tiny(),cuts)
        ops,ts=tiny()
        ops[1]["inputs"]=[4]
        with self.assertRaises(ValueError):
            g.segment(ops,ts,(0,4))

    def test_no_duplication(self):
        ops,ts=tiny()
        ops[2]["outputs"]=[1]
        with self.assertRaises(ValueError):
            g.segment(ops,ts,(0,4))

    def test_mixed_segment_search(self):
        cost,cuts=gap_plan.search([((0,4),[1,3,8]),((4,65),[7,2,1])])
        self.assertEqual(cuts,(0,4,65))
        self.assertEqual(cost,7)
        for bad in ([],[((0,),[1])],[((4,0),[1,2,3])]):
            with self.assertRaises(ValueError):
                gap_plan.search(bad)
        with self.assertRaises(ValueError):
            gap_plan.assign("path_0_39_65")

    def test_stage_order_and_hash_checks(self):
        row=dict(total=dict(median=4,p95=6),hashes=["x"],transfer=dict(median=1),
                 handoff_bytes=100,stages={f"part{i}":dict(median=i) for i in [0,1,10,2]})
        self.assertEqual(gap_replay.summary([row],["x"])["stages"],[0,1,2,10])
        self.assertFalse(gap_replay.summary([row],["y"])["exact"])

    def test_real_time_stage_selection(self):
        def sample(ms,rows,exact=True,p95=10):
            return dict(rows=rows,exact=exact,p95=p95,ms=ms,spill=0)
        stages={f"s{i}":[sample(9,0),sample(8,i+1),sample(7,9,False),sample(6,8,p95=11)]
                for i in (0,1,2,4,5,6)}
        stages["s2"][1]["ms"]=8.99
        self.assertEqual(gap_search.select(stages),"120567")
        stages["s0"][0]["exact"]=False
        with self.assertRaises(ValueError):
            gap_search.select(stages)

    def test_stage_hash_guard(self):
        def result(digest):
            return dict(out_sha256=digest,qnn_ms=dict(median=1.,p95=2.),
                        compiled_htp=dict(spill_fill_buffer_bytes=0))
        rows=[{"s4_r0":result("a"),"s4_r3":result(k)} for k in ("a","b","a")]
        self.assertEqual([s["exact"] for s in gap_grid.rank(rows)["s4"]],[True,False])

    def test_centered_real_time_strips(self):
        for rows,columns in (([4]*8,56),([3]*11,57),([6]*6,64),([4]*9+[1],65)):
            changed=g.centered_rows(rows)
            self.assertEqual(sum(changed),sum(rows))
            self.assertEqual(changed[::len(changed)-1],[rows[0],rows[-1]])
            self.assertLessEqual(max(changed)*columns,384)
            self.assertIn(2,changed[1:-1])
            self.assertIn(rows[0],changed[1:-1])
        with self.assertRaises(ValueError):
            g.centered_rows([4,4])

    def test_row_limits_per_grid(self):
        self.assertEqual(g.REALTIME,{256:448,288:512})
        self.assertNotIn(8,gap_grid.options(256,"middle"))
        self.assertIn(8,gap_grid.options(288,"middle"))
        with self.assertRaises(ValueError):
            gap_grid.retune(None,[1,2,3])
        for layout in ("whole","sides","light","back","outer","shallow"):
            gap_plan.assign(f"grid_{layout}_200082")
            self.assertIn(layout,g.CUTS)

    def test_graph_relocation_checks_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            def sample(folder,name):
                folder.mkdir()
                g.q.save(folder/"graph.json",[])
                g.q.save(folder/"axis_scales.json",{})
                (folder/"tensors.txt").write_text("v 3 16 0 0.01 0 1 1 "+name+"\n")
                (folder/name).write_bytes(b"ab")
                return folder
            a=sample(Path(tmp)/"a","x")
            b=sample(Path(tmp)/"b","y")
            self.assertTrue(gap_combined.same_graph(a,b))
            (b/"y").write_bytes(b"ac")
            self.assertFalse(gap_combined.same_graph(a,b))

    def test_control_and_noop_modes(self):
        self.assertNotIn("grid_whole_000000",gap_screen.whole_modes(448,"000000"))
        self.assertEqual(gap_screen.whole_modes(512,"200003").count("grid_whole_200003"),1)
        self.assertIn(gap_combined.A448,gap_screen.whole_modes(448,"200082"))

    def test_confirm_schedule(self):
        gap_plan.assign(f"tune_{gap_study.DEFAULT_LAYOUT}_4600")
        self.assertEqual(g.CUTS["light"],(0,4,8,61,65,69))

    def test_native_host_identity(self):
        host=dict(arch="ARM64",cpu="X2",sdk="test")
        shell=dict(host,arch="AMD64")
        record=g.c.key(["exe",host,"validator"])
        with patch.object(gap_playback,"native_arm64",return_value=True):
            self.assertTrue(gap_playback.matches(record,["exe"],shell,"validator"))
            self.assertFalse(gap_playback.matches(record,["other"],shell,"validator"))
            self.assertFalse(gap_playback.matches(record,["exe"],dict(shell,sdk="changed"),"validator"))
        with patch.object(gap_playback,"native_arm64",return_value=False):
            self.assertFalse(gap_playback.matches(record,["exe"],shell,"validator"))

    def test_playback_guard(self):
        def sample(ms):
            return gap_playback.summarize([dict(npu_calls=2,qnn_ms=t,processing_ms=t+2,out_fnv64="a")
                                           for t in (99,ms,ms+1,ms+2)],2,1,3)
        a,b=sample(30),sample(24)
        rows=[dict(control={"test":a},trial={"test":b})]
        result=gap_playback.compare(rows)["test"]
        self.assertEqual(result["control"]["qnn"],dict(median=31,p95=32))
        self.assertEqual(result["wins"],1)
        b["hashes"][1]="b"
        with self.assertRaises(ValueError):
            gap_playback.compare(rows)
        with self.assertRaises(ValueError):
            gap_playback.summarize([dict(npu_calls=1)],2,0,1)

    def test_fidelity_gate_budget(self):
        def times(ms,p):
            return [dict(total=dict(median=ms,p95=p)) for _ in range(4)]
        data=dict(control=times(100,101),trial=times(89,95))
        self.assertEqual(gap_validate.gate(data,10,10)["rejected"],[])
        self.assertTrue(gap_validate.gate(data,10,11)["rejected"])
        for t in (times(90,102),times(99.9,100),times(110,115)):
            data["trial"]=t
            self.assertTrue(gap_validate.gate(data,10,9)["rejected"])
