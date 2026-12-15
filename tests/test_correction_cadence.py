"""Exercise the actual worker policy without a device or model."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.benchmark_sustained_session import verify_replay_mode


class CorrectionCadenceTests(unittest.TestCase):
    def test_arms_fail_closed(self):
        report = dict(config=dict(sync_mode=False, local_motion=True, temporal_reprojection=True),
                      overall=dict(suppressed_edits=5), async_handoff=dict(local_motion_frames=1))
        with self.assertRaisesRegex(RuntimeError, "cadence"):
            verify_replay_mode("pair_auto",report)
        for arm,policy in (("pair_auto","auto"),("pair_control","off"),("pair_fresh","fresh")):
            report["config"]["pair_policy"] = policy
            verify_replay_mode(arm,report)
            with self.assertRaisesRegex(RuntimeError, "cadence"):
                verify_replay_mode("pair_control" if arm!="pair_control" else "pair_auto",report)

    def test_worker_policy(self):
        # This standalone header probe needs a host compiler. On Windows x64,
        # prefer MinGW's matched compiler and STL over a separate LLVM/MSVC pair.
        compiler = shutil.which("g++" if os.name == "nt" else "c++")
        if not compiler and os.name == "nt":
            from scripts.run_universal_overlay import COMPILER
            compiler = COMPILER if COMPILER.is_file() else None
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"test.cpp"
            exe = Path(tmp)/"test.exe"
            source.write_text("""
#include "correction_cadence.hpp"
#include <cassert>
int main() {
    assert(!hexen::fast_capture(0,false,false,false));
    assert(hexen::fast_capture(1,false,false,false));
    assert(!hexen::fast_capture(1,true,false,false));
    assert(hexen::fast_capture(2,true,false,false));
    for (int mode : {3,4}) {
        assert(hexen::fast_capture(mode,false,false,false));
        assert(!hexen::fast_capture(mode,true,false,false));
    }
    assert(hexen::conserve_power(3,0));
    assert(!hexen::conserve_power(3,1));
    assert(!hexen::conserve_power(3,255));
    assert(hexen::conserve_power(4,1));
    assert(!hexen::conserve_power(1,0));
    hexen::WindowPacing pacing;
    double now=0;
    auto feed=[&](int count,double step,bool save=true){
        for(int i=0;i<count;++i) pacing.observe(now+=step,save);
        return pacing.limited;
    };
    assert(!feed(300,8,false));     // AC
    assert(!feed(200,16));          // ~60 Hz never downshifts
    assert(!feed(95,8));            // one burst
    assert(feed(210,8));            // sustained ~125 Hz
    assert(feed(260,16.67));        // 60 Hz cap is stable
    assert(!feed(52,33));           // recover on a slow scene
    assert(feed(340,8));
    assert(!feed(1,8,false));       // plugged back in
    assert(feed(210,8));
    assert(!feed(1,300));           // idle break
    assert(!feed(1,-1));            // clock discontinuity
    for (int mode : {0,1,2,3,4}) {
        assert(!hexen::fast_capture(mode,false,true,false));
        assert(!hexen::fast_capture(mode,false,false,true));
    }
    hexen::SlowCapture slow;
    assert(slow.remaining(0)==0);
    for(int i=1;i<=25;++i) {
        slow.capture(i*8.);
        assert(slow.remaining(i*8.+1)==0);
    }
    for(int i=1;i<=8;++i) slow.capture(200.+35*i);
    assert(slow.remaining(480.)==25);
    assert(slow.remaining(487.2)==18);
    assert(slow.remaining(505.)==0);
    assert(slow.remaining(479.)==0);
    for(int i=1;i<=8;++i) slow.capture(480.+16*i);
    assert(slow.remaining(609.)==0);
    slow.capture(1000.);
    assert(slow.remaining(1001.)==0);
    hexen::RejectionHistory cuts;
    assert(!cuts.observe(false));
    assert(!cuts.observe(false));
    assert(cuts.observe(false));
    assert(cuts.observe(true));
    for (int i=0;i<12;++i) cuts.observe(true);
    assert(!cuts.active);
    hexen::CorrectionCadence c;
    c.work=30;
    for (int i=1;i<=4;++i) {
        c.submitted(i,16.67*i,7);
        if (i<4) assert(c.wait_ms(i+1,16.67*(i+1),7,c.capture+30)==0);
    }
    const double stamp=16.67*5;
    assert(c.wait_ms(5,stamp,7,97)>3 && c.wait_ms(5,stamp,7,97)<=5.5);
    assert(c.wait_ms(6,stamp,7,97)==0);
    assert(c.wait_ms(5,stamp,8,97)==0);
    assert(c.wait_ms(5,stamp,7,110)==0);
    c.work=14;
    assert(c.wait_ms(5,stamp,7,97)==0);
    c.work=42;
    assert(c.wait_ms(5,stamp,7,97)==0);
    c.work=30;
    c.cooldown=2;
    assert(c.wait_ms(5,stamp,7,97)==0);
    c.submitted(6,100.0,7);
    assert(c.stable>=3);
    c.submitted(7,180,7);
    assert(!c.stable);
    c.submitted(8,196,8);
    assert(!c.stable);
}
""")
            subprocess.run([compiler,"-std=c++17","-static" if os.name=="nt" else "-O2",
                            "-Inative",source,"-o",exe],check=True,timeout=60)
            subprocess.run([exe],check=True,timeout=20)
