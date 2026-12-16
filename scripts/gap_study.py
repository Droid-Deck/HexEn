"""Unattended private Preset A schedule confirmation. No installation or network access."""
from pathlib import Path
import argparse
import subprocess
import sys

from scripts import fidelity_control as c, fidelity_cliff as cliff
from scripts import gap_graphs as graphs, gap_replay, gap_ladder, gap_validate, gap_report, gap_player
from scripts.fidelity_control import q
from scripts import gap_plan, gap_playback

DEFAULT_LAYOUT="light"


def require_gate(result,mode):
    arm=result["arms"][mode]
    q.require(arm["exact"] and result["arms"]["stock"]["exact"],"Stock output hashes differ")
    base,_=graphs.source(360)
    budget=gap_ladder.spill(base)
    used=gap_ladder.spill(graphs.path(360,mode))
    verdict=gap_validate.gate(dict(control=result["samples"]["stock"],trial=result["samples"][mode]),budget,used)
    q.require(not verdict["rejected"],"Rejected isolated graph: "+str(verdict["rejected"]))
    return verdict


def controlled(height,sdk):
    if height==360:
        c.build("a640-o2","a",640,2,False,*sdk)
    else:
        tag=graphs.SOURCES[height]
        if not cliff.control(tag):
            subprocess.run([sys.executable,"-B","-m","scripts.fidelity_cliff","export","--family","a",
                            "--shapes",tag[1:].split("-")[0]],cwd=c.ROOT,check=True)
    graphs.source(height)


def realtime(data,sdk):
    """Repeat both O3 experiments, including the controls, without changing player defaults."""
    from concurrent.futures import ThreadPoolExecutor
    from scripts import gap_grid, gap_screen, gap_search
    c.build("a-full","a",None,None,False,*sdk)
    frames=next(iter(data["validation"].values()))
    for h,w in graphs.REALTIME.items():
        c.build(graphs.SOURCES[h],"a",w,3,False,*sdk)
        with ThreadPoolExecutor(3) as pool:
            tasks=[pool.submit(gap_grid.profile,h,name,sdk) for name in gap_grid.GROUPS]
            for task in tasks:
                task.result()
        steps=gap_search.proposal(w)
        modes=gap_screen.whole_modes(w,steps)
        direct=["light","tune_light_4600","tune_sides_4600"]
        selected=[f"grid_{layout}_{steps}" for layout in ("light","sides","shallow","back","outer")
                  if steps!="000000"]
        mixed=["mix_two","mix_head","mix_both"]
        def compile_one(name):
            if not name.startswith("mix_"):
                gap_plan.assign(name)
            graphs.build(h,name,sdk)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(compile_one,direct+selected+modes+mixed))
        gap_search.check(h,direct,frames)
        if selected:
            gap_search.check(h,selected,frames)
        gap_screen.screen(h,modes,data)
        gap_replay.run(h,mixed+["grid_whole_200002"],frames,32,6)
    gap_report.report()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("diagnose","confirm","report","playback","launch-command","realtime"))
    parser.add_argument("--layout",default=DEFAULT_LAYOUT,choices=("light","shallow","sides","front","back","up","down"),
                        help="A640 boundary layout for confirm, playback and launch-command")
    parser.add_argument("--frames-list",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    choice=f"tune_{args.layout}_4600"
    if args.mode=="report":
        return gap_report.report()
    if args.mode=="launch-command":
        return gap_playback.command(choice)
    if args.mode=="realtime":
        print("Benchmark O3 A448 and A512 with stock, transferred and independently tuned schedules.")
    elif args.mode=="playback":
        print("Time all twelve player presets after full verification.")
    elif args.mode=="diagnose":
        print("Compare 544-wide O2 controls at heights 312, 320, 328. Includes entry/exit and half-grid ablations.")
    else:
        print("Check A640 in isolation, then compile and verify a private five-grid ladder if it qualifies.")
    if args.dry_run:
        return
    if not args.frames_list:
        parser.error("--frames-list is required for fidelity checks")
    player=gap_replay.player
    data=player.split(args.frames_list)
    player.validate_split(data)
    if args.mode=="playback":
        gap_playback.benchmark(choice,data)
        gap_report.report()
        return gap_playback.command(choice)
    frames=next(iter(data["validation"].values()))
    c.installed()
    sdk=c.tools()
    if args.mode=="realtime":
        return realtime(data,sdk)
    if args.mode=="diagnose":
        for h in (312,320,328):
            controlled(h,sdk)
            modes=["stages","singles","outer","core"]
            if h!=320:
                modes+=["halves","entry","exit"]
            if h==328:
                modes+=["encoder10","decoder10","shift10","plain10","inner10","entry3","exit5","pair35"]
            if h!=312:
                modes.append("match312")
            for name in modes:
                if name=="singles":
                    gap_plan.assign(name)
                graphs.build(h,name,sdk)
            gap_replay.run(h,modes,frames)
            gap_replay.run(h,["outer"],frames,24,4)
        return gap_report.report()
    controlled(360,sdk)
    gap_plan.assign(choice)
    graphs.build(360,choice,sdk)
    result=gap_replay.run(360,[choice],frames,24,4)
    verdict=require_gate(result,choice)
    q.save(graphs.ROOT/(choice+"-isolated.json"),verdict)
    gap_player.compare(choice,data)
    c.build("a-full","a",None,None,False,*sdk)
    trial=gap_ladder.build(choice)
    gap_validate.verify(choice,data)
    q.require(q.read(trial.parent/"verification.json")["verified"],"Full replay did not pass")
    gap_playback.benchmark(choice,data)
    gap_report.report()
    gap_playback.command(choice)


if __name__=="__main__":
    main()
