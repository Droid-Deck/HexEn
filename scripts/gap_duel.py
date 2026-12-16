"""Compare validated five- and seven-stage A640 schedules directly in the player."""
import argparse
from pathlib import Path

from scripts import gap_playback as playback, gap_report, gap_validate as v
from scripts.fidelity_control import q

FIVE="tune_sides_4600"
SEVEN="tune_light_4600"


def duel(data):
    dataset=v.player.validate_split(data)
    _,seven,exe,a=playback.evidence(SEVEN)
    _,five,_,b=playback.evidence(FIVE)
    q.require(dataset==a["dataset"]==b["dataset"],"Different validation frames")
    for trial,record in ((seven,a),(five,b)):
        past=q.read(trial.parent/"playback.json")
        q.require(past["key"]==record["key"] and len(past["rounds"])==4
                  and past["stats"]==playback.compare(past["rounds"]),"Incomplete player checks")
    frames=next(iter(data["validation"].values()))
    env=v.c.tools()[1]
    root=five.parent
    arms={"control":seven,"trial":five}
    result=dict(control=a["key"],trial=b["key"],rounds=[],warmup=8,count=24)
    with v.c.device():
        for i in range(6):
            pair={}
            for label in q.order(list(arms),i):
                pair[label]=playback.run(arms[label],frames,exe,env,root,8,24,i%2,"g_640")
                q.require(set(pair[label])=={"1x_640","2x_384_640","2x_512_640"},"Wrong presets")
                print(i,label,round(pair[label]["1x_640"]["qnn"]["median"],3),flush=True)
            result["rounds"].append(pair)
            result["stats"]=playback.compare(result["rounds"])
            q.save(root/"versus-seven.json",result)
    for pid,row in result["stats"].items():
        print(pid,row["wins"],round(row["reduction_pct"],3),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--verify-five",action="store_true",help="Repeat full stock verification first")
    args=p.parse_args()
    split=v.player.split(args.frames_list)
    if args.verify_five:
        v.verify(FIVE,split)
        playback.benchmark(FIVE,split)
        gap_report.report()
    duel(split)
    playback.command(FIVE)
