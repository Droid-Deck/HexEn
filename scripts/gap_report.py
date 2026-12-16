"""Summarize local paired records without exporting captures or tensors."""
from functools import lru_cache
from statistics import median

from scripts.gap_graphs import ROOT, q, SOURCES, REALTIME
from scripts import fidelity_cliff as cliff
from scripts.fidelity_report import csvfile


@lru_cache(None)
def footprint(height,mode,sha):
    parent=ROOT/f"{height}-{mode.removesuffix('-copy')}"
    for file in parent.glob("*/receipt.json"):
        if q.read(file)["binary_sha"]==sha:
            path=file.parent
            parts=q.read(path/"contract.json")["stages"]
            htp=q.read(path/"compile.json")["compiled_htp"]
            # Count the registered storage once even for multiple readers.
            outputs={name:n for s in parts.values() for name,n in s["outputs"].items()}
            external=set(outputs)-{name for s in parts.values() for name in s["inputs"]}
            q.require(len(external)==1,"Unexpected terminal outputs")
            return dict(graphs=len(parts),nodes=sum(s["nodes"] for s in parts.values()),
                        internal_ion=sum(n for k,n in outputs.items() if k not in external),
                        spill_sum=sum(v["spill_fill_buffer_bytes"] for v in htp.values()))
    return {}


def boundaries():
    """Show the actual crop phase and window groups of each stock C32 site."""
    for height,tag in SOURCES.items():
        home=cliff.control(tag)
        if not home:
            continue
        name=q.read(home/"session.json")["graphs"][0]["name"]
        ops,tensors=q.load_graph(home/"graphs"/name)
        by_name={n["name"]:n for n in ops}
        for b in (0,1,2,3,4,66,67,68,69,70):
            site=f"b{b:02}"
            _,_,strips,width=q.inspect_block(ops,tensors,site)
            crop=by_name.get(site+"_uc0")
            ranges=crop["params"][0]["values"] if crop else [0]*12
            yield dict(control=tag,field_h=height,site=site,origin_y=ranges[3],origin_x=ranges[6],
                       window_columns=width,window_rows=sum(strips),groups=len(strips),
                       strip_rows="+".join(map(str,strips)),largest_windows=width*max(strips))


def records():
    for file in sorted(ROOT.glob("timing/*/results.json")):
        r=q.read(file)
        meta=r["meta"]
        height=meta["height"]
        for name,values in r["samples"].items():
            if name=="stock":
                continue
            arm=r["arms"][name]
            stock=r["arms"]["stock"]
            stages=sorted(values[0]["stages"],key=lambda n:int(n[4:]) if n.startswith("part") else 0)
            yield dict(key=r["key"],field_h=height,field_w=REALTIME.get(height,640 if height==360 else 544),
                       mode=name,rounds=meta["rounds"],calls=meta["calls"],
                       stock_ms=stock["median"],trial_ms=arm["median"],p95=arm["p95"],stock_p95=stock["p95"],
                       low=arm["bounds"][0],high=arm["bounds"][1],
                       reduction_pct=100*(1-arm["median"]/stock["median"]),
                       wins=sum(a["total"]["median"]<b["total"]["median"]
                                for a,b in zip(values,r["samples"]["stock"])),
                       parity=arm["exact"] and stock["exact"],copy_ms=arm["transfer"],
                       handoff_bytes=arm["bytes"],
                       **footprint(height,name,meta["contexts"][name]),
                       **{f"stage_{i:02}":median(row["stages"][stage]["median"] for row in values)
                          for i,stage in enumerate(stages)})


def plot(rows,playback=None):
    from PIL import Image,ImageDraw,ImageFont
    img=Image.new("RGB",(1180,834 if playback else 562),"#0b1320")
    draw=ImageDraw.Draw(img)
    def label(x,y,s,size=17,color="#f0f5ff"):
        draw.text((x,y),s,font=ImageFont.load_default(size=size),fill=color)
    label(38,25,"HexEn   /   A640 scheduling study",28)
    label(38,68,"Signed V81   /   U16   /   O2   /   Median device call time, ms",18,"#adbed0")
    label(38,119,"Where 544-wide performance changes",21)
    label(638,119,"A640 scheduling alternatives",21)
    for y in range(0,141,20):
        line=446-y*1.94
        draw.line((90,line,545,line),fill="#2a394c")
        label(44,line-9,str(y),16,"#adbed0")
    paired=[]
    for i,h in enumerate((312,320,328)):
        row=max((r for r in rows if r["field_h"]==h and r["mode"]=="outer" and r["parity"]),
                key=lambda r:(r["rounds"],r["calls"]))
        paired.append(row)
        label(119+i*170,459,f"544 x {h}",16,"#adbed0")
    for field,color,offset in (("stock_ms","#f8b264",-18),("trial_ms","#55dac2",18)):
        for i,row in enumerate(paired):
            ms=row[field]
            x=151+i*170+offset
            y=446-ms*1.94
            draw.rounded_rectangle((x-13,y,x+13,446),3,fill=color)
            label(x-16,y-23,f"{ms:.0f}",16,color)
    label(92,506,"Stock",18,"#f8b264")
    label(228,506,"Separate entry and exit",18,"#55dac2")
    def value(mode):
        return median(r["trial_ms"] for r in rows if r["field_h"]==360 and r["mode"]==mode)
    choice=max((r for r in rows if r["field_h"]==360 and r["mode"]=="tune_light_4600"
                and r["rounds"]==4 and r["parity"]),
               key=lambda r:r["calls"])
    values=[("Single graph",choice["stock_ms"]),("Two halves",value("halves")),
            ("Seven stages",value("light")),("C64 strips tuned",value("tune_light_0600")),
            ("C32 + C64 tuned",choice["trial_ms"])]
    for i,(tag,v) in enumerate(values):
        y=184+i*58
        x=824
        shade="#f8b264" if i==0 else "#55dac2" if i==4 else "#709ac0"
        label(640,y,tag,17)
        draw.rounded_rectangle((x,y-2,x+v*1.98,y+20),4,fill=shade)
        label(x+v*1.98+9,y,f"{v:.1f}",16,shade)
    label(638,507,"Isolated contexts, including stage handoffs.",16,"#adbed0")
    if playback:
        draw.line((40,555,1140,555),fill="#2a394c")
        label(40,580,"Full ladder   /   QNN time in the player",21)
        label(705,583,"Stock",17,"#f8b264")
        label(828,583,"Trial",17,"#55dac2")
        label(958,583,"Time saved",17,"#adbed0")
        for i,(pid,caption) in enumerate((("1x_640","640"),("2x_384_640","384 to 640"),("2x_512_640","512 to 640"))):
            entry=playback[pid]
            y=632+46*i
            label(40,y,caption)
            for j,(arm,color) in enumerate((("control","#f8b264"),("trial","#55dac2"))):
                ms=entry[arm]["qnn"]["median"]
                top=y+j*12
                draw.rounded_rectangle((192,top,192+ms*2.65,top+7),2,fill=color)
                label(705+j*123,y,f"{ms:.1f} ms",18,color)
            label(958,y,f"{entry['reduction_pct']:.1f}%",18)
        label(40,780,"Four paired rounds per preset, 24 timed frames per round. Capture and presentation excluded.",16,"#adbed0")
    img.save(ROOT/"comparison.png")


def realtime_tables():
    """Export small, numeric summaries. Never export frames or weight paths."""
    root=ROOT/"realtime"
    fragments=[]
    for file in sorted(root.glob("*/current.json")):
        width,group=file.parent.name.split("-")
        for stage,variants in q.read(file)["stages"].items():
            for row in variants:
                fragments.append(dict(width=int(width),group=group,stage=stage,**row))
    if fragments:
        csvfile(root/"fragments.csv",fragments)
    screens=[]
    for file in sorted(root.glob("screen-*.json")):
        result=q.read(file)
        for name,arm in result["arms"].items():
            check=result["checks"].get(name,{})
            screens.append(dict(width=result["width"],mode=name,selected=name==result["candidate"],
                                player_history=check.get("tier","untested"),rejected=" / ".join(arm["rejected"]),
                                wins=arm["wins"],rounds=arm["rounds"],reduction_pct=arm["speedup_pct"],
                                spill_bytes=arm["partition_spill"],stock_spill_bytes=arm["stock_spill"],
                                **{f"{role}_{stat}":ms for role,v in arm["stats"].items() for stat,ms in v.items()}))
    if screens:
        csvfile(root/"single-graph.csv",screens)
    for file in [*root.glob("combined/*/playback.json"),*ROOT.glob("ladders/*/versus-seven.json")]:
        result=q.read(file)
        if result["rounds"]:
            csvfile(file.with_suffix(".csv"),[
                dict(preset=pid,wins=row["wins"],rounds=len(result["rounds"]),
                     reduction_pct=row["reduction_pct"],
                     **{f"{k}_{metric}_{stat}":row[k][metric][stat] for k in ("control","trial")
                        for metric in ("qnn","processing") for stat in ("median","p95")})
                for pid,row in result["stats"].items()])


def report():
    realtime_tables()
    rows=list(records())
    q.require(bool(rows),"No replay receipts")
    csvfile(ROOT/"comparisons.csv",rows)
    inventory=list(boundaries())
    if inventory:
        csvfile(ROOT/"boundaries.csv",inventory)
    trials=[]
    for path in ROOT.glob("ladders/*/verification.json"):
        r=q.read(path)
        trial=dict(mode=r["mode"],verified=r["verified"],timing=r["timing"]["stats"],
                   locked=r["locked"]["tier"],key=r["key"])
        player=path.with_name("playback.json")
        if player.is_file():
            result=q.read(player)
            if result["key"]==r["key"] and len(result["rounds"])==4:
                trial.update(playback=result["stats"],renders=result["renders"])
                csvfile(path.with_name("playback.csv"),[
                    dict(preset=name,wins=row["wins"],reduction_pct=row["reduction_pct"],
                         **{f"{k}_{metric}_{stat}":row[k][metric][stat] for k in ("control","trial")
                            for metric in ("qnn","processing") for stat in ("median","p95")})
                    for name,row in result["stats"].items()])
        trials.append(trial)
    q.save(ROOT/"summary.json",dict(version=1,comparisons=rows,ladders=trials,
                                   exposure=[q.read(p) for p in sorted(ROOT.glob("exposure/*.json"))]))
    available={r["mode"] for r in rows if r["field_h"]==360}
    heights={x["field_h"] for x in rows if x["mode"]=="outer" and x["parity"]}
    if (any(r["field_h"]==360 and r["mode"]=="tune_light_4600" and r["rounds"]==4 and r["parity"] for r in rows)
            and {"halves","light","tune_light_0600"}<=available and {312,320,328}<=heights):
        playback=next((t["playback"] for t in trials if t["verified"] and "playback" in t
                       and t["mode"]=="tune_light_4600"),None)
        plot(rows,playback)
    print(len(rows),"paired comparisons,",sum(r["parity"] for r in rows),"matched",flush=True)


if __name__=="__main__":
    report()
