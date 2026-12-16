"""Numeric summaries of private V81 experiments. No captures, tensors or paths."""
from scripts import packed_lab as lab
from scripts.fidelity_report import csvfile
from scripts.fidelity_control import q
from scripts.packed_ops import movement

ROOT=lab.ROOT
MIB=2**20


def stages():
    for width in lab.HEIGHT:
        for kind in ("core","bands","edges","half"):
            parent=ROOT/str(width)/kind
            if not (parent/"base/index.json").is_file():
                continue
            base=lab.locate(width,"base",kind)
            if not (base/"timings.json").exists():
                continue
            ref=q.read(base/"timings.json")["results"]
            for index in sorted(parent.glob("*/index.json")):
                name=index.parent.name
                d=lab.locate(width,name,kind)
                if not (d/"timings.json").is_file():
                    continue
                contract=q.read(d/"contract.json")
                q.require(contract["base"]==q.read(base/"contract.json")["base"],"Unmatched timing origin")
                for key,v in q.read(d/"timings.json")["results"].items():
                    m=contract["regions"][key]["movement"]
                    yield dict(width=width,scope=kind,region=key,mode=name,ms=v["ms"],p95=v["p95"],
                               matched=v["sha"]==ref[key]["sha"],nodes=m["nodes"],peak_bytes=m["peak"],
                               transpose_outputs=m["writes"].get("Transpose",0),spill_bytes=v["spill"])


def screens():
    for file in sorted((ROOT/"timing").glob("*/screen.json")):
        report=q.read(file)
        data=q.read(file.with_name("results.json"))
        q.require(data["key"]==report["key"],"Incorrect replay key")
        for mode,arm in report["arms"].items():
            base=arm["stats"]["control"]
            trial=arm["stats"]["trial"]
            yield dict(key=data["key"],width=report["width"],scope=report["kind"],mode=mode,
                       variants=len(report["arms"]),calls=data["meta"]["calls"],rounds=arm["rounds"],
                       wins=arm["wins"],base_ms=base["median"],base_p95=base["p95"],trial_ms=trial["median"],
                       trial_p95=trial["p95"],saved_pct=arm["speedup_pct"],raw_match=data["arms"][mode]["exact"],
                       history=report["checks"].get(mode,{}).get("tier","untested"),base_spill=arm["stock_spill"],
                       trial_spill=arm["partition_spill"],explicit_copy_ms=arm.get("copy_ms"),
                       reader_bytes=arm.get("bytes_read"),rejected=" / ".join(arm["rejected"]))


def memory():
    for width in lab.HEIGHT:
        _,src,_=lab.source(width)
        base_nodes,base_ts=q.load_graph(src)
        for mode in ["base",*[p.parent.name for p in sorted((ROOT/str(width)/"full").glob("*/index.json"))]]:
            n,t=base_nodes,base_ts
            if mode!="base":
                d=lab.locate(width,mode,"full")
                n,t=q.load_graph(d/"graphs"/src.name)
            else:
                d=src.parents[1]
            spill=q.read(d/"compile.json")["compiled_htp"][src.name]["spill_fill_buffer_bytes"]
            m=movement(n,t)
            yield dict(width=width,mode=mode,nodes=len(n),spill_bytes=spill,logical_peak_bytes=m["peak"],
                       **{"output_bytes_"+k:v for k,v in m["writes"].items()})


def chart(rows,footprints):
    """Show the same tested two-row schedule on both axes of the memory trade-off."""
    from PIL import Image,ImageDraw,ImageFont
    image=Image.new("RGB",(1190,574),"#0d1622")
    draw=ImageDraw.Draw(image)
    orange,aqua,muted="#ffbc72","#57dec2","#a8bbd2"

    def text(x,y,s,color="#f3f8ff",size=18):
        draw.text((x,y),s,fill=color,font=ImageFont.load_default(size=size))

    text(36,26,"HexEn   /   Does a smaller working set run faster?",size=29)
    text(36,74,"Preset A   /   Snapdragon X2 Elite Extreme   /   O3   /   Six rounds of 32 timed calls",muted)
    columns=[(120,"Live tensors, MiB",1.85),(475,"Compiler spill, MiB",4.3),(838,"QNN time, ms",4.25)]
    for x,title,_ in columns:
        text(x,142,title,size=21)
    for i,width in enumerate((448,512)):
        selected=[r for r in rows if r["scope"]=="full" and r["width"]==width and r["variants"]==6
                  and r["mode"]=="stream-both-22" and r["raw_match"]]
        if not selected:
            return
        row=selected[0]
        memory={x["mode"]:x["logical_peak_bytes"]/MIB for x in footprints if x["width"]==width}
        pairs=[(memory["base"],memory[row["mode"]]),(row["base_spill"]/MIB,row["trial_spill"]/MIB),
               (row["base_ms"],row["trial_ms"])]
        y=212+i*118
        text(36,y+14,"A"+str(width),size=20)
        for (x,_,scale),pair in zip(columns,pairs):
            for j,v in enumerate(pair):
                color=(orange,aqua)[j]
                end=x+scale*v
                top=y+j*35
                draw.rounded_rectangle((x,top,end,top+21),3,fill=color)
                text(end+9,top,f"{v:.2f}",color,17)
    text(36,450,"Previous best",orange)
    text(236,450,"Two-row entry and exit streaming",aqua)
    text(36,504,"Live tensors are estimated from graph order. Spill is reserved capacity. Neither measures DDR traffic.",muted,17)
    text(36,532,"Timings include device execution and dispatch. All raw output checks for the two schedules shown matched.",muted,17)
    image.save(ROOT/"comparison.png")


def report():
    rows=list(screens())
    info=list(memory())
    cuts=list(stages())
    csvfile(ROOT/"replay.csv",rows)
    csvfile(ROOT/"memory.csv",info)
    csvfile(ROOT/"regions.csv",cuts)
    q.save(ROOT/"summary.json",dict(replay=rows,memory=info,regions=cuts,
                                   chains={p.parent.name:q.read(p) for p in sorted(ROOT.glob("*/chain-audit.json"))},
                                   probes=[q.read(p) for p in sorted(ROOT.glob("*/probe/*/audit.json"))]))
    chart(rows,info)
    print("Benchmarks",len(cuts),"paired comparisons",len(rows),"matching raw outputs",
          sum(r["raw_match"] for r in rows))


if __name__=="__main__":
    report()
