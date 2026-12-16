"""Private evidence export. Deliberately omit file paths, images, coefficients and contexts."""
import csv
from pathlib import Path
from statistics import median
from scripts import fidelity_control as c, fidelity_numbers as metrics
from scripts.fidelity_control import q,CLIFF,HOME


def csvfile(path,rows):
    if rows:
        with path.open("w",encoding="utf8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)


def cliff():
    path=CLIFF/"paired.json"
    if not path.is_file():
        return
    data=q.read(path)
    rows=[]
    series={}
    for study in data:
        for label,a in study["arms"].items():
            grid=study["grid"]
            geometry=a["geometry"]
            htp=a["htp"]
            family=grid[0]
            width=int(grid[1:])
            opt=htp["optimization_level"]
            rows.append(dict(grid=grid,arm=label,field="x".join(map(str,geometry["field"])),
                order=" ".join(a["order"]),opt=opt,dlbc=htp["dlbc"],median=a["median"],p95=a["p95"],
                low=a["range"][0],high=a["range"][1],ms_per_mp=a["ms_per_mp"],finalize_ms=a["compile_ms"],
                peak_bytes=a["peak_bytes"],spill_bytes=htp["spill_fill_buffer_bytes"],nodes=geometry["nodes"],
                tokens=geometry["tokens"],scores=geometry["scores"],equal_pattern=study["pattern_equal"]))
            if label in ("a576x306-o2","a544x324-o2"):
                continue
            if label=="installed" or "-o" in label:
                name=family+(" installed" if label=="installed" else f" isolated O{opt}")
                series.setdefault(name,[]).append((width,a["median"]))
    csvfile(CLIFF/"scaling.csv",rows)
    stages=[]
    for p in (CLIFF/"stages").glob("*/current.json"):
        for name,values in q.read(p)["stages"].items():
            stages.append(dict(arm=p.parent.name,stage=name,median=median(v["qnn_ms"]["median"] for v in values),
                               p95=median(v["qnn_ms"]["p95"] for v in values)))
    csvfile(CLIFF/"cuts.csv",stages)
    parts=[]
    for p in (CLIFF/"blocks").glob("*/current.json"):
        for name,values in q.read(p)["rows"].items():
            parts.append(dict(arm=p.parent.name,stage=name,median=median(v["qnn_ms"]["median"] for v in values),
                              p95=median(v["qnn_ms"]["p95"] for v in values)))
    csvfile(CLIFF/"blocks.csv",parts)
    attribution={}
    for p in CLIFF.glob("*-basic.json"):
        runs=q.read(p)["runs"]
        def elapsed(row,code):
            return next(e["value"] for e in row["events"] if e["type"]==code and e["unit"]==1)/1000.
        try:
            attribution[p.stem.split("-")[0]]=dict(
                nested_ms={code:median(elapsed(r,code) for r in runs) for code in (3001,3002,3004,3012)},
                rpc_minus_accelerator=median(elapsed(r,3001)-elapsed(r,3004) for r in runs))
        except StopIteration:
            attribution[p.stem]={"counters":"unavailable"}
    result=dict(profiling="off for timings, separate nested BASIC probes",nested=attribution,
                blocked=["A640 O3 outside approved finalize budget","actual DRAM traffic unavailable"],
                controls=rows,stages=stages,thermal=None,additive=False,scaling={})
    for name,points in series.items():
        d=dict(points)
        if 512 in d and 640 in d:
            result["scaling"][name]=dict(ratio=d[640]/d[512],gap_ms=d[640]-d[512]*1.5625)
    q.save(CLIFF/"report.json",result)
    from PIL import Image, ImageDraw, ImageFont
    im=Image.new("RGB",(960,510),"#10171f")
    draw=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=17)
    def text(x,y,s,fill="#def0ff"):
        draw.text((x,y),s,fill,font=font)
    text(26,14,"HexEn   /   V81    |    Single graph execution, median ms")
    x=lambda v:74+(v-320)*2.15
    high=max(140,max(r["median"] for r in rows)+10)
    y=lambda v:446-v*380/high
    for ms in range(0,int(high)+1,20):
        draw.line((70,y(ms),785,y(ms)),fill="#2e3e51")
        text(23,y(ms)-10,str(ms))
    for w in (320,384,448,512,544,576,608,640):
        text(x(w)-15,453,str(w))
    text(305,481,"Neural grid width")
    for i,(name,points) in enumerate(sorted(series.items())):
        color=["#ff846f","#ffe16a","#cbabff","#62e4cc","#6bbfff","#ffffff"][i%6]
        pts=[(x(w),y(ms)) for w,ms in sorted(points)]
        if len(pts)>1:
            draw.line(pts,fill=color,width=3)
        for l,t in pts:
            draw.ellipse((l-4,t-4,l+4,t+4),fill=color)
        text(804,70+i*30,name.upper(),color)
    im.save(CLIFF/"scaling.png")
    print("Scaling",result["scaling"])


def references():
    local=[]
    offline=[]
    for p in (HOME/"taps").glob("*/*/*/local.json"):
        rec=q.read(p)
        source=q.read(p.parent/"receipt.json")
        for b,rows in rec["sites"].items():
            for i,x in enumerate(rows):
                local.append(dict(target=p.parents[2].name,split=source["split"],frame=i,block=b,
                    matches=rec["clean_tap_match"],stock_rms=x["stock"]["rms"],fp64_peak=x["fp64"]["peak"],
                    max_cancel=x.get("cancellation",{}).get("max"),clips=x["value_clipping_simulated"],
                    input_hash=source["inputs"][i],receipt=source["key"],
                    **{k:v["rms"] for k,v in x["variants"].items()}))
    for p in (HOME/"offline").glob("*/scores.json"):
        r=q.read(p)
        for name,values in r["scores"].items():
            for i,x in enumerate(values["frames"]):
                offline.append(dict(family=r["meta"]["preset"],grid=r["meta"]["grid"],name=name,
                    scene_frame=i,input_hash=r["meta"]["frames"][i],key=values["key"],
                    proxy_psnr=x["proxy_psnr"],stock_psnr=r["scores"]["stock"]["frames"][i]["proxy_psnr"]))
    csvfile(HOME/"local-reference.csv",local)
    csvfile(HOME/"recovered-reference.csv",offline)


def report():
    cliff()
    references()
    records=[]
    for state in sorted((HOME/"trials").glob("*/trial.json")):
        trial=q.read(state)
        record=dict(**trial["spec"],key=trial["key"],status=trial["status"])
        val=state.parent/"validation.json"
        if val.is_file():
            v=q.read(val)
            m=v["quality"]
            record.update({k:v[k] for k in ("control","stock_ms","median_ms","p95_ms","timing")})
            record.update({k:m[k] for k in ("tier","raw","rgb","mae","maximum","temporal","relative",
                                             "min_psnr","max_logit","max_alpha","screens","visual","dataset")})
            record["policy"]=m["policy"]
            record["key_validation"]=m["key"]
            for scene in m["scene_names"]:
                path=HOME/"validation"/m["label"]/m["key"][:20]/scene/"numbers.json"
                if path.exists():
                    detail=q.read(path)
                    record["worst_"+scene]=detail["worst"]
                    record["history_limits"]=detail["history_limits"]
            path=CLIFF/"measure"/v["timing"][:20]/"timing.json"
            if path.exists():
                from scripts.fidelity_ladder import rank
                timing=q.read(path)
                if timing["complete"] and timing["key"]==v["timing"]:
                    verdict=rank(timing,{"trial":m})["trials"]["trial"]
                    record.update(wins=verdict["median_wins"],rejected=verdict["rejected"],
                        speedup_pct=verdict["speedup_pct"],spill_bytes=verdict["spill_bytes"])
        records.append(record)
    csvfile(HOME/"candidates.csv",records)
    targets={}
    for f in "ab":
        for w in c.WIDTHS:
            k=f+str(w)
            baseline=c.CLIFF/f"installed-{f}"/"baseline.json"
            stock=q.read(baseline)["graphs"][f"g_{w}"]["qnn_ms"] if baseline.exists() else None
            checks=HOME/"numbers"/k/"numbers.json"
            raw=q.read(checks) if checks.exists() else {}
            subset=[r for r in records if r["family"]==f and r["grid"]==w]
            matrix=CLIFF/(f+"-matrix.json")
            m=q.read(matrix)["results"].get(str(w)) if matrix.is_file() else None
            inventory=HOME/f"inventory-{k}.json"
            eligible=[b for b,row in q.read(inventory)["sites"].items() if row["eligible"]] if inventory.exists() else []
            targets[k]=dict(stock=stock,repeat=raw.get("exact"),tap=raw.get("tap_parity"),fresh=m,sites=eligible,
                            selected=dict(mask=[],terminal="V0",adapter="M0",pooling="D0",schedule="installed"),
                            experiments=[r["key"] for r in subset],training=False,escalate=False,
                            reason="No new complete-ladder promotion receipt. Retain stock.",
                            required=["full ladder","locked final scenes","sustained live power and cadence",
                                      "A640 scaling" if k=="a640" else "independent grid validation"])
    if (CLIFF/"order.json").exists():
        from scripts.fidelity_optin import eligible
        option=q.read(CLIFF/"order.json")
        if eligible(option):
            targets["a640"]["reason"]="Reverse order is an opt-in for A640. Retain default order for A320."
        targets["a640"]["reverse_order"]=dict(eligible=eligible(option),comparison=option["perf"]["1x_640"],
            locked=option["locked"],scope="private build order only, slower at A320")
    for receipt in (HOME/"ladders").glob("*/verification.json"):
        v=q.read(receipt)
        if v["winner"]=="trial" and v.get("locked",{}).get("tier")=="byte-matched":
            label=v["locked"]["label"]
            targets[label]["reason"]="Private ladder verified on held-out scenes. Live cadence and power pending."
            targets[label]["option"]=dict(key=receipt.parent.name,path=str(receipt.parent.relative_to(HOME)/"bundle"),
                                          locked=v["locked"]["tier"],rotating=v["rotating"]["parity"])
        for w,grid in v["grids"].items():
            targets[grid["trial"]["label"]].setdefault("ladder_checks",[]).append(dict(
                key=receipt.parent.name,tier=grid["trial"]["tier"],provisional=v["winner"]))
    q.save(HOME/"decisions.json",dict(version=1,policy=metrics.POLICY_VERSION,metrics=metrics.METRIC_VERSION,
                                     candidates=records,targets=targets))
    print("Local results:",HOME)


if __name__=="__main__":
    report()
