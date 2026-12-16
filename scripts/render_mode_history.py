"""Turn matched private runs into a standalone, metrics-only dashboard."""
import csv
import json
from pathlib import Path

import numpy as np

from scripts.benchmark_mode_history import HOME, RELEASES, q

DOCS = Path(__file__).resolve().parents[1]/"docs"


def summary(samples):
    if not samples:
        return [None,None]
    q.require(all(np.isfinite(v) and v>0 for v in samples),"Invalid timing")
    return np.percentile(samples,[50,95]).tolist()


def matched(family):
    shared = {}
    baseline = {}
    result = {}
    source = None
    for version in (*RELEASES,"source","focus"):
        pair = [q.read(HOME/f"{version}-{family}-{i}.json") for i in range(2)]
        identity = pair[0]["identity"]
        q.require(identity==pair[1]["identity"],"Different builds within pair")
        if version=="source":
            source=identity["player"]
        if version=="focus":
            q.require(identity["player"]==source,"Stale foveation data")
        for field in ("dataset","model","script"):
            q.require(shared.setdefault(field,identity[field])==identity[field],"Replay mismatch")
        a,b = [d["rows"] for d in pair]
        q.require(a.keys()==b.keys() and len(a)==(25 if version=="focus" else 12),"Incomplete run")
        result[version]={}
        for name,x in a.items():
            y=b[name]
            q.require(x["work"]==y["work"] and x["hashes"]==y["hashes"] and
                      baseline.setdefault(name,x["hashes"])==x["hashes"],"Pixel checksum mismatch "+name)
            def metric(field):
                expected = 0 if field=="processing" and version in ("r4","r6") else 12
                q.require(len(x[field])==len(y[field])==expected,"Incorrect sample count")
                return summary(x[field]+y[field])
            result[version][name]=[x["work"],*metric("qnn"),*metric("processing")]
    return result,source,shared


def studies(family):
    base=HOME.parent/"qnn_ladders"
    trials={"A":[("A640 · 3/2 to 4/2 strips","a640")],
            "B":[("B512 · 3/2 to 3/5 strips","b512"),("B512 · centered strips","b512-centered")]}
    records=[]
    for label,name in trials[family]:
        report=q.read(base/(name+"-validation.json"))
        q.require(not report["issues"] and len(report["ms"])==12,"Incomplete schedule study")
        records.append(dict(title=label,kind="Native ladder",rows={
            k:[round(v[arm][m],3) for arm in ("control","stock") for m in ("median","p95")]
            for k,v in report["ms"].items()}))
    if family=="A":
        report,=(HOME.parent/"fidelity_v1/cliff/gap/realtime/combined").glob("*/verification.json")
        pair=q.read(report)
        q.require(pair["verified"] and not pair["rejected"] and len(pair["stats"])==12,"Unverified trial")
        records.append(dict(title="A448 + five-stage A640",kind="Private player · QNN",rows={
            k:[round(v[arm]["qnn"][m],3) for arm in ("control","trial") for m in ("median","p95")]
            for k,v in pair["stats"].items()}))
    return records


def collect():
    payload={}
    for family in "ab":
        result,source,info=matched(family)
        data=q.read(HOME/f"async-{family}.json")
        studio=q.read(HOME/f"studio-{family}.json")
        q.require(data["identity"]["player"]==source==studio["player"]
                  and data["identity"]["model"]==info["model"],"Async or Studio build mismatch")
        expected={key+"/"+kind for key in result["source"] for kind in ("global","local")}
        q.require(set(data["rows"])==expected,"Incomplete Async runs")
        q.require(len(studio["rows"])==(10 if family=="a" else 9)
                  and all(len(v["qnn"])==len(v["processing"])==4 for v in studio["rows"].values()),
                  "Incomplete Studio measurements")
        result["async"]={k:[None if row[m] is None else round(row[m],3)
                            for m in ("fresh","age","suppressed","qnn")] for k,row in data["rows"].items()}
        result["studio"]={k:[k,*summary(v["qnn"]),*summary(v["processing"]),v["calls"]]
                          for k,v in studio["rows"].items()}
        result["studies"]=studies(family.upper())
        payload[family.upper()]=result
    return payload


def overview(data):
    """Draw the current 12 × 2 comparison for Markdown readers."""
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 688" width="1120" height="688" role="img" aria-labelledby="title description">',
           '<title id="title">HexEn · Sync processing times</title>',
           '<desc id="description">Median processing times by preset. Each chart uses its own scale. The amber line marks 30 milliseconds.</desc>',
           '<rect width="1120" height="688" rx="16" fill="#09101c"/>']
    muted="#a9bad2"
    def text(x,y,value,size=15,color="#eff6ff",weight=500,align="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-family="Segoe UI,Arial,sans-serif" font-weight="{weight}">{value}</text>')
    text(32,38,"HEXEN    /    HEXAGON V81    /    2880 × 1800",13,"#67e8d3",700)
    text(32,79,"Sync processing time by preset",31,weight=700)
    text(1086,39,"16 DEC 2026",13,muted,600,"end")
    text(1086,77,"Median ms   ·   lower is faster",16,muted,500,"end")
    for left,family,limit,ink in [(24,"B",45,"#59e6ce"),(568,"A",180,"#80bcff")]:
        parts.append(f'<rect x="{left}" y="105" width="528" height="514" rx="14" fill="#111d2d"/>')
        text(left+20,140,"Preset "+family,22,ink,700)
        text(left+504,139,f"0 – {limit} ms",14,muted,500,"end")
        start=left+151
        scale=285/limit
        for i,(key,row) in enumerate(data[family]["source"].items()):
            y=178+i*36+(11 if i>=5 else 0)
            n,a,*other=key.split("_")
            label=n[0]+"×   "+a+(" → "+other[0] if other else "")
            text(left+20,y,label,16)
            parts.append(f'<rect x="{start}" y="{y-11}" width="285" height="10" rx="3" fill="#213149"/>')
            parts.append(f'<rect x="{start}" y="{y-11}" width="{row[3]*scale:.2f}" height="10" rx="3" fill="{ink}"/>')
            text(left+504,y,f"{row[3]:.2f}",16,"#f3f7fc",600,"end")
        x=start+30*scale
        parts.append(f'<path d="M{x},155 V597" stroke="#ffbe65" stroke-width="2" stroke-dasharray="4 3"/>')
    text(32,658,"30 ms target",15,"#ffbe65",600)
    text(153,658,"24 timed frames per row. Includes packing, NPU, decode and composition. Excludes capture and presentation.",15,muted)
    parts.append('</svg>')
    (DOCS/"images"/"hexen_performance.svg").write_text("\n".join(parts)+"\n",encoding="utf8")


def export(data):
    overview(data)
    template=Path(__file__).with_name("mode_history.html").read_text(encoding="utf-8-sig")
    raw=json.dumps(data,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (DOCS/"PERFORMANCE.html").write_text(template.replace("__METRICS__",raw),encoding="utf8")
    with (HOME/"PERFORMANCE.csv").open("w",newline="",encoding="utf8") as f:
        sheet=csv.writer(f)
        sheet.writerow(["family","series","preset","working","npu_or_native_ladder_ms","npu_or_native_ladder_p95_ms","processing_ms",
                        "processing_p95_ms","fresh_per_s","age_p95_ms","suppressed_percent","inferences"])
        for family,sections in data.items():
            for series,rows in sections.items():
                if series=="studies":
                    for study in rows:
                        for key,(before,p95,after,tail) in study["rows"].items():
                            for label,a,b in (("control",before,p95),("optimized",after,tail)):
                                sheet.writerow([family,study["title"]+" "+label,key,key,a,b,None,None,None,None,None,None])
                    continue
                for key,row in rows.items():
                    if series=="async":
                        sheet.writerow([family,series,key,key.split("/")[0],row[3],None,None,None,*row[:3],None])
                    else:
                        sheet.writerow([family,series,key,*row[:5],None,None,None,
                                        row[5] if len(row)>5 else (2 if key.startswith("2x") else 1)])


if __name__=="__main__":
    export(collect())
