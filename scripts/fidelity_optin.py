"""Stage a locally verified, build-order-only A640 option, without replacing any models."""
from pathlib import Path
import shutil
import tempfile
from scripts.fidelity_control import q,CLIFF,HOME,validate,fingerprint,graph_key,bundle
from scripts.fidelity_cliff import control


def eligible(record):
    perf=record["perf"]["1x_640"]
    rounds=record.get("rounds",4)
    locked=record.get("locked") or {}
    return (len(record["perf"])==12 and perf["change_pct"]<=-1.0 and perf["p95_change_pct"]<=0.
            and perf["wins"]*4>=rounds*3 and locked.get("tier")=="byte-matched"
            and locked.get("split")=="final" and len(record["validation"])==5 and
            all(row["tier"]=="byte-matched" and row["dataset"]==locked["dataset"]
                for row in record["validation"].values()))


def stage():
    record=q.read(CLIFF/"order.json")
    q.require(eligible(record),"Order did not meet A640 timing, validation and locked checks")
    base,source=control("a-full"),control("a-reverse")
    q.require(base and source,"Verified controls missing")
    report=q.read(CLIFF/"order"/record["key"][:20]/"matrix.json")
    record["rounds"]=len(report["rounds"])
    q.require(eligible(record) and report["renders"]["stock"]==report["renders"]["control"]
              and len(report["parity"])==5 and min(report["parity"].values())>=4,"Incomplete raw or render checks")
    current=fingerprint(source)
    current["session.json"]=fingerprint(base)["session.json"]
    q.require(current==report["fingerprints"]["stock"] and fingerprint(base)==report["fingerprints"]["control"],
              "Order evidence no longer matches the local bundles")
    for graph in q.read(base/"session.json")["graphs"]:
        name=graph["name"]
        q.require(graph_key(source/"graphs"/name)==graph_key(base/"graphs"/name)
                  ==graph_key(bundle("a")/"graphs"/name),"Installed tensors changed")
    for path in (source,base):
        validate(path,"stock","preset-a")
    flags=[q.read(path/"compile.json")["compiled_htp"]["g_640"] for path in (base,source)]
    q.require(flags[1]["spill_fill_buffer_bytes"]<=flags[0]["spill_fill_buffer_bytes"],"Higher A640 allocation")
    destination=HOME/"opt-in"/record["key"][:20]
    destination.parent.mkdir(exist_ok=True,parents=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            d=Path(tmp)/"order"
            shutil.copytree(source,d,ignore=shutil.ignore_patterns("receipt.json","*.log","bench.json"))
            shutil.copyfile(base/"session.json",d/"session.json")
            q.require(fingerprint(d)==current,"Staged bundle changed")
            d.rename(destination)
    q.require(fingerprint(destination)==current,"Unexpected existing local bundle")
    print("Local A640 trial only. Run from the repository root:")
    print(".\\HexEn.ps1 --config",destination.relative_to(HOME.parents[1]),"--preset 1x_640")
    print("Start normally to return to installed bundles.")
    return destination


if __name__=="__main__":
    stage()
