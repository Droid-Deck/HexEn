"""Collect optional compiler DDR estimates from a separate diagnostic build."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tempfile
from scripts import packed_lab as lab
from scripts.fidelity_control import q

# Insert a profile only at finalize. Never overwrite or use the playback compiler
# for a profiling run. Reuse its entire graph builder including the HTP options.
FINALIZE=r"""
{
    Qnn_ProfileHandle_t ph=nullptr;
    qcheck(rt.api.profileCreate(rt.backend,QNN_PROFILE_LEVEL_DETAILED,&ph),"profileCreate");
    qcheck(rt.api.graphFinalize(graph,ph,nullptr),"profiled finalize");
    Json stats=Json::array();
    auto read_events=[&](auto&& self,const QnnProfile_EventId_t* events,uint32_t n,unsigned level)->void{
        if(level>12) throw std::runtime_error("Unrecognized profile event structure");
        for(uint32_t i=0;i<n;++i){
            QnnProfile_EventData_t data=QNN_PROFILE_EVENT_DATA_INIT;
            qcheck(rt.api.profileGetEventData(events[i],&data),"profileGetEventData");
            if (data.type<2017 || level==0)
                stats.push_back({{"type",data.type},{"value",data.value},{"unit",data.unit},
                                 {"name",data.identifier?data.identifier:""},{"depth",level}});
            const QnnProfile_EventId_t* kids=nullptr;
            uint32_t count=0;
            qcheck(rt.api.profileGetSubEvents(events[i],&kids,&count),"profileGetSubEvents");
            self(self,kids,count,level+1);
        }
    };
    const QnnProfile_EventId_t* ids=nullptr;
    uint32_t count=0;
    qcheck(rt.api.profileGetEvents(ph,&ids,&count),"profileGetEvents");
    read_events(read_events,ids,count,0);
    savejson(home/(gname+"_events.json"),stats);
    qcheck(rt.api.profileFree(ph),"profileFree");
}
"""


def executable():
    from scripts.run_universal_overlay import COMPILER,overlay_compile_command
    native=lab.c.ROOT/"native"
    bench=native/"teacher_v35_unified_bench.cpp"
    line='qcheck(rt.api.graphFinalize(graph, nullptr, nullptr), ("graphFinalize:" + gname).c_str());'
    body=bench.read_text(encoding="utf8")
    q.require(body.count(line)==1,"Review updated compiler before profiling")
    text=body.replace(line,FINALIZE)
    key=lab.c.key([text,q.digest(native/"quant_ffn.cpp"),q.digest(native/"qnn_dep_check.hpp"),
                   q.digest(native/"qnn_ion_shm.hpp")])
    home=lab.ROOT/"bin"/key[:20]
    home.mkdir(parents=True,exist_ok=True)
    source=home/"profile_compile.cpp"
    exe=home/"profile_compile.exe"
    if not exe.exists():
        source.write_text(text,encoding="utf8")
        subprocess.run(overlay_compile_command(COMPILER,source,exe),cwd=lab.c.ROOT,check=True)
    return exe


def estimate(w,spec,region,sdk):
    exe,env,lib=sdk
    src,cfg,nodes,ts=lab.graph(w,spec)
    kind="full" if region=="full" else "core" if region=="core" else "edges"
    pieces=lab.pieces(nodes,ts,kind)
    name=region if region!="full" else src.name
    ops,roles=pieces[name]
    proto,=cfg["graphs"]
    cfg["graphs"]=[dict(proto,name=name,graph="graphs/"+name)]
    token=lab.c.key([cfg,ops,ts,lab.c.graph_key(src),lab.c.identity(exe,lib)])
    out=lab.ROOT/str(w)/"estimate"/region/spec
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"profile.json").is_file() or q.read(out/"profile.json")["key"]!=token:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            home=Path(tmp)
            lab.g.emit(src,home/"graphs"/name,ops,ts,roles,q.read(src/"axis_scales.json"))
            q.save(home/"session.json",cfg)
            print("Profile",w,region,spec,flush=True)
            q.invoke(exe,home,["--compile-multi"],out/"profile.log",env,timeout=7200)
            events=q.read(home/(name+"_events.json"))
            q.save(out/"profile.json",dict(key=token,events=events,
                  htp=q.read(home/"compile.json")["compiled_htp"][name]))
    print(w,region,spec,[(e["type"],e["value"]) for e in q.read(out/"profile.json")["events"]
                         if 2006<=e["type"]<=2016][:16],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("region",choices=("core","entry","exit","full"))
    p.add_argument("specs",nargs="+")
    p.add_argument("--widths",type=int,nargs="+",default=list(lab.HEIGHT),choices=lab.HEIGHT)
    p.add_argument("--jobs",type=int,choices=range(1,7),default=2)
    a=p.parse_args()
    sdk=(executable(),*lab.c.tools()[1:])
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs=[pool.submit(estimate,w,s,a.region,sdk) for s in dict.fromkeys(a.specs)
              for w in dict.fromkeys(a.widths)]
        for job in jobs:
            job.result()
