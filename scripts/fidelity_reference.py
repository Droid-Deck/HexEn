"""FP64 local controls. Probabilities and inputs are taken from the same signed invocation."""
from pathlib import Path
import argparse
import numpy as np

from scripts import fidelity_c32 as graph, fidelity_control as c, fidelity_taps as taps
from scripts import fidelity_numbers as metrics
from scripts.fidelity_control import q


def windows(x,pad):
    top,bottom,left,right=pad
    x=np.pad(x,((top,bottom),(left,right),(0,0)))
    h,w,d=x.shape
    return x.reshape(h//8,8,w//8,8,d).transpose(0,2,1,3,4).reshape(-1,64,d)


def raster(y,pad,h,w):
    top,bottom,left,right=pad
    x=y.reshape((h+top+bottom)//8,(w+left+right)//8,8,8,-1).transpose(0,2,1,3,4)
    return x.reshape(h+top+bottom,w+left+right,-1)[top:top+h,left:left+w]


def read(directory,g,i,index=0):
    t=g.ts[i]
    bits,s,z=graph.encoding(t)
    p=directory/f"{index}-{t[0]}.out"
    return (np.fromfile(p,"<u"+str(bits//8)).reshape(graph.shape(t))[0].astype(np.float64)-z)*s


def operands(directory,g,b,index):
    site=g.site(b)
    pads=[graph.attrs(g.producer[i])["pad_amount"][2:6] for i in site["packed"] if g.producer[i]["type"]=="Pad"]
    pad,=pads or [[0]*4]
    y=read(directory,g,site["x"],index)
    probabilities=[read(directory,g,n["inputs"][0],index) for n in g.nodes if n["name"] in site["products"]]
    a=np.concatenate(probabilities)
    q.require(a.shape[:2]==windows(y,pad).shape[:2],"Unexpected window count")
    return site,pad,y,a


def requant(x,enc):
    bits,scale,z=enc
    rounded=np.rint(x/scale)+z
    clipped=np.clip(rounded,0,2**bits-1)
    return (clipped-z)*scale,int(np.count_nonzero(rounded!=clipped))


def folded(x,bits):
    cap=2**(bits-1)-1
    s=np.maximum(abs(x).max(axis=0 if bits==8 else None)/cap,1e-12)
    return np.rint(x/s)*s


def errors(x,y):
    d=y-x
    return dict(rms=float(np.sqrt(np.mean(d*d))),peak=float(abs(d).max()),bias=float(d.mean()))


def analyze(directory,g,b,index,ranges=None):
    site,pad,y,a=operands(directory,g,b,index)
    h,w,_=y.shape
    def mix(z):
        return raster(a@windows(z,pad),pad,h,w)
    def take(i):
        return read(directory,g,i,index)
    v=site["v"]["outputs"][0]
    p=site["proj"]["outputs"][0]
    m=site["m"]
    f=site["w"]@m
    target=mix(y@site["w"])@m
    ay=mix(y)
    actual=take(p)
    enc=graph.encoding(g.ts[p])
    residual=take(site["end"]["inputs"][1])
    x0=y@site["w"]
    xq,clipped=requant(x0,graph.encoding(g.ts[v]))
    stats=dict(pad=pad,windows=len(a),qk="fixed deployed probability operand",value=metrics.tensor(x0,take(v)),
        value_clipping_simulated=clipped,stock=errors(target,actual),
        projection=metrics.tensor(target,actual),probability_mass_error=float(abs(a.sum(-1)-1).max()),
        rounding="nearest even + saturation, simulator only",encoding=enc,variants={},
        ranges=dict(ay=float(abs(ay).max()),y=float(abs(y).max()),narrow=float(abs(y@f).max())))
    q.require(np.allclose(target,ay@f,rtol=1e-10,atol=1e-10),"V4 proof failed")
    stats["fp64"]=errors(target,ay@f)
    stats["value_only"]=errors(target,mix(xq)@m)
    stats["actual_value_only"]=errors(target,mix(take(v))@m)
    frozen=graph.bound(g.ts[site["x"]])
    for bits in (8,16):
        for precision in (8,16):
            for name,radius in [("frozen",frozen),("calibrated",ranges["y"] if ranges else frozen)]:
                if name=="calibrated" and not ranges:
                    continue
                sym=graph.symmetric(precision,radius)
                source,c1=requant(y,sym)
                product,c2=requant(mix(source),sym)
                pred,c3=requant(product@folded(f,bits),enc)
                label=f"V4-W{bits}A{precision}-{name}"
                stats["variants"][label]=dict(**errors(target,pred),clips=[c1,c2,c3],
                                                 reference="fixed-probability FP64")
    # Bound a compensated diagonal and evaluate the identity separately.
    ratio=np.sqrt(np.maximum(abs(m).max(axis=1),1e-8)/np.maximum(abs(x0).max(axis=(0,1)),1e-8))
    for tag,t in [("identity",np.ones(32)),("balanced",np.clip(ratio,.5,2.))]:
        x,c1=requant(x0*t,graph.encoding(g.ts[v]))
        pred,c2=requant(mix(x)@folded(m/t[:,None],int(g.ts[site["proj"]["inputs"][1]][2])),enc)
        stats[tag]=dict(**errors(target,pred),condition=float(t.max()/t.min()),clipped=[c1,c2],
                        diagnostic="per-frame upper bound, not calibration")
    if site["final"]:
        j=g.matrix(g.op[b+"_skhd_c"])
        total=target+y@j
        joint=y@np.hstack((f,j))
        proof={"V0":total,"V1":mix(x0@m)+y@j,"V2":mix(y@f)+y@j,
               "V3":mix(joint[:,:,:4])+joint[:,:,4:],"V4":ay@f+y@j,
               "V5":np.concatenate((ay,y),axis=2)@np.vstack((f,j))}
        stats["identities"]={k:errors(total,v) for k,v in proof.items()}
        q.require(all(r["peak"]<1e-9 for r in stats["identities"].values()),"Head proof")
        stats["raw_local"]=metrics.tensor(total,take(site["end"]["outputs"][0]))
        eps=graph.encoding(g.ts[site["end"]["outputs"][0]])[1]
        ratio=(abs(actual)+abs(residual))/np.maximum(abs(actual+residual),eps)
        stats["cancellation"]=dict(epsilon=eps,ratio_p99=np.percentile(ratio,99,axis=(0,1)).tolist(),
            max=float(ratio.max()),high_count=int((ratio>100).sum()),
            high_absolute=float(np.max(abs(actual-target)[ratio>100],initial=0.)))
        for tag,radius in [("joint",float(abs(joint).max())),("split",float(abs(joint[:,:,:4]).max()))]:
            left,c1=requant(joint[:,:,:4],graph.symmetric(16,radius))
            right,c2=requant(joint[:,:,4:],graph.symmetric(16,radius if tag=="joint" else float(abs(joint[:,:,4:]).max())))
            stats[tag]=dict(**errors(total,mix(left)+right),clips=[c1,c2],scope="per-frame ideal ranges")
        stats["independent"]={}
        z=windows(y@f,pad)
        for group in (1,2,4,8):
            # Last, partial group and a full production-width group.
            for simd in (False,True):
                picked=min(len(a),17)
                result=metrics.mix(a[:picked],z[:picked],group,simd)
                stats["independent"][f"{'V6' if simd else 'V7'}-{group}"]=errors(a[:picked]@z[:picked],result)
    if b=="b00":
        q.require(pad==[0]*4 and h%8==w%8==0,"Use separate key domains for a shifted pool")
        cells=np.arange(64).reshape(4,2,4,2).transpose(0,2,1,3).reshape(16,4)
        z=windows(x0,pad)
        full=windows(target+residual,pad)
        r=windows(residual,pad)[:,cells].mean(2)
        reference=full[:,cells].mean(2)
        grouped=a[:,cells]
        stats["pooled"]={k:errors(reference,v) for k,v in {
            "D1":(a@z)[:,cells].mean(2)@m+r,"D2":(grouped.mean(2)@z)@m+r,
            "D3":((grouped.sum(2)@z)@m)*.25+r}.items()}
        raw=take(g.id["b00_end"])
        pool=take(g.id["pool0_pool"])
        stats["pool_rounding"]=errors(raw.reshape(h//2,2,w//2,2,32).mean((1,3)),pool)
    return stats


def study(f,w,data,count=2):
    g=graph.Graph(c.bundle(f)/"graphs"/f"g_{w}")
    sites=[b for b,r in g.inventory().items() if r["eligible"]]
    calibration={}
    for split in ("calibration","validation"):
        frames=next(iter(data[split].values()))[:count]
        directory=taps.capture(f,w,frames,split)
        same=all(q.read(directory/"receipt.json")["matching"])
        rows={}
        for b in sites:
            rows[b]=[analyze(directory,g,b,i,calibration.get(b)) for i in range(len(frames))]
            if split=="calibration":
                calibration[b]={k:max(r["ranges"][k] for r in rows[b])*1.10 for k in ("y","ay","narrow")}
            print(f,w,b,split,"local RMS",rows[b][0]["stock"]["rms"],"taps match",same,flush=True)
        q.save(directory/"local.json",dict(clean_tap_match=same,sites=rows,calibration=calibration,
               scope="fixed deployed operands only",end_to_end_reference=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",required=True,type=Path)
    p.add_argument("--families",nargs="+",default=list("ba"))
    p.add_argument("--grid",type=int,default=384)
    p.add_argument("--count",type=int,default=2)
    args=p.parse_args()
    data=taps.player.split(args.frames_list)
    taps.player.validate_split(data)
    for f in args.families:
        study(f,args.grid,data,args.count)
