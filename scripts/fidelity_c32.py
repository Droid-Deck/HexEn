"""Experimental signed-QNN rewrites on a private staged graph only. Matrices use row vectors."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re

import numpy as np

from scripts import tune_npu_strips as q
from scripts.fidelity_control import key

require=q.require


def shape(t):
    return tuple(map(int,t[7:-1]))


def encoding(t):
    return int(t[2]),float(t[4]),int(t[5])


def bound(t):
    bits,s,z=encoding(t)
    return max(z,2**bits-1-z)*s


def symmetric(bits,radius):
    return bits,max(radius,1e-9)/((1<<(bits-1))-1),1<<(bits-1)


def encode(t,enc):
    t[2:6]=[str(enc[0]),"0",str(enc[1]),str(enc[2])]


def dims(t,d):
    t[6:-1]=[str(len(d)),*map(str,d)]


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def attrs(op):
    return {p["name"]:p.get("values",p.get("value")) for p in op["params"]}


class Graph:
    def __init__(self,src):
        self.src=Path(src)
        self.nodes,self.ts=q.load_graph(self.src)
        self.axes=q.read(self.src/"axis_scales.json")
        self.index()

    def index(self):
        self.op={o["name"]:o for o in self.nodes}
        self.id={t[0]:i for i,t in enumerate(self.ts)}
        self.uses=defaultdict(list)
        self.producer={}
        for op in self.nodes:
            for i in op["inputs"]:
                self.uses[i].append(op)
            for i in op["outputs"]:
                self.producer[i]=op
        require(len(self.op)==len(self.nodes) and len(self.id)==len(self.ts),"Duplicate names")

    def weight(self,i):
        t=self.ts[i]
        bits,s,z=encoding(t)
        require(t[1]=="3" and bits in (8,16,32),"Unsupported static tensor")
        typ=("<i" if int(t[3]) else "<u")+str(bits//8)
        data=np.fromfile(self.src/t[-1],typ).reshape(shape(t)).astype(np.float64)
        if t[0] in self.axes:
            a=self.axes[t[0]]
            require(a["axis"]==data.ndim-1 and not any(a["offsets"]),"Unrecognized per-axis weights")
            s=np.array(a["scales"])
        return (data-z)*s

    def matrix(self,op):
        x,w,b=op["inputs"]
        p=attrs(op)
        require(op["type"]=="Conv2d" and p["stride"]==[1,1] and p["group"]==1 and
                not any(p["pad_amount"]) and shape(self.ts[w])[:2]==(1,1),"Not pointwise")
        require(not self.weight(b).any(),"Nonzero bias requires explicit border correction")
        return self.weight(w)[0,0]

    def walk(self,i,allowed,terminal):
        seen=set()
        ends=set()
        def visit(t):
            if t in seen:
                return
            seen.add(t)
            require(self.ts[t][1]=="0" and self.uses[t],"Exposed or dead intermediate")
            for op in self.uses[t]:
                if terminal(op,t):
                    ends.add(op["name"])
                else:
                    require(op["type"] in allowed,"Side consumer "+op["name"])
                    if op["type"]=="Pad":
                        require(attrs(op).get("pad_constant_value")==0,"Nonzero padding")
                    visit(op["outputs"][0])
        visit(i)
        return seen,ends

    def site(self,b):
        v=self.op[b+"_v_c"]
        w=self.matrix(v)
        require(w.shape==(32,32),"Not single-head C32")
        x=v["inputs"][0]
        for part in ("q","k"):
            op=self.op[b+"_"+part+"_c"]
            require(op["inputs"][0]==x and self.matrix(op).shape==(32,32),"Unmatched Q/K projection")
            norm=self.op[b+"_"+part+"n0"]
            require(norm["type"]=="L2Norm" and norm["inputs"]==op["outputs"] and
                    attrs(norm)["axis"]==3,"Unrecognized normalization")
        packed,products=self.walk(v["outputs"][0],{"Pad","Reshape","Transpose","StridedSlice"},
                                 lambda o,i:o["type"]=="MatMul" and o["inputs"][1]==i)
        expected={o["name"] for o in self.nodes if o["name"].startswith(b+"_") and o["name"].endswith("_at")}
        require(products==expected and products,"Incomplete head coverage")
        after=set()
        outputs=set()
        for name in products:
            op=self.op[name]
            a,values=op["inputs"]
            prob=self.producer[a]
            dims_a=shape(self.ts[a])
            require(re.fullmatch(b+r"_h0(?:s\d+)?_at",name) and prob["type"]=="Softmax"
                    and attrs(prob)["axis"]==3 and dims_a[0]==1 and dims_a[-2:]==(64,64)
                    and shape(self.ts[values])==(*dims_a[:-1],32) and not op["params"],
                    "Unexpected attention geometry")
            require(not any(self.op[n]["type"]=="MatMul" and n.endswith("_at") and "_h1" in n
                            for n in self.op if n.startswith(b+"_")),"Multi-head")
            ids,end=self.walk(op["outputs"][0],{"Reshape","Transpose","Concat","StridedSlice","Convert"},
                              lambda o,i:o["type"]=="Conv2d" and o["inputs"][0]==i)
            after.update(ids)
            outputs.update(end)
        require(len(outputs)==1,"Multiple post projections")
        proj=self.op[next(iter(outputs))]
        m=self.matrix(proj)
        require(m.shape in ((32,32),(32,4)),"Unexpected projected width")
        end=self.op[b+"_end"]
        require(end["type"]=="ElementWiseAdd","Unknown residual")
        branch=proj["outputs"][0]
        if branch not in end["inputs"]:
            conv,=self.uses[branch]
            require(conv["type"]=="Convert","Unsupported output transform")
            branch=conv["outputs"][0]
        require(branch in end["inputs"],"Projection does not feed residual")
        if m.shape[1]==4:
            j=self.op[b+"_skhd_c"]
            z=j["inputs"][0]
            require(self.matrix(j).shape==(32,4) and j["outputs"][0] in end["inputs"]
                    and (z==x or (self.producer[z]["type"]=="Convert" and self.producer[z]["inputs"]==[x])),
                    "Independent residual source")
            require(self.uses[j["outputs"][0]]==[end] and self.uses[branch]==[end],"Head side consumer")
        return dict(v=v,w=w,x=x,products=sorted(products),packed=packed,after=after,proj=proj,m=m,
                    final=m.shape[1]==4,end=end)

    def inventory(self):
        rows={}
        for b in sorted({o["name"].split("_")[0] for o in self.nodes if re.match(r"b\d+_",o["name"])}):
            if b+"_v_c" not in self.op:
                rows[b]=dict(eligible=False,reason="no independent V projection")
                continue
            v=self.op[b+"_v_c"]
            if shape(self.ts[v["inputs"][1]])[-2:]!=(32,32):
                rows[b]=dict(eligible=False,reason="not single-head C32")
                continue
            try:
                site=self.site(b)
                x=self.ts[site["x"]]
                rows[b]=dict(eligible=True,shape=shape(x),final=site["final"],source=x[0],
                    encoding=encoding(x),weight_sha=digest(site["w"]),out_sha=digest(site["m"]),
                    folded_sha=digest(site["w"]@site["m"]),saved_macs=math.prod(shape(x)[:-1])*1024,
                    shifted=any(self.producer[i]["type"]=="Pad" for i in site["packed"]),
                    products=len(site["products"]),consumers=[n["name"] for n in self.uses[site["end"]["outputs"][0]]])
            except (KeyError,ValueError,IndexError) as error:
                rows[b]=dict(eligible=False,reason=str(error))
        return rows

    def new(self,name,proto,d=None,enc=None):
        require(name not in self.id,"Duplicate tensor "+name)
        t=self.ts[proto].copy()
        t[0]=name
        t[1]="0"
        t[-1]="-"
        if d:
            dims(t,d)
        if enc:
            encode(t,enc)
        idx=len(self.ts)
        self.ts.append(t)
        self.id[name]=idx
        return idx

    def static(self,name,data,bits,scales,axis,signed=True,zp=0):
        t=[name,"3",str(bits),str(int(signed)),str(float(np.max(scales))),str(zp),"0","weights/"+name+".bin"]
        dims(t,data.shape)
        require(name not in self.id and not (self.src/t[-1]).exists(),"Already rewritten")
        data.tofile(self.src/t[-1])
        if axis is not None:
            self.axes[name]=dict(axis=axis,scales=list(map(float,scales)),offsets=[0]*len(scales))
        self.id[name]=len(self.ts)
        self.ts.append(t)
        return self.id[name]

    def projection(self,name,proto,x,matrix,bits,output):
        require(bits in (8,16),"Unsupported precision")
        cap=2**(bits-1)-1
        per_axis=bits==8
        s=np.maximum(np.max(abs(matrix),axis=0 if per_axis else None)/cap,1.e-12)
        raw=np.clip(np.rint(matrix/s),-cap,cap).astype("<i"+str(bits//8))
        wt=self.static(name+"_w",raw[None,None],bits,s,3 if per_axis else None)
        bias=self.static(name+"_b",np.zeros(matrix.shape[-1],"<i4"),32,
                         s*float(self.ts[x][4]),0 if per_axis else None)
        return dict(name=name,type="Conv2d",inputs=[x,wt,bias],outputs=[output],params=deepcopy(proto["params"]))

    def permute_width(self,site,width,before,after):
        for i in site["packed"]|site["after"]:
            op=self.producer[i]
            t=self.ts[i]
            d=list(shape(t))
            require(d[-1] in (32,256),"Non-C32 value lane")
            d[-1]=d[-1]//32*width
            dims(t,d)
            enc=before if i in site["packed"] else after
            if op["type"]=="Convert" and int(t[2])!=enc[0]:
                enc=symmetric(int(t[2]),enc[1]*(2**(enc[0]-1)-1))
            encode(t,enc)
            if op["type"]=="StridedSlice":
                bounds=op["params"][0]["values"]
                require(bounds[-3:]==[0,32,1],"Partial channel slice")
                bounds[-2]=width

    def rewrite(self,b,formula="V4",width=4,wbits=None,radius=None):
        self.index()
        require(formula in ("V1","V2","V3","V4","V5") and width in (4,8,16,32),"Bad variant")
        site=self.site(b)
        v,proj,x,end=site["v"],site["proj"],site["x"],site["end"]
        require(formula=="V4" or site["final"],"Only V4 applies to ordinary blocks")
        require(b+"_fold" not in self.op,"Cannot reapply a fold")
        w,m=site["w"],site["m"]
        f=w@m
        vid=v["outputs"][0]
        site["original_enc"]=encoding(self.ts[vid])
        value_bits=int(self.ts[vid][2])
        bits=wbits or int(self.ts[proj["inputs"][1]][2])
        tag=b+"_"+formula.lower()
        start,finish=[],[]
        skip=self.op.get(b+"_skhd_c")
        def op(name,kind,inputs,out,params=None):
            return dict(name=tag+name,type=kind,inputs=inputs,outputs=[out],params=params or [])
        def slice4(name,z,offset,enc,container):
            d=shape(self.ts[z])
            out=self.new(tag+name,z,(*d[:-1],4),enc)
            bounds=[a for n in d[:-1] for a in (0,n,1)]+[offset,offset+4,1]
            container.append(op(name,"StridedSlice",[z],out,[dict(name="ranges",shape=[4,3],values=bounds,kind="tensor_i32")]))
            return out
        # The right operand is symmetric on HTP. For V4 each output is
        # a convex combination of Y, including zero padding at shifted edges.
        remove={v["name"],proj["name"]}
        path=proj["inputs"][0]
        if formula in ("V4","V5"):
            radius=radius or bound(self.ts[x])
            self.permute_width(site,32,symmetric(value_bits,radius),symmetric(value_bits,radius))
            start.append(op("_sym","Convert",[x],vid))
            if formula=="V4":
                finish.append(self.projection(b+"_fold",proj,path,f,bits,proj["outputs"][0]))
            else:
                j=self.matrix(skip)
                y=skip["inputs"][0]
                enc=encoding(self.ts[path])
                d=shape(self.ts[y])
                yy=self.new(tag+"_y",y,enc=enc)
                joint=self.new(tag+"_join",path,(*d[:-1],64))
                finish.extend([op("_y","Convert",[y],yy),
                               op("_join","Concat",[path,yy],joint,[dict(name="axis",value=3,kind="uint")]),
                               self.projection(b+"_fold",proj,joint,np.vstack([f,j]),bits,end["outputs"][0])])
                remove.update((skip["name"],end["name"]))
        else:
            # Derive an independent pre-attention C4 range. The frozen
            # post-projection range is also a lower bound on this screen.
            radius=radius or max(bound(self.ts[proj["outputs"][0]]),bound(self.ts[skip["outputs"][0]]))
            enc=symmetric(value_bits,radius)
            self.permute_width(site,width,enc,enc)
            data=x
            if formula=="V1":
                vprod=self.new(tag+"_v",x,enc=site["original_enc"])
                start.append(dict(v,name=tag+"_original",outputs=[vprod]))
                data=vprod
                f=m
            elif formula=="V3":
                data=skip["inputs"][0]
                remove.add(skip["name"])
                features=np.hstack([f,self.matrix(skip)])
                wide=self.new(tag+"_c8",data,(*shape(self.ts[data])[:-1],8),symmetric(int(self.ts[data][2]),radius))
                start.append(self.projection(b+"_fold",proj,data,features,bits,wide))
                left=slice4("_left",wide,0,encoding(self.ts[wide]),start)
                right=slice4("_right",wide,4,encoding(self.ts[wide]),start)
                start.append(op("_residual","Convert",[right],skip["outputs"][0]))
                if width==4:
                    start.append(op("_values","Convert",[left],vid))
                else:
                    pads=[0,0]*3+[0,width-4]
                    padded=self.new(tag+"_padded",left,(*shape(self.ts[left])[:-1],width))
                    start.extend([op("_pad","Pad",[left],padded,[
                        dict(name="scheme",value=0,kind="uint"),dict(name="pad_amount",values=pads,shape=[4,2],kind="tensor_u32"),
                        dict(name="pad_constant_value",value=0.,kind="float")]),op("_values","Convert",[padded],vid)])
            if formula!="V3":
                if value_bits==8 and bits==16:
                    data16=self.new(tag+"_x16",data,enc=symmetric(16,bound(self.ts[data])))
                    start.append(op("_x16","Convert",[data],data16))
                    data=data16
                padded=np.pad(f,((0,0),(0,width-4)))
                y=vid if int(self.ts[data][2])==value_bits else self.new(tag+"_premix",vid,enc=symmetric(16,radius))
                start.append(self.projection(b+"_fold",proj,data,padded,bits,y))
                if y!=vid:
                    start.append(op("_values","Convert",[y],vid))
            if width>4:
                path=slice4("_trim",path,0,encoding(self.ts[path]),finish)
            finish.append(op("_out","Convert",[path],proj["outputs"][0]))
        ops=[]
        for node in self.nodes:
            if node is v:
                ops.extend(start)
            if node is proj:
                ops.extend(finish)
            if node["name"] not in remove:
                ops.append(node)
        self.nodes=ops
        return dict(block=b,formula=formula,removed=sorted(remove),added=[n["name"] for n in start+finish],
                    folded=digest(f),value_bits=value_bits,range=radius,wbits=bits,source="dequantized",
                    width=32 if formula in ("V4","V5") else width)

    def write(self):
        # Keep only live output dependencies including both skip paths.
        required={i for i,t in enumerate(self.ts) if t[1]=="2"}
        live=[]
        for op in reversed(self.nodes):
            if required.intersection(op["outputs"]):
                live.append(op)
                required.update(op["inputs"])
        self.nodes=live[::-1]
        ready={i for i in required if self.ts[i][1] in ("1","3")}
        renumber={i:j for j,i in enumerate(sorted(required))}
        for n in self.nodes:
            require(ready.issuperset(n["inputs"]),f"Invalid dependencies at {n['name']}")
            ready.update(n["outputs"])
            for field in ("inputs","outputs"):
                n[field]=[renumber[i] for i in n[field]]
        self.ts=[self.ts[i] for i in sorted(required)]
        self.index()
        require(len(self.nodes)<8000 and any(t[1]=="2" for t in self.ts),"Invalid graph budget or output")
        q.save(self.src/"graph.json",self.nodes)
        (self.src/"tensors.txt").write_text("".join(" ".join(t)+"\n" for t in self.ts),encoding="utf8")
        q.save(self.src/"axis_scales.json",{k:v for k,v in self.axes.items() if k in self.id})
        return len(self.nodes)
