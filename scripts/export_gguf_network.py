"""One-time offline conversion of the stock calibrated 1x Preset A/B graphs."""
import json
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

from scripts.gguf_swin import text
from scripts import probe_geniex as gx


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Writer:
    def __init__(self, stream):
        self.stream = stream
        self.names = set()
        self.header = bytearray()

    def put(self, key, values, dtype="<f4"):
        array = np.asarray(values, dtype=dtype, order="C")
        require(key not in self.names and 1 <= array.ndim <= 3 and np.isfinite(array).all(), key)
        self.names.add(key)
        kind = {"<f2":1, "<f4":0, "<i4":26}[dtype]
        self.header += text(key) + struct.pack("<I", array.ndim)
        for n in reversed(array.shape):
            self.header += struct.pack("<Q", n)
        self.header += struct.pack("<IQ", kind, self.stream.tell())
        self.stream.write(array.tobytes())
        self.stream.write(bytes(-self.stream.tell() % 32))

    def finish(self, path, preset, steps):
        import shutil
        header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(self.names), 2))
        for key,value in [("general.architecture","hexen-full-"+preset),
                          ("hexen.steps",json.dumps(steps,separators=(",",":")))]:
            header += text(key) + struct.pack("<I", 8) + text(value)
        header += self.header
        header += bytes(-len(header) % 32)
        self.stream.seek(0)
        with path.open("xb") as f:
            f.write(header)
            shutil.copyfileobj(self.stream, f, 4<<20)


def export(bundle, preset, width, path):
    root = bundle / f"graphs/g_{width}"
    tensors = [line.split() for line in (root/"tensors.txt").read_text().splitlines()]
    ts = {a[0]:a for a in tensors}
    ops = json.loads((root/"graph.json").read_bytes())
    by_name = {o["name"]:o for o in ops}
    axes = json.loads((root/"axis_scales.json").read_bytes())
    last = {"a":70,"b":30}[preset]
    require(tensors[-1][0] == f"b{last}_end", "Wrong preset")
    used = set()
    steps = []

    def shape(key):
        return tuple(map(int,ts[key][7:-1]))

    def read(name):
        t = ts[name]
        require(t[1]=="3" and t[-1]==f"weights/{name}.bin" and re.fullmatch(r"\w+",name), name)
        used.add(name)
        dtype = ("i" if t[3]=="1" else "u") + str(max(1,int(t[2])//8))
        raw = np.fromfile(root/t[-1],"<"+dtype).reshape(shape(name))
        if t[2]=="4":
            require(raw.min() >= -8 and raw.max() <= 7, "Expected unpacked signed W4")
        if name.endswith("_b"):
            require(not raw.any() and t[5]=="0", name)
            return raw
        if name in axes:
            require(axes[name]["axis"]==3 and t[5]=="0", name)
            scale = np.asarray(axes[name]["scales"],np.float32)
            require(scale.shape==(raw.shape[-1],) and (scale>0).all(), name)
        else:
            scale = float(t[4])
        return (raw.astype(np.float32)-int(t[5]))*scale

    def linear(name, key):
        w = read(name+"_w")
        require(w.shape[:2]==(1,1) and not read(name+"_b").any(), "Expected bias-free pointwise projection "+name)
        groups = next((p["value"] for p in by_name[name+"_c"]["params"] if p["name"]=="group"),1)
        require(groups==(8 if name.endswith(("_sq0","_sq2")) else 1), "Unexpected groups")
        f.put(key, w[0,0].T, "<f2")

    def mask_map(name, idx):
        a = idx.reshape(-1)
        f.put(name+".idx", np.maximum(a,0), "<i4")
        if np.any(a<0):
            f.put(name+".valid", (a>=0).reshape(-1,1))
            return True
        return False

    def block(b):
        name = f"b{b:02d}"
        _,h,w,c = shape(name+"_fadd")
        vit = name+"_tmp" in ts
        grouped = name+"_sa_w" in ts
        gelu = name+"_act_gelu" in by_name
        require(c in (32,64,128,256,512,1024) and vit==(c==1024) and grouped==(c==512), name)
        require(gelu or name+"_act_sw" in by_name, "Activation "+name)
        f.put(name+".fs",read(name+"_fsc").flatten())
        if grouped:
            for key in ("sa","sq0","sq2","w3"):
                linear(name+"_"+key, name+"."+key)
        else:
            linear(name+"_w1",name+".up")
            linear(name+("_w23" if name+"_w23_w" in ts else "_w2"),name+".down")
        for key in "qkv":
            linear(name+"_"+key,name+"."+key)
        if b==last:
            linear(name+"_skhd",name+".sk")
            linear(name+"_prhd",name+".out")
        else:
            f.put(name+".as",read(name+"_asc").flatten())
            linear(name+"_proj",name+".out")
        heads = c//32
        step = dict(op="block",key=name,w=w,h=h,c=c,gelu=gelu,vit=vit,final=b==last)
        if vit:
            beta = read(name+"_tmp").flatten()
        else:
            pads = [p["values"] for label,o in by_name.items()
                    if label.startswith(name+"_") and o["type"]=="Pad"
                    for p in o["params"] if p["name"]=="pad_amount"]
            amounts = pads[0] if pads else [0]*8
            require(all(a==amounts for a in pads) and amounts[:2]+amounts[-2:]==[0]*4,name)
            top,bottom,left,right = amounts[2:6]
            grid = np.pad(np.arange(h*w).reshape(h,w),((top,bottom),(left,right)),constant_values=-1)
            ph,pw = grid.shape
            packed = grid.reshape(ph//8,8,pw//8,8).transpose(0,2,1,3).flatten()
            step["masked"] = mask_map(name,packed)
            step["count"] = len(packed)
            inverse = np.empty(h*w,np.int32)
            inverse[packed[packed>=0]] = np.flatnonzero(packed>=0)
            f.put(name+".inverse",inverse,"<i4")
            temps = {}
            for label,op in by_name.items():
                if not label.startswith(name+"_") or op["type"]!="Softmax":
                    continue
                m = re.fullmatch(r"b\d+_(?:h(\d+)(?:s\d+)?_)?pr(\d*)",label)
                require(m is not None,label)
                j = int(m[1] or m[2] or 0)
                value = next(p["value"] for p in op["params"] if p["name"]=="beta")
                require(temps.setdefault(j,value)==value,label)
            beta = np.asarray([temps[j] for j in range(heads)],np.float32)
            masks = np.stack([read(name+f"_pb{j}").reshape(64,64)*beta[j] for j in range(heads)])
            f.put(name+".mask",masks,"<f2")
        require(len(beta)==heads,name)
        f.put(name+".temperature",np.repeat(beta,32))
        steps.append(step)

    with tempfile.TemporaryFile(dir=path.parent) as stream:
        f = Writer(stream)
        levels = []
        for o in ops:
            key = o["name"]
            if o["type"]=="PoolAvg2d":
                _,h,w,c = shape(tensors[o["inputs"][0]][0])
                level = len(levels)
                levels.append((h,w,c))
                label = f"pool{level}"
                down = f"down{level-1}"
                _,oh,ow,_ = shape(down+"_c" if level else key)
                base = np.arange(h*w).reshape(h,w)
                require(h%2==w%2==0 and oh>=h//2 and ow>=w//2,label)
                for i in range(4):
                    idx = np.pad(base[i//2::2,i%2::2],((0,oh-h//2),(0,ow-w//2)),constant_values=-1)
                    f.put(label+str(i),np.maximum(idx,0).ravel(),"<i4")
                f.put(label+".scale",np.where(idx>=0,0.25,0).reshape(-1,1))
                if level:
                    linear(down,label+".down")
                steps.append(dict(op="pool",key=label,level=level,w=ow,h=oh,c=c))
            elif key.endswith("_madd"):
                name = key.split("_")[0]
                h,w,c = levels.pop()
                _,sh,sw,_ = shape(tensors[by_name[name+"_up"]["inputs"][0]][0])
                if name!="m"+str(last):
                    linear("up"+name[1:],name+".up")
                f.put(name+".scale",read(name+"_msc").flatten())
                idx = np.arange(sh*sw).reshape(sh,sw).repeat(2,0).repeat(2,1)[:h,:w]
                require(idx.shape==(h,w),name)
                f.put(name+".idx",idx.flatten(),"<i4")
                steps.append(dict(op="merge",key=name,w=w,h=h,c=c,project=name!="m"+str(last)))
            elif key.endswith("_fskip"):
                block(int(key[1:3]))
        require(not levels and len(steps)==last+12, "Incomplete network")
        remaining = {t[0] for t in tensors if t[1]=="3"}-used
        require(not remaining, f"Unexpected static parameters {sorted(remaining)[:5]}")
        f.finish(path,preset,steps)
