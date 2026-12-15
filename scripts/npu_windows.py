"""C32 Swin specialization. Commute pointwise QKV through the window permutation."""
from copy import deepcopy

from scripts.npu_ffn import check, shape


def specialize(nodes, ts, block, mode, src):
    from scripts.tune_npu_strips import inspect_block, layout, OPS
    if mode == "restore":
        restore_interior(nodes, ts, block)
        return
    check(mode in ("strip", "field", "spatial"), "Unknown QKV layout")
    first, end, heights, width = inspect_block(nodes, ts, block)
    start = next(i for i, n in enumerate(nodes) if n["name"] == block + "_q_c")
    body = nodes[start:start+5]
    check([n["name"] for n in body] == [block+"_"+x for x in ("q_c","k_c","v_c","qn0","kn0")],
          "Unexpected projection order")
    x = body[0]["inputs"][0]
    out = [n["outputs"][0] for n in body]
    source = [out[3], out[4], out[2]]
    pads = nodes[start+5:first]
    for n in body[:3]:
        data, w, b = n["inputs"]
        attrs = {p["name"]:p.get("values",p.get("value")) for p in n["params"]}
        check(n["type"] == "Conv2d" and data == x and shape(ts[w]) == (1,1,32,32)
              and attrs["stride"] == [1,1] and attrs["group"] == 1 and attrs["pad_amount"] == [0]*4,
              "Expected shared pointwise QKV")
        if pads:
            check(ts[b][1] == "3" and ts[b][5] == "0" and not any((src/ts[b][-1]).read_bytes()),
                  "Padding cannot cross nonzero bias")
    for n, i in zip(body[3:], out):
        check(n["type"] == "L2Norm" and n["inputs"] == [i] and n["params"][0]["value"] == 3
              and n["params"][1]["value"] > 0, "Expected per-channel-vector norm")
    new = []

    def emit(template, suffix, inputs, proto, dims):
        n = deepcopy(template)
        name = block + "_" + suffix
        n.update(name=name, inputs=inputs, outputs=[len(ts)])
        t = ts[proto].copy()
        t[0], t[1], t[7:11], t[-1] = name, "0", list(map(str,dims)), "-"
        ts.append(t)
        new.append(n)
        return len(ts)-1

    if pads:
        check(len(pads) == 3 and all(p["type"] == "Pad" and p["params"] == pads[0]["params"]
              and p["inputs"] == [i] and ts[i][2:7] == ts[p["outputs"][0]][2:7]
              for p,i in zip(pads,source)) and pads[0]["params"][0]["value"] == 0
              and pads[0]["params"][2]["value"] == 0, "Only equal zero padding can move")
        x = emit(pads[0],"input_pad",[x],x,shape(ts[pads[0]["outputs"][0]]))
    check(shape(ts[x]) == (1,sum(heights)*8,width*8,32), "Wrong padded geometry")
    expected = [p["outputs"][0] for p in pads] if pads else source

    def project(z, rows, tag):
        dims = layout(rows,width)
        if mode != "spatial":
            for j in (3,4,5):
                z = emit(nodes[first+j],tag+str(j),[z],z,dims[j])
        ids = {body[0]["inputs"][0]:z}
        for n, i in zip(body, out):
            ids[i] = emit(n,tag+n["name"],[ids[n["inputs"][0]],*n["inputs"][1:]],i,shape(ts[z]))
        return [ids[i] for i in source]

    whole = project(x,sum(heights),"full") if mode == "field" else None
    pos = 0
    for k, rows in enumerate(heights):
        offset = first + k*len(OPS)
        strip = nodes[offset:offset+len(OPS)]
        check([s["inputs"][0] for s in strip[:3]] == expected, "Wrong strip sources")
        if whole:
            for j,i in enumerate(whole):
                cut = deepcopy(strip[j])
                cut["inputs"] = [i]
                cut["params"][0]["values"][3:8] = [pos*width,(pos+rows)*width,1,0,64]
                cut["outputs"] = strip[5+3*j]["outputs"]
                cut["name"] = ts[cut["outputs"][0]][0]
                new.append(cut)
        else:
            tag = f"part{k}_"
            z = emit(strip[0],tag+"slice",[x],x,layout(rows,width)[0])
            values = project(z,rows,tag)
            if mode == "spatial":
                for j, i in enumerate(values):
                    strip[3+j*3]["inputs"] = [i]
                new.extend(strip[3:12])
            else:
                strip[12]["inputs"] = values[:2]
                strip[15]["inputs"][1] = values[2]
        new.extend(strip[12:])
        pos += rows
    nodes[start:end] = new


def verify(nodes, ts, block, rows, width):
    """Exercise the exact index map and padding with nontrivial FP32 channels."""
    import numpy as np
    pads = next((n["params"][1]["values"] for n in nodes if n["name"] == block+"_q0pad"), [0]*8)
    h,w = sum(rows)*8,width*8
    rng = np.random.default_rng(43)
    f = rng.normal(size=(h-sum(pads[2:4]),w-sum(pads[4:6]),32)).astype("f")
    def pad(z):
        return np.pad(z, (pads[2:4],pads[4:6],(0,0)))
    def point(z):
        q = z - np.roll(z,2,axis=-1)
        return q / np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1.e-6)
    def pack(z):
        return z.reshape(-1,8,width,256).transpose(0,2,1,3).reshape(-1,64,32)
    split = np.cumsum(rows[:-1])*8
    check(np.array_equal(pack(pad(point(f))),np.concatenate([point(pack(z)) for z in np.split(pad(f),split)])),
          "Window projection commutation failed")

def restore_interior(nodes, ts, block):
    """Join attended interior windows once, retaining the original two edge strips."""
    from scripts.tune_npu_strips import inspect_block, layout, OPS
    first, end, heights, width = inspect_block(nodes, ts, block)
    check(len(heights) >= 4, "Need two interior strips")
    a, b = first + len(OPS), end - len(OPS)
    cat = nodes[end]
    mid = nodes[a:b]
    packed, body = [], []
    for i in range(0,len(mid),len(OPS)):
        region = mid[i:i+len(OPS)]
        for op in region[-3:]:
            check(ts[op["inputs"][0]][2:7] == ts[op["outputs"][0]][2:7],
                  "Cannot join across requantization")
        body.extend(region[:-3])
        packed.append(region[-4]["outputs"][0])
    rows = sum(heights[1:-1])
    dims = layout(rows,width)
    current = packed
    for i, template in enumerate([cat,*mid[-3:]]):
        op = deepcopy(template)
        name = block+"_interior_"+str(i)
        t = ts[packed[0]].copy()
        t[0],t[7:11] = name,list(map(str,dims[i-4]))
        op.update(name=name, inputs=current, outputs=[len(ts)])
        ts.append(t)
        body.append(op)
        current = op["outputs"]
    cat["inputs"][1:-1] = current
    nodes[a:b] = body


def interior_plans(block, heights, width):
    """Keep all border computations intact. Only repartition complete middle rows."""
    check(len(heights)>=4, "No interior strip pair")
    total = sum(heights[1:-1])
    plans = {"control":{}, "restore":{"windows":{block:"restore"}}}
    for step in range(2,min(384//width,total-1)+1):
        parts = [heights[0], *[min(step,total-i) for i in range(0,total,step)], heights[-1]]
        if parts != heights:
            plans[f"middle{step}"] = {block:parts}
    return plans
