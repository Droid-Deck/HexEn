"""Local Preset A block 0 FFN input for the GGML diagnostic, never part of the overlay."""
from pathlib import Path
import tempfile
import numpy as np

from scripts.tune_npu_strips import features, read, require, save, invoke


def load_block(bundle):
    manifest = read(bundle / "unified_manifest.json")
    require(manifest["preset"] == "preset-a", "Select the stock Preset A ladder")
    info, = [g for g in manifest["graphs"] if g["name"] == "g_512"]
    require(info["field"] == [512, 288] and info["weights_file"] == "weights_g_512.bin",
            "Expected the A512 input pack")
    root = bundle / "graphs/g_512"
    graph = read(root / "graph.json")[:6]
    tensors = [line.split() for line in (root / "tensors.txt").read_text().splitlines()[:12]]
    axes = read(root / "axis_scales.json")
    names = "b0_in b00_fsc b00_fskip b00_w1_w b00_w1_b b00_w1_c b00_act_sig b00_act_sw b00_w2_w b00_w2_b b00_w2_c b00_fadd".split()
    require([t[0] for t in tensors] == names, "Unexpected block 0 tensor layout")
    expected = [("ElementWiseMultiply",[0,1],[2]), ("Conv2d",[0,3,4],[5]), ("Sigmoid",[5],[6]),
                ("ElementWiseMultiply",[5,6],[7]), ("Conv2d",[7,8,9],[10]), ("ElementWiseAdd",[10,2],[11])]
    require([(x["type"],x["inputs"],x["outputs"]) for x in graph] == expected,
            "Expected a scaled skip and two pointwise convolutions")
    blobs = {}
    for t in tensors:
        if t[1] == "3":
            require(t[-1] == f"weights/{t[0]}.bin", "Unexpected static tensor path")
            blobs[t[0]] = (root / t[-1]).read_bytes()
    for idx in (4,9):
        require(not any(blobs[tensors[idx][0]]), "Nonzero bias requires a different graph")
    return info, graph, tensors, axes, blobs


def weights(t, axes, blobs, width, channels):
    """Convert HWIO signed bytes and per-output scales to GGML output-major FP16."""
    name = t[0]
    spec = axes[name]
    require(t[2:4] == ["8","1"] and t[5] == "0" and
            list(map(int,t[7:11])) == [1,1,width,channels] and spec["axis"] == 3,
            "Expected symmetric per-output W8")
    scales = np.array(spec["scales"], dtype=np.float32)
    require(scales.shape == (channels,) and np.all(scales>0), "Invalid channel scales")
    w = np.frombuffer(blobs[name], dtype=np.int8).reshape(width,channels)
    return np.ascontiguousarray((w*scales).T, dtype="<f2")


def decode(q, tensor):
    require(tensor[2:4] == ["16","0"], "Expected unsigned 16-bit activations")
    return (q.astype(np.float32)-int(tensor[5]))*float(tensor[4])


def qnn_reference(bundle, graph, tensors, axes, blobs, q, tmp):
    """Run the corresponding six U16 operations as an isolated subgraph on V81."""
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from scripts.profile_npu_attention import infer
    sdk = resolve_runtime_sdk()[0]
    if sdk is None:
        raise RuntimeError("Install QAIRT for the optional QNN comparison")
    exe, env = ensure_unified_compiler(sdk), sdk_htp_environment(sdk)
    root = tmp / "graphs/g_512"
    (root/"weights").mkdir(parents=True)
    width = 512 if len(q)%512 == 0 else 32
    lines = []
    for t in tensors:
        row = t.copy()
        if row[1] == "3":
            (root/row[-1]).write_bytes(blobs[row[0]])
        else:
            require(row[7:10] == ["1","288","512"], "Unexpected block activation shape")
            row[8:10] = [str(len(q)//width),str(width)]
        if row[0] == "b00_fadd":
            row[1] = "2"
        lines.append(" ".join(row))
    (root/"tensors.txt").write_text("\n".join(lines)+"\n", encoding="ascii")
    save(root/"axis_scales.json", {k:v for k,v in axes.items() if k in blobs})
    save(root/"graph.json", graph)
    cfg = read(bundle/"session.json")
    cfg.pop("sdk", None)
    cfg["graphs"] = [{"name":"g_512","graph":"graphs/g_512","graph_options":{"opt_level":3,"dlbc":True}}]
    cfg["bench_chains"] = []
    cfg["graph_options"].update(rpc_polling_us=1000)
    save(tmp/"session.json", cfg)
    try:
        invoke(exe,tmp,["--compile-multi"],tmp/"compile.log",env,timeout=120)
        q.tofile(tmp/"band.in")
        out, = infer(exe,env,tmp,"g_512",[tmp/"band.in"],tmp/"out",tmp)
    except RuntimeError as exc:
        last = next((p for p in [tmp/"g_512_infer.log",tmp/"compile.log"] if p.exists()),None)
        detail = last.read_text(errors="replace")[-500:] if last else ""
        raise RuntimeError(f"V81 reference failed. {detail}") from exc
    return decode(np.fromfile(out,"<u2").reshape(q.shape),tensors[11])


def payload(bundle: Path, rows: int, frame: Path | None, compare_qnn: bool, work: Path):
    info, graph, ts, axes, blobs = load_block(bundle)
    w1 = weights(ts[3],axes,blobs,32,128)
    w2 = weights(ts[8],axes,blobs,128,32)
    scale = decode(np.frombuffer(blobs["b00_fsc"],"<u2"),ts[1]).reshape(32)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        tmp = Path(scratch)
        frames = None
        if frame is not None:
            frames = tmp / "list.txt"
            frames.write_text(str(frame.resolve(strict=True))+"\n", encoding="utf-8")
        # The final sample is the selected local frame or a fixed-seed stress pattern.
        for sample in features(bundle,info,frames):
            pass
        packed = np.frombuffer(sample,"<u2").reshape(-1,32)
        start = len(packed)//2
        band = packed[start:start+rows]
        preview = decode(packed[start-rows:start],ts[0])
        check = decode(band,ts[0])
        fields = [w1,w2,scale,preview,check]
        if compare_qnn:
            fields.append(qnn_reference(bundle,graph,ts,axes,blobs,band,tmp))
    require(all(np.isfinite(v).all() for v in fields), "Non-finite block data")
    return b"".join(v.astype("<f2" if i<2 else "<f4",copy=False).tobytes() for i,v in enumerate(fields))


def windows(x):
    """NHWC 512-wide image band to independent 8x8 windows, flattened in raster order."""
    return x.reshape(-1,8,64,8,32).transpose(0,2,1,3,4).reshape(-1,64,32)


def attention_reference(q, k, v, prior, beta):
    # The original graph scales the sum. A GGML mask added after scaling
    # must therefore contain beta * prior, not the unscaled prior.
    logits = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-2,-1) + prior) * beta
    scores = np.exp(logits-logits.max(axis=-1,keepdims=True))
    return ((scores/scores.sum(axis=-1,keepdims=True)) @ v.astype(np.float64)).astype("<f4")


def attention_payload(bundle, rows, frame, work):
    """Real A512 first-block QKV projections. Only the attention core is timed."""
    require(rows % 64 == 0 and 64 <= rows <= 8192, "Expected 1 to 128 complete windows")
    band_rows = ((rows+4095)//4096)*4096
    buf = payload(bundle,band_rows,frame,False,work)
    w1 = np.frombuffer(buf,"<f2",4096).reshape(128,32).astype(np.float32)
    w2 = np.frombuffer(buf,"<f2",4096,8192).reshape(32,128).astype(np.float32)
    skip = np.frombuffer(buf,"<f4",32,16384)
    x = np.frombuffer(buf,"<f4",band_rows*32,16512+band_rows*128).reshape(-1,32)
    h = x @ w1.T
    residual = (h/(1+np.exp(-h))) @ w2.T + x*skip

    root = bundle/"graphs/g_512"
    ts = {row[0]:row for row in (line.split() for line in (root/"tensors.txt").read_text().splitlines())}
    axes = read(root/"axis_scales.json")
    graph = {op["name"]:op for op in read(root/"graph.json")}
    beta = next(p["value"] for p in graph["b00_h0s0_pr"]["params"] if p["name"]=="beta")
    require(np.isfinite(beta) and beta>0, "Bad attention temperature")
    def project(letter):
        name = f"b00_{letter}_w"
        require(not any((root/f"weights/b00_{letter}_b.bin").read_bytes()), "Expected zero bias")
        blobs = {name:(root/f"weights/{name}.bin").read_bytes()}
        matrix = weights(ts[name],axes,blobs,32,32).astype(np.float32)
        y = windows(residual @ matrix.T)[:rows//64]
        if letter != "v":
            eps = next(p["value"] for p in graph[f"b00_{letter}n0"]["params"] if p["name"]=="epsilon")
            y = y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),eps)
        return np.ascontiguousarray(y, dtype="<f4" if letter=="q" else "<f2")
    q,k,v = (project(letter) for letter in "qkv")
    prior = decode(np.fromfile(root/"weights/b00_pb0.bin","<u2"),ts["b00_pb0"]).reshape(64,64)
    ref = attention_reference(q,k,v,prior,beta)
    fields = [np.asarray([beta],dtype="<f4"),q,k,v,prior.astype("<f4"),ref]
    require(all(np.isfinite(t).all() for t in fields), "Invalid QKV data")
    return b"".join(t.tobytes() for t in fields)


def benchmark_qnn(bundle, rows, work, core, rounds):
    """Time QNN on the same shapes using the native benchmark's patterned U16 inputs."""
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    sdk = resolve_runtime_sdk()[0]
    require(sdk is not None,"QNN comparison requires the matching SDK")
    env = sdk_htp_environment(sdk)
    exe = ensure_unified_compiler(sdk)
    src = bundle/"graphs/g_512"
    if core == "block":
        # One full-width unshifted A512 band. Retain spatial packing, FFN,
        # residuals, learned priors and the original U16 quantizers.
        from scripts.tune_npu_strips import load_graph, reschedule
        require(rows in (4096,8192), "Use one or two complete A512 window rows")
        original, tensors = load_graph(src)
        reschedule(original,tensors,"b00",rows//4096)
        cat = next(n for n in original if n["name"]=="b00_scat0")
        graph = [n for n in original if n["name"].startswith("b00_") and n!=cat
                 and ("_h0s" not in n["name"] or "_h0s0_" in n["name"])]
        require(graph[-1]["name"]=="b00_end", "Unexpected A512 output")
        for n in graph:
            n["inputs"] = [cat["inputs"][0] if i==cat["outputs"][0] else i for i in n["inputs"]]
        ids = sorted({i for n in graph for i in n["inputs"]+n["outputs"]})
        ts = [tensors[i] for i in ids]
        blobs = {}
        for i,t in zip(ids,ts):
            if t[1]=="3":
                require(t[-1]==f"weights/{t[0]}.bin", "Unexpected tensor source")
                blobs[t[0]] = (src/t[-1]).read_bytes()
            elif "_h0s" not in t[0]:
                require(t[7:10]==["1","288","512"], "Unexpected field")
                t[8] = str(rows//512)
        tensors[graph[-1]["outputs"][0]][1] = "2"
        for n in graph:
            for key in ("inputs","outputs"):
                n[key] = [ids.index(i) for i in n[key]]
        axes = read(src/"axis_scales.json")
    elif core == "attention":
        # Preserve batch one and the learned prior. Rebind the three dynamic
        # Q,K,V window tensors as the only inputs of the isolated core.
        import copy
        graph_src = read(src/"graph.json")
        ts_src = [line.split() for line in (src/"tensors.txt").read_text().splitlines()]
        ids = [31,34,37,25,38,39,40,41]
        ts = [ts_src[i].copy() for i in ids]
        require([t[0] for t in ts] == ["b00_h0s0_qr2","b00_h0s0_kr2","b00_h0s0_vr2","b00_pb0",
                                      "b00_h0s0_sc","b00_h0s0_lg","b00_h0s0_pr","b00_h0s0_at"],
                "Unsupported A512 attention graph")
        for i,t in enumerate(ts):
            if i!=3:
                t[1] = "1" if i<3 else "2" if i==7 else "0"
                t[8] = str(rows//64)
        graph=copy.deepcopy(graph_src[24:28])
        for op in graph:
            for key in ("inputs","outputs"):
                op[key]=[ids.index(idx) for idx in op[key]]
        axes={}
        blobs={"b00_pb0":(src/"weights/b00_pb0.bin").read_bytes()}
    else:
        _, graph, ts, axes, blobs = load_block(bundle)
        for t in ts:
            if t[1]!="3":
                t[8:10]=[str(rows//512),"512"]
        ts[-1][1]="2"
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        tmp=Path(scratch)
        root=tmp/"graphs/g_512"
        (root/"weights").mkdir(parents=True)
        for key,b in blobs.items():
            (root/"weights"/(key+".bin")).write_bytes(b)
        (root/"tensors.txt").write_text("".join(" ".join(t)+"\n" for t in ts),encoding="ascii")
        save(root/"axis_scales.json",{k:v for k,v in axes.items() if k in blobs})
        save(root/"graph.json",graph)
        cfg=read(bundle/"session.json")
        cfg.pop("sdk",None)
        cfg["graphs"]=[{"name":"g_512","graph":"graphs/g_512","graph_options":{"opt_level":3,"dlbc":True}}]
        cfg["bench_chains"]=[]
        cfg["graph_options"].update(rpc_polling_us=1000)
        save(tmp/"session.json",cfg)
        log=tmp/"native.log"
        try:
            invoke(exe,tmp,["--compile-multi"],log,env,timeout=120)
            results=[]
            for _ in range(rounds):
                invoke(exe,tmp,["--bench-multi","50"],log,env,timeout=90)
                data=read(tmp/"bench.json")
                require(data["zero_copy_ion"] and data["fixed_power_applied"],"QNN runtime settings mismatch")
                stats=data["graphs"]["g_512"]["qnn_ms"]
                results.append({"median_us":1000*stats["median"],"p95_us":1000*stats["p95"]})
            return results
        except RuntimeError as exc:
            raise RuntimeError(log.read_text(errors="replace")[-450:]) from exc
