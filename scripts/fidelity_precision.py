"""Optional widened final value path in Preset B. Keep Q, K, normalization and probabilities frozen."""
from scripts.fidelity_c32 import encoding,encode,symmetric,require


def widen(g,site,formula):
    require(site["final"] and formula in ("V2","V3","V4"),"Widen only a B final-head experiment")
    vid=site["v"]["outputs"][0]
    bits,s,_=encoding(g.ts[vid])
    require(bits==8,"Expected an existing U8 value lane")
    target=symmetric(16,s*127)
    for i in site["packed"]|site["after"]:
        encode(g.ts[i],target)
    nodes=[]
    for n in g.nodes:
        if n["name"] in site["products"]:
            p=n["inputs"][0]
            bits,scale,z=encoding(g.ts[p])
            require(bits==8 and z==0 and abs(scale*255-1)<1e-5,"Nonstandard probability tensor")
            name=n["name"]+"_prob16"
            dest=g.new(name,p,enc=(16,1/65535,0))
            nodes.append(dict(name=name,type="Convert",inputs=[p],outputs=[dest],params=[]))
            n["inputs"][0]=dest
        nodes.append(n)
    g.nodes=nodes
    g.index()
    return dict(mix_bits=16,probability_conversions=len(site["products"]),value_radius=s*127)
