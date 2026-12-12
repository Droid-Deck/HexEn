"""Independent shape-based arithmetic count, MAC=2 FLOPs; no latency estimate."""
from .blocks import geometry,PHASES


STAGES=[(-1,32,[0]),(0,32,list(range(1,5))),(1,64,list(range(5,9))),
        (2,128,list(range(9,15))),(3,256,list(range(15,23))),(4,512,list(range(23,31))),
        (5,1024,list(range(31,39))),(4,512,list(range(40,48))),
        (3,256,list(range(48,56))),(2,128,list(range(56,62))),
        (1,64,list(range(62,66))),(0,32,list(range(66,70))),(-1,32,[70])]

STAGES_SMALL=[(-1,32,[0]),(0,32,[1,2]),(1,64,[3,4]),(2,128,[5,6]),
              (3,256,[7,8]),(4,512,[9,10]),(5,1024,list(range(11,19))),
              (4,512,[20,21]),(3,256,[22,23]),(2,128,[24,25]),
              (1,64,[26,27]),(0,32,[28,29]),(-1,32,[30])]


def matrix_macs(c):
    if c in (32,1024):
        ffn=2*c*(128 if c==32 else 4096)
    elif c==512:
        ffn=2*c*c+8*(2*64*256)
    else:
        ffn=(c//32)*(c*128+128*32)+c*c
    return ffn+4*c*c


def inventory(width,height,small=False):
    g=geometry(width,height);phases={};blocks=[];macs=0;weight_elements=0;prior_bytes=0
    for level,c,ids in (STAGES_SMALL if small else STAGES):
        w,h=g['field'] if level==-1 else g['levels'][level];tokens=w*h
        for block in ids:
            phase=phases.get(level,0);phases[level]=phase+1
            dense=tokens*matrix_macs(c)
            if c==1024:
                # Native global keys are padded to 64, queries executed in tiles of 16.
                keys=(tokens+63)//64*64;queries=(tokens+15)//16*16
                attention=2*queries*keys*c
                logical=2*tokens*tokens*c
            else:
                sx,sy=PHASES[phase%4];windows=((w+sx+7)//8)*((h+sy+7)//8)
                attention=2*windows*64*64*c
                logical=2*tokens*64*c
                prior_bytes+=(c//32)*64*64*2
            blocks.append({'block':block,'level':level,'channels':c,'shape':[w,h],
                           'phase':None if c==1024 else phase%4,'matrix_macs':dense,
                           'attention_macs_including_padding':attention,'logical_attention_macs':logical})
            macs+=dense+attention;weight_elements+=matrix_macs(c)
    transitions=[]
    for level,k,n in [(1,32,64),(2,64,128),(3,128,256),(4,256,512),(5,512,1024),
                       (5,1024,512),(4,512,256),(3,256,128),(2,128,64),(1,64,32)]:
        w,h=g['levels'][level];transitions.append(w*h*k*n);weight_elements+=k*n
    fw,fh=g['field'];adapter=fw*fh*16*32;head=fw*fh*32*4
    total=2*(macs+sum(transitions)+adapter+head)
    logical=2*(sum(b['matrix_macs']+b['logical_attention_macs'] for b in blocks)+sum(transitions)+adapter+head)
    return {'geometry':g,'model_identity':'310.9.16.0 preset B' if small else '310.8.0',
            'attention_blocks':len(blocks),'indexed_network_components':31 if small else 71,
            'transition_component':{'index':19 if small else 39,'description':'ViT-to-decoder projection/skip merge, no attention block'},
            'multiply_add_flops':2,'gflops_including_attention_padding':total/1e9,
            'gflops_logical_tokens':logical/1e9,
            'weight_matrix_fp8_bytes':weight_elements,'attention_prior_fp16_bytes':prior_bytes,
            'matrix_and_prior_mib_without_aux_or_packing_padding':(weight_elements+prior_bytes+2*(16*32+32*16))/2**20,
            'count_limitations':['excludes activation/normalization/softmax scalar operations',
                                 'matrix row/output padding differs by kernel; attention tile padding is included',
                                 'weight estimate excludes aux scales, per-record alignment; head N padded to 16'],
            'blocks':blocks}
