// One read of projected QKV, one final attention-layout allocation. No QNN interop.
// Four 32-channel tokens per workgroup; portable shared-memory reduction.
struct Params { width:u32, height:u32, heads:u32, windows_x:u32,
                shift_x:u32, shift_y:u32, total_tokens:u32, padding:u32 };
@group(0) @binding(0) var<storage,read> projected:array<f32>;
@group(0) @binding(1) var<storage,read_write> packed:array<f32>;
@group(0) @binding(2) var<storage,read> temperature:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> qsum:array<f32,128>;
var<workgroup> ksum:array<f32,128>;
override native_schedule:bool=false;
fn half_round(x:f32)->f32 {
    // D3D12 pack2x16float lowered to truncation on this adapter. Explicit RNE.
    let bits=bitcast<u32>(x);let sign=(bits>>16u)&0x8000u;
    let exponent=(bits>>23u)&255u;let fraction=bits&0x7fffffu;
    if (exponent==255u) {
        var value=sign|0x7c00u;if (fraction!=0u) {value|=0x0200u;}
        return unpack2x16float(value).x;
    }
    var e=i32(exponent)-127+15;
    if (e>30) {return unpack2x16float(sign|0x7c00u).x;}
    if (e < -10) {return unpack2x16float(sign).x;}
    var shift=13u;
    if (e<=0) {shift=u32(14-e);e=0;}
    let mantissa=fraction|0x800000u;
    var hi=mantissa>>shift;let remainder=mantissa&((1u<<shift)-1u);let halfway=1u<<(shift-1u);
    if (remainder>halfway || (remainder==halfway && (hi&1u)!=0u)) {hi+=1u;}
    if (e==0) {return unpack2x16float(sign|hi).x;}
    if (hi>=2048u) {hi=hi>>1u;e+=1;}
    if (e>=31) {return unpack2x16float(sign|0x7c00u).x;}
    return unpack2x16float(sign|(u32(e)<<10u)|(hi&1023u)).x;
}
fn publish(x0:f32)->f32 {
    let x=half_round(x0);let bits=bitcast<u32>(x);
    if ((bits&0x7fffffffu)>0x7f800000u) {return 0.0;}
    let a=min(abs(x),448.0);
    let exponent=i32((bitcast<u32>(a)>>23u)&255u)-127;
    // Construct the power exactly; an approximate exp2 would move FP8 RNE ties.
    let step=bitcast<f32>(u32(max(exponent-3,-9)+127)<<23u);
    let units=a/step;let lo=floor(units);let fraction=units-lo;
    var nearest=lo;
    if (fraction>0.5 || (fraction==0.5 && (u32(lo)&1u)!=0u)) {nearest=lo+1.0;}
    return bitcast<f32>(bitcast<u32>(nearest*step)|(bits&0x80000000u));
}

@compute @workgroup_size(32,4,1)
fn main(@builtin(local_invocation_id) lid:vec3<u32>,@builtin(workgroup_id) wid:vec3<u32>) {
    let channel=lid.x;
    let token=wid.x*4u+lid.y;
    let head=(token/64u)%p.heads;
    let window=token/(64u*p.heads);
    let local_token=token%64u;
    let x=i32((window%p.windows_x)*8u+local_token%8u)-i32(p.shift_x);
    let y=i32((window/p.windows_x)*8u+local_token/8u)-i32(p.shift_y);
    var q=0.0;var k=0.0;var v=0.0;
    if (token<p.total_tokens && x>=0 && y>=0 && x<i32(p.width) && y<i32(p.height)) {
        let base=((u32(y)*p.width+u32(x))*p.heads+head)*96u+channel;
        q=projected[base];k=projected[base+32u];v=projected[base+64u];
    }
    let offset=lid.y*32u+channel;
    if (native_schedule) {
        q=half_round(q);k=half_round(k);qsum[offset]=q;ksum[offset]=k;
    } else {qsum[offset]=q*q;ksum[offset]=k*k;}
    workgroupBarrier();
    var first_stride=16u;
    if (native_schedule) {
        if (channel<16u) {
            qsum[offset]=half_round(fma(q,q,half_round(qsum[offset+16u]*qsum[offset+16u])));
            ksum[offset]=half_round(fma(k,k,half_round(ksum[offset+16u]*ksum[offset+16u])));
        }
        workgroupBarrier();first_stride=8u;
    }
    for (var stride=first_stride;stride>0u;stride=stride/2u) {
        if (channel<stride) {
            if (native_schedule) {
                qsum[offset]=half_round(qsum[offset]+qsum[offset+stride]);
                ksum[offset]=half_round(ksum[offset]+ksum[offset+stride]);
            } else {qsum[offset]+=qsum[offset+stride];ksum[offset]+=ksum[offset+stride];}
        }
        workgroupBarrier();
    }
    let normq=max(sqrt(qsum[lid.y*32u]),1e-12);
    let normk=max(sqrt(ksum[lid.y*32u]),1e-12);
    if (token<p.total_tokens) {
        let index=token*32u+channel;let plane=p.total_tokens*32u;
        if (native_schedule) {
            var qn=0.0;var kn=0.0;
            if (qsum[lid.y*32u]>0.0) {qn=half_round(half_round(q*half_round(1.0/normq))*half_round(temperature[head]));}
            if (ksum[lid.y*32u]>0.0) {kn=half_round(k*half_round(1.0/normk));}
            packed[index]=publish(qn);packed[plane+index]=publish(kn);packed[2u*plane+index]=publish(v);
        } else {
            packed[index]=(q/normq)*temperature[head];
            packed[plane+index]=k/normk;packed[2u*plane+index]=v;
        }
    }
}
