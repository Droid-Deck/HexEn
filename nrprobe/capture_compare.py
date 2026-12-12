"""Fail-closed output-domain/provenance checks for externally returned fixtures."""
import json,hashlib
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def inside(root,name):
    root=Path(root).resolve();p=(root/name).resolve()
    if not p.is_relative_to(root):raise ValueError('fixture path escapes root')
    return p
def checked(root,spec):
    p=inside(root,spec['file'])
    if sha(p)!=spec['sha256']:raise ValueError('tensor SHA256 mismatch')
    if p.suffix=='.npy':a=np.load(p,allow_pickle=False)
    else:a=np.fromfile(p,dtype={'float32':'<f4','float16':'<f2'}[spec['dtype']]).reshape(spec['height'],spec['width'],spec['channels'])
    if a.shape!=(spec['height'],spec['width'],spec['channels']) or a.dtype!=np.dtype({'float32':'<f4','float16':'<f2'}[spec['dtype']]) or not np.isfinite(a).all():raise ValueError('tensor shape/type/finite mismatch')
    return a.astype(np.float32)
def metric(a,b):
    d=b.astype(np.float64)-a;return dict(rmse=float(np.sqrt(np.mean(d*d))),mae=float(np.abs(d).mean()),max_abs=float(np.abs(d).max()))
def compare(reference_path,capture_path):
    rp,cp=Path(reference_path),Path(capture_path);r,c=read(rp),read(cp)
    if c.get('status')!='capture_completed':raise ValueError('capture did not complete')
    category=c.get('category')
    if category not in ('unmodified-nvidia-interface','matched-internal-input','compatibility-runtime'):raise ValueError('unknown/native-ineligible evidence category')
    if r.get('domain')!='composed-image':raise ValueError('native composed output cannot be compared to head or unclipped RGB')
    if r.get('color_space')!='sRGB-code':raise ValueError('color domain mismatch')
    for key in ('request_sha256','input_sha256'):
        if r[key]!=c[key]:raise ValueError('request/input identity mismatch')
    if r['controls']!=c['request']['controls']:raise ValueError('requested controls mismatch')
    for key in ('model_version','preset'):
        if r[key]!=c['request'][key]:raise ValueError('model identity mismatch')
    if category!='compatibility-runtime':
        if not c.get('nvidia_executed'):raise ValueError('unmodified execution not recorded')
        if c['model']['sha256']!=c['request']['dll_sha256'] or c['model']['version']!=r['model_version']:raise ValueError('unmodified model mismatch')
        for k in ('core','model'):
            if not c[k]['authenticode']['valid'] or 'NVIDIA' not in c[k]['authenticode']['subject'] or len(c[k]['sha256'])!=64:raise ValueError('unverified unmodified runtime provenance')
    elif not c.get('compatibility_note'):raise ValueError('compatibility limitations missing')
    strength='interface-image comparison; effective noise/features unresolved'
    if category=='matched-internal-input':
        f=c.get('native_feature16')
        if not f or f.get('origin')!='native-instrumentation':raise ValueError('missing captured native prepared features')
        if sha(inside(cp.parent,f['file']))!=f['sha256'] or f['sha256']!=r['feature16_file_sha256']:raise ValueError('native effective input does not match reference')
        strength='matched prepared-feature comparison; subsequent arithmetic still requires stage validation'
    a=checked(rp.parent,r);rows=[];arrays=[]
    for o in c['outputs']:
        if o['domain']!='native-composed-resource' or o['color_space']!=r['color_space']:raise ValueError('output domain mismatch')
        if (o['width'],o['height'],o['channels'])!=(r['width'],r['height'],4) or r['channels']!=3:raise ValueError('output geometry/channel mismatch')
        if o['input_sha256']!=c['input_sha256']:raise ValueError('output input mismatch')
        for key,value in r['controls'].items():
            if o['controls_submitted'][key]['submitted']!=value:raise ValueError('actual submitted control mismatch')
        b=checked(cp.parent,o);arrays.append(b)
        rows.append(dict(file=o['file'],fresh_index=o['fresh_index'],reset_evaluation_index=o['reset_evaluation_index'],rgb=metric(a,b[...,:3]),alpha_min=float(b[...,3].min()),alpha_max=float(b[...,3].max())))
    if not rows:raise ValueError('no captured outputs')
    repeat=[dict(first=c['outputs'][0]['file'],other=c['outputs'][i]['file'],rgba=metric(arrays[0],b),bitwise_equal=bool(np.array_equal(arrays[0].view(np.uint32),b.view(np.uint32)))) for i,b in enumerate(arrays[1:],1)]
    return dict(category=category,comparison=strength,reference_publication=r['publication'],native_publication=c['resource_contract']['publication'],publication_matched=False,controls_submitted_but_consumption_not_proved=True,alpha='Excluded explicitly from RGB error; range reported separately',outputs=rows,repeatability=repeat,native_numerical_parity_claimed=False,provenance='Returned manifest provenance is producer-supplied; retain runtime binaries/hashes separately for independent verification.')
