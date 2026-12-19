"""Validate references, draw an offline preview and package the CR220J pack."""
from build_cr220j import ROOT,PACK,OUT,PREFIX,PLATFORM_Y,RAIL_Y,BODY_DROP,tread_y
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import math, json,zipfile
from collections import defaultdict

train=json.loads((OUT.parent/'mtr_custom_resources.json').read_text('utf8'))['custom_trains']['cr220j']
assert train['model']==PREFIX+'cr220j.obj' and train['texture_id']==PREFIX+'palette'
assert train['model_properties']==PREFIX+'properties.json'
props=json.loads((OUT/'properties.json').read_text('utf8'))
parts={p['name']:p for p in props['parts']}; assert len(parts)==len(props['parts'])
textures={}
for line in (OUT/'cr220j.mtl').read_text().splitlines():
    if line.startswith('newmtl '):m=line.split()[1]
    if line.startswith('map_Kd '):textures[m]=np.array(Image.open(OUT/line.split()[1]).convert('RGBA'))
verts=[(0,0,0)];uvs=[(0,0)];batches=defaultdict(list)
for line in (OUT/'cr220j.obj').open():
    k,*fields=line.split()
    if k=='mtllib':assert fields==['cr220j.mtl']
    if k=='g':g=fields[0];assert g in parts
    if k=='usemtl':m=fields[0];assert m in textures
    if k=='v':verts.append(tuple(map(float,fields)))
    if k=='vt':uvs.append(tuple(map(float,fields)))
    if k=='f':
        ids=list(map(int,line[2:].replace('/',' ').split()));assert len(ids)==6 and min(ids)>0
        assert max(ids[::2])<len(verts) and max(ids[1::2])<len(uvs)
        batches[g,m].append(ids)
assert {g for g,m in batches}==set(parts) and {m for g,m in batches}==set(textures)
verts=np.array(verts);uvs=np.array(uvs)
if train['flipV']:uvs[:,1]=1-uvs[:,1]
for pair,fs in batches.items():
    a=np.array(fs);batches[pair]=(verts[a[:,::2]],uvs[a[:,1::2]])
    if 'door' in pair[0]:
        xyz=batches[pair][0];door=parts[pair[0]]['door_offset']
        assert (xyz[:,:,0].mean()>0)==door.startswith('LEFT')
        assert (xyz[:,:,2].mean()>0)==door.endswith('NEGATIVE')
        assert np.ptp(xyz[:,:,2])<props['door_max']/16
        assert 0<=xyz[:,:,1].min()-PLATFORM_Y<.004

assert train['rider_offset']==PLATFORM_Y==0
for car in ('ze','ca','kz'):
    assert batches[car+'_inside','floor'][0][:,:,1].max()==PLATFORM_Y
for car in ('ze','ca','kz','fxd'):
    name=car+('_zhuan' if car=='ze' else '_zhuanxiangjia')
    bogie=batches[name,'palette'][0]
    assert bogie[:,:,1].max()<(-.06 if car=='fxd' else PLATFORM_Y)
    gaps=[]
    for end in (-1,1):
        half=bogie[bogie[:,:,2].mean(1)*end>0].reshape(-1,3)
        for side in (-1,1):
            gaps.append(float(tread_y(half,np.arange(len(half)).reshape(-1,3),side)-RAIL_Y))
    print(car,'rail-head gaps:',np.round(gaps,6))
    assert min(gaps)>=-.000002 and max(gaps)<.005

def match(filters,i,n):
    score=0
    for item in filters.split(','):
        if item.startswith('%') and i%int(item[1:])==0:score=2
        elif item and int(item) in (i,i-1-n):return 3
    return score
for n in range(3,33):
    for i,car in enumerate(['fxd']+['ze']*(n-3)+['ca','kz'],1):
        active=[g for g,p in parts.items() if match(p['whitelisted_cars'],i,n)>=match(p['blacklisted_cars'],i,n)]
        assert {g.split('_')[0] for g in active}=={car}
        assert sum('door' in g for g in active)==dict(fxd=0,ze=4,ca=2,kz=2)[car]
        if car in ('fxd','kz'):
            for forward in (True,False):
                cond='MOVING_FORWARDS' if forward else 'MOVING_BACKWARDS'
                lights=[g for g in active if parts[g]['render_condition']==cond]
                assert len(lights)==2 and (car+'_headlight_on' in lights)==((i==1)==forward)
print('Checked:',len(verts)-1,'vertices,',len(parts),'parts, formations 3-32, both directions')

def render(car,w,h,center,scale,view,bg,exterior=True):
    eye=np.array(view,dtype=float);eye/=np.linalg.norm(eye)
    side=np.cross([0,1,0],eye);side/=np.linalg.norm(side);up=np.cross(eye,side)
    matrix=np.array([side,-up,eye]).T*scale
    pix=np.empty((h,w,3),np.uint8);pix[:]=bg;depth=np.full((h,w),-np.inf)
    for (g,m),(vs,uv) in batches.items():
        if not g.startswith(car+'_') or parts[g]['render_condition']=='MOVING_BACKWARDS':continue
        if not exterior and g.endswith(('inside','seating','light')):continue
        p=(vs-center+[0,BODY_DROP,0])@matrix+[w/2,h/2,0];size=p.shape[0]
        norm=np.cross(vs[:,1]-vs[:,0],vs[:,2]-vs[:,0]);norm/=np.maximum(1e-15,np.linalg.norm(norm,axis=1))[:,None]
        light=np.clip(.68+.28*np.abs(norm@np.array([.35,.72,.59]))+.11*norm[:,1],.49,1.08)
        if parts[g]['stage']=='LIGHTS':light[:]=1
        tex=textures[m];th,tw=tex.shape[:2]
        mn=np.maximum(0,np.floor(p[:,:,:2].min(1)).astype(int));mx=np.minimum([w-1,h-1],np.ceil(p[:,:,:2].max(1)).astype(int))
        for i in np.flatnonzero((mn<=mx).all(1)):
            x0,y0=mn[i];x1,y1=mx[i]+1
            a,b,c=p[i];bx,by,bz=b-a;cx,cy,cz=c-a;det=bx*cy-cx*by
            if abs(det)<.04:continue
            xx=np.arange(x0,x1)[None,:]-a[0];yy=np.arange(y0,y1)[:,None]-a[1]
            t=(xx*cy-yy*cx)/det;r=(yy*bx-xx*by)/det;z=a[2]+t*bz+r*cz
            buf=depth[y0:y1,x0:x1];mask=(t>=-1e-7)&(r>=-1e-7)&(t+r<=1.0000001)&(z>buf)
            if not mask.any():continue
            if m=='palette':
                u,v=uv[i,0];color=tex[int(v*th)%th,int(u*tw)%tw,:3];pix[y0:y1,x0:x1][mask]=np.minimum(255,color*light[i]);buf[mask]=z[mask]
            else:
                y,x=np.where(mask);u,v=(uv[i,0]+t[mask,None]*(uv[i,1]-uv[i,0])+r[mask,None]*(uv[i,2]-uv[i,0])).T
                color=tex[np.floor(v*th).astype(int)%th,np.floor(u*tw).astype(int)%tw];ok=color[:,3]>110
                x=x[ok];y=y[ok];buf[y,x]=z[y,x];pix[y+y0,x+x0]=np.minimum(255,color[ok,:3]*light[i])
    return Image.fromarray(pix)

bg=(218,231,237);navy=(14,38,54)
hero=render('fxd',2100,720,(0,1.95,-2.2),110,(.97,.16,.98),bg)
poster=Image.new('RGB',(2100,1640),bg);poster.paste(hero)
draw=ImageDraw.Draw(poster)
def label(pos,s,size,color):draw.text(pos,s,font=ImageFont.truetype('arialbd.ttf',size),fill=color)
label((60,35),'CR220J',88,navy);label((70,135),'MTR 3    /    NTE',30,(13,117,155))
for j,(car,tag) in enumerate([('fxd','FXD1D'),('ze','ZE'),('ca','CA'),('kz','KZ')]):
    y=720+j*230;draw.rectangle((0,y,2100,y+229),fill=navy)
    img=render(car,1780,230,(0,1.75 if car=='fxd' else 1.2,0),43 if car=='fxd' else 54,(1,0,0),navy)
    poster.paste(img,(260,y));label((68,y+80),tag,44,'white')
poster.resize((1470,1148),Image.Resampling.LANCZOS).save(ROOT/'CR220J-preview.png')
icon=render('fxd',768,768,(0,1.42,4.7),111,(.78,.25,1),navy)
draw=ImageDraw.Draw(icon);label((32,24),'CR220J',95,'white');draw.rectangle((37,148,325,162),fill=(40,177,212))
icon.resize((256,256),Image.Resampling.LANCZOS).save(PACK/'pack.png')
archive=ROOT/'MTR3-CR220J.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for f in sorted(PACK.rglob('*')):
        if f.is_file():z.write(f,f.relative_to(PACK).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and 'pack.mcmeta' in z.namelist() and 'assets/mtr/mtr_custom_resources.json' in z.namelist()
    print(archive,len(z.namelist()),'files,',archive.stat().st_size,'bytes')
