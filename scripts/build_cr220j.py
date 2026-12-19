"""Build the MTR 3 + NTE pack from the Blender export beside this file. Python, numpy, Pillow."""
from pathlib import Path
import json
from collections import defaultdict, Counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
PACK=ROOT/'[MTR3] CR220J'
OUT=PACK/'assets/mtr/cr220j'
OUT.mkdir(exist_ok=True, parents=True)
PREFIX='mtr:cr220j/'
CARS={'fxd':('1','%1'),'kz':('-1','%1'),'ca':('-2','%1'),'ze':('','1,-1,-2')}
SEATS={'first','seat_red','second'}
TEXTURES={'floor':'floor','wood':'wood','font_fuxing':'fxh','cr_logo':'cr','fxd':'fxd','kz':'kz','lh':'lh'}
# MTR draws the car origin one block above the track node. The WH rail0
# running surface is just below the node, not at the lowest flange vertex.
PLATFORM_Y=0.0
RAIL_Y=-1.001349
RAIL_EDGES=(.726713,.776637)
Y_SHIFT=.34  # original modelling frame used for simplification and paint masks
BODY_DROP=Y_SHIFT+.128-PLATFORM_Y

def tread_y(p,f,side):
    # Clip the sloping wheel tread triangles to the actual rail-head width.
    tri=p[f];x=tri[:,:,0]*side;y=tri[:,:,1];lo,hi=RAIL_EDGES
    contact=y[(x>=lo)&(x<=hi)].min(initial=np.inf)
    xx=np.roll(x,-1,axis=1);yy=np.roll(y,-1,axis=1)
    for edge in (lo,hi):
        mask=(x<edge)&(xx>edge)|(x>edge)&(xx<edge)
        t=(edge-x[mask])/(xx[mask]-x[mask])
        contact=min(contact,(y[mask]+t*(yy[mask]-y[mask])).min(initial=np.inf))
    assert np.isfinite(contact)
    return contact

def lower_for_rail0(xyz,faces,name):
    xyz[:,1]-=BODY_DROP
    if 'zhuan' not in name:return
    # Reseat the bogie as a unit so neither wheel sinks into the rail.
    xyz[:,1]+=RAIL_Y-min(tread_y(xyz,faces,s) for s in (-1,1))
    if name.startswith('fxd'):
        # Only shorten the upper mounting lugs, above the wheel crowns, to clear the cab floor.
        y=xyz[:,1];above=y>-.11
        if above.any():y[above]=-.11+(y[above]+.11)*.16

def write_json(file,data):
    file.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def paint():
    # OBJ Kd uses Blender linear RGB. A shared sRGB swatch texture also keeps draw calls low.
    palette={'':(208,213,216),'cab_trim':(60,69,78),'lamp':(255,255,247),'stop':(255,24,8)}
    def srgb(x):return round(255*(12.92*x if x<.0031308 else 1.055*x**(1/2.4)-.055))
    for line in (ROOT/'220j.mtl').read_text(encoding='utf8').splitlines():
        if line.startswith('newmtl '):key=line[7:]
        if line.startswith('Kd '):palette[key]=tuple(srgb(float(v)) for v in line.split()[1:])
    palette['car_black']=palette['m_black']=palette['material_002']=palette['蒙皮黑.001']=(15,22,30)
    swatches=list(dict.fromkeys(palette.values())); assert len(swatches)<=64
    im=Image.new('RGB',(128,128),'white'); uv={}
    for k,col in palette.items():
        i=swatches.index(col);x=i%8*16;y=i//8*16
        im.paste(col,(x,y,x+16,y+16));uv[k]=((x+8)/128,1-(y+8)/128)
    im.save(OUT/'palette.png')
    for s in TEXTURES.values():
        im=Image.open(ROOT/(s+'.png')).convert('RGBA')
        if s in ('fxd','kz'):
            # Remove white paper, keeping black ink on the curved body.
            im.putalpha(im.convert('L').point(lambda v:255-v))
        if s=='fxh':im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        im.save(OUT/(s+'.png'))
    (OUT/'cr220j.mtl').write_text(''.join(f'newmtl {s}\nKd 1 1 1\nd 1\nmap_Kd {s}.png\n\n' for s in ['palette',*TEXTURES.values()]),encoding='ascii')
    return uv

def clean(p,f):
    a,b,c=f.T
    f=f[(a!=b)&(b!=c)&(a!=c)]
    used,idx=np.unique(f.ravel(),return_inverse=True)
    return p[used], idx.reshape(-1,3)

def reduce_mesh(p,f,target,edge_limit=None):
    # Independent, low-error edge collapses. Reuse one topology per repeated seat style.
    p,f=clean(p,f)
    for _ in range(60):
        if len(f)<=target:break
        a,b,c=p[f].transpose(1,0,2);n=np.cross(b-a,c-a)
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
        plane=np.column_stack([n,-(n*a).sum(1)])
        q=np.zeros((len(p),4,4)); outer=plane[:,:,None]*plane[:,None,:]
        for col in f.T: np.add.at(q,col,outer)
        edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));edges.sort(axis=1)
        codes,counts=np.unique(edges[:,0]*len(p)+edges[:,1],return_counts=True)
        u,v=np.divmod(codes,len(p));boundary=np.zeros(len(p),bool)
        boundary[u[counts==1]]=boundary[v[counts==1]]=True
        valid=(boundary[u]==boundary[v])&(~boundary[u]|(counts==1))
        if edge_limit is not None:
            valid &= np.linalg.norm(p[u]-p[v],axis=1)<edge_limit
        u=u[valid];v=v[valid];mid=(p[u]+p[v])*.5
        if not len(u):break
        sq=q[u]+q[v]
        def err(t):
            h=np.column_stack((t,np.ones(len(t))))
            return np.einsum('bi,bij,bj->b',h,sq,h)
        errors=np.array([err(mid),err(p[u]),err(p[v])]);best=errors.argmin(0)
        cost=errors.min(0)+.002*((p[u]-p[v])**2).sum(1)
        rank=np.argsort(cost);chosen=np.full(len(p),len(u),int);r=np.arange(len(rank))
        np.minimum.at(chosen,u[rank],r);np.minimum.at(chosen,v[rank],r)
        take=rank[(chosen[u[rank]]==r)&(chosen[v[rank]]==r)][:max(1,(len(f)-target)//2)]
        if not len(take):break
        i,j=u[take],v[take];k=best[take]
        p[i]=np.where((k==0)[:,None],mid[take],np.where((k==1)[:,None],p[i],p[j]))
        index=np.arange(len(p));index[j]=i;p,f=clean(p,index[f])
    _,unique=np.unique(np.sort(f,axis=1),axis=0,return_index=True)
    return clean(p,f[unique])

def tris(p):
    # Ear clipping on the dominant projection, including concave Blender n-gons.
    if len(p)==3:return [(0,1,2)]
    normal=np.cross(p,np.roll(p,-1,axis=0)).sum(0);axis=np.argmax(abs(normal))
    pts=p[:,[(axis+1)%3,(axis+2)%3]];ids=list(range(len(p)));out=[]
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    sign=1 if normal[axis]>=0 else -1
    while len(ids)>3:
        for t,j in enumerate(ids):
            i,k=ids[t-1],ids[(t+1)%len(ids)];a,b,c=pts[i],pts[j],pts[k]
            if cross(a,b,c)*sign<=1e-12:continue
            if any(cross(a,b,pts[h])*sign>1e-12 and cross(b,c,pts[h])*sign>1e-12 and cross(c,a,pts[h])*sign>1e-12 for h in ids if h not in (i,j,k)):continue
            out.append((i,j,k));ids.pop(t);break
        else:
            out.extend((ids[0],ids[t],ids[t+1]) for t in range(1,len(ids)-1));return out
    return out+[tuple(ids)]

def read_obj():
    # Blender export uses global indices and one vertex block per object.
    name=None;pv=pt=1
    def extract():
        p=np.fromstring(' '.join(v),sep=' ').reshape(-1,3)
        t=np.fromstring(' '.join(vt),sep=' ').reshape(-1,2)
        return name,p,t,faces,pv,pt
    for l in (ROOT/'220j.obj').open(encoding='utf8'):
        if l.startswith('o '):
            if name:
                yield extract();pv+=len(v);pt+=len(vt)
            name=l.split()[1];v=[];vt=[];faces=defaultdict(list);m=''
        elif l.startswith('v '):v.append(l[2:])
        elif l.startswith('vt '):vt.append(l[3:])
        elif l.startswith('usemtl '):m=l[7:].strip()
        elif l.startswith('f '):faces[m].append(l[2:])
    yield extract()

def geometry(p,vt,lines,m,pv,pt):
    f=[];uv=[];tex=m in TEXTURES
    if m in SEATS:
        # Each cushion/backrest assembly has 5616 vertices and 5614 faces in this export.
        # Reduce a prototype, then restore each copy's original pose by affine fitting.
        def first(l):return int(l.partition('/')[0])-pv
        num=5614;assert len(lines)%num==0
        base=min(map(first,lines[:num]));sample=p[base:base+5616]
        for l in lines[:num]:
            a=np.array([int(i.partition('/')[0])-pv-base for i in l.split()]);assert a.min()>=0 and a.max()<5616
            f.extend(a[list(t)] for t in ([(0,1,2),(0,2,3)] if len(a)==4 else tris(sample[a])))
        pts,idx=reduce_mesh(sample,np.array(f),236 if m=='second' else 330)
        samples=np.column_stack((sample[::15],np.ones(len(sample[::15]))));pinv=np.linalg.pinv(samples)
        verts=[];faces=[]
        for n in range(0,len(lines),num):
            start=min(map(first,lines[n:n+num]));block=p[start:start+5616]
            fit=pinv@block[::15];assert abs(samples@fit-block[::15]).max()<.0002, (m,start)
            verts.append(pts@fit[:3]+fit[3]);faces.append(idx+n//num*len(pts))
        return np.concatenate(verts),np.concatenate(faces),None
    for l in lines:
        items=l.split();a=[int(i.partition('/')[0])-pv for i in items]
        if len(a)==3:tri=[(0,1,2)]
        elif len(a)==4:tri=[(0,1,2),(0,2,3)]
        else:tri=tris(p[a])
        f.extend((a[i],a[j],a[k]) for i,j,k in tri)
        if tex:
            b=[int(i.split('/')[1])-pt for i in items]
            uv.extend((b[i],b[j],b[k]) for i,j,k in tri)
    f=np.array(f);assert f.min()>=0 and f.max()<len(p)
    p,f=clean(p,f)
    if tex:
        uv=np.array(uv); assert uv.min()>=0 and uv.max()<len(vt) and len(f)==len(uv)
        u=vt[uv];u*= {'wood':(3.3,6.2),'floor':(2.3,39.8)}.get(m,(1,1))
        return p,f,u
    if m=='jinshu_gray' and len(f)>15000:
        # Keep the curved wheel rims even if further reduction is possible.
        p,f=reduce_mesh(p,f,17000 if len(f)>60000 else 11500,.075)
    elif m=='fushou' and len(f)>5000:p,f=reduce_mesh(p,f,round(len(f)*.38))
    return p,f,None

def build():
    paintuv=paint();parts={};stats=Counter();uvmap={};offset=1
    obj=(OUT/'cr220j.obj').open('w',encoding='ascii',newline='\n');obj.write('mtllib cr220j.mtl\n')
    def uv_id(pair):
        key=tuple(round(float(z),6) for z in pair)
        if key not in uvmap:
            uvmap[key]=len(uvmap)+1;obj.write('vt %.6f %.6f\n'%key)
        return uvmap[key]
    for name,p,vt,materials,pv,pt in read_obj():
        car='fxd' if name=='shoudiangong' else name.split('_')[0]
        # Front of the first carriage in NTE is +Z. Keep the FXD short, aligning its gangway.
        p[:,1]+=Y_SHIFT
        if car=='fxd':p[:,[0,2]]*=-1;p[:,2]-=5.9
        if car=='ca':p[:,2]+=.15
        if 'zhuan' in name:p[:,1]+=(-.79-p[:,1].min())
        base=name.replace('__','_').replace('outisde','outside').replace('.002','').replace('shoudiangong','fxd_pantograph')
        print(base,flush=True)
        for m,lines in materials.items():
            pos,f,u=geometry(p,vt,lines,m,pv,pt)
            group=base;stage='EXTERIOR';cond='ALL';door='NONE';near=False;sw=m
            if 'inside' in name:
                stage='INTERIOR'
                if m in SEATS or m=='fushou':group=car+'_seating';near=True
            if name.endswith('_light') or name.endswith('light_on'):
                stage='LIGHTS';sw='stop' if 'tail' in name else 'lamp'
            if 'headlight' in name or 'taillight' in name:
                forward=(car=='fxd')==(('headlight' in name)==name.endswith('_on'))
                cond='MOVING_FORWARDS' if forward else 'MOVING_BACKWARDS'
            if not m and 'out' in name and car in ('fxd','kz'):sw='cab_trim'
            if m in ('fxd','kz','cr_logo'):
                # Leave padding for UV overscan instead of repeating the decal edge.
                u=np.clip(u,.001,.999)
                pos[:,0]+=np.sign(pos[:,0])*.002
            texture=TEXTURES.get(m,'palette')
            if u is None:
                texidx=np.full(f.shape,uv_id(paintuv[sw]))
                if name=='kz_outisde' and m=='material_001':
                    # This export combines KZ window surrounds and white skin under a single name.
                    coords=pos[f];height=coords[:,:,1]-Y_SHIFT
                    stripe=(height.min(1)>.84)&(height.max(1)<1.79)&(coords[:,:,2].min(1)>-6.14)&(abs(coords[:,:,0]).min(1)>1.39)
                    texidx[stripe]=uv_id(paintuv['car_black'])
            else:texidx=np.array([[uv_id(pair) for pair in tri] for tri in u])
            for mirror in range(2 if name.startswith('ze__door') else 1):
                xyz=pos.copy();faces=f.copy();tids=texidx.copy()
                if mirror:
                    xyz[:,0]*=-1;faces=faces[:,::-1];tids=tids[:,::-1]
                if 'door' in name:
                    side='LEFT' if xyz[:,0].mean()>0 else 'RIGHT'
                    direction='NEGATIVE' if xyz[:,2].mean()>0 else 'POSITIVE'
                    door=side+'_'+direction;group=car+'_door_'+door.lower()
                white,black=CARS[car]
                part=dict(name=group,stage=stage,mirror=False,skip_rendering_if_too_far=near,door_offset=door,render_condition=cond,positions=[[0,0]],whitelisted_cars=white,blacklisted_cars=black)
                assert parts.setdefault(group,part)==part
                lower_for_rail0(xyz,faces,name)
                xyz=np.round(xyz,6);a,b,c=xyz[faces].transpose(1,0,2)
                keep=np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-10
                faces=faces[keep];tids=tids[keep]
                assert len(faces) and np.isfinite(xyz).all()
                obj.write(f'g {group}\nusemtl {texture}\n')
                obj.writelines('v %.6f %.6f %.6f\n'%tuple(x) for x in xyz)
                obj.writelines('f %d/%d %d/%d %d/%d\n'%tuple(r) for r in np.stack((faces+offset,tids),axis=2).reshape(-1,6))
                offset+=len(xyz);stats[car]+=len(faces)
    obj.close();print('Triangles:',stats)
    write_json(OUT/'properties.json',dict(transport_mode='TRAIN',length=25,width=2,door_max=15,parts=list(parts.values())))
    train=dict(name='CR220J 复兴号 · 动力集中型动车组',color='2DABCA',description='FXD1D + ZE × (N−3) + CA + KZ | 26 m / 辆，建议 4 辆以上',base_train_type='train_25_2',model=PREFIX+'cr220j.obj',model_properties=PREFIX+'properties.json',texture_id=PREFIX+'palette',flipV=True,door_animation_type='PLUG_FAST',render_door_overlay=False,rider_offset=PLATFORM_Y,gangway_connection_id='mtr:textures/entity/sp1900',train_barrier_id='',has_gangway_connection=True,speed_sound_base_id='class_802',speed_sound_count=120,door_sound_base_id='class_802',door_close_sound_time=1,accel_sound_at_coast=False,const_playback_speed=False)
    write_json(OUT.parent/'mtr_custom_resources.json',{'custom_trains':{'cr220j':train}})
    write_json(PACK/'pack.mcmeta',dict(pack=dict(pack_format=15,description='§bCR220J §f复兴号 · 动力集中型动车组\n§7MTR 3 + NTE · 武汉地铁 0 高度轨道')))

if __name__=='__main__':build()
