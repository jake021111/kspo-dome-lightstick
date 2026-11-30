import pickle, numpy as np, collections, trimesh, fast_simplification
geoms, inst = pickle.load(open('dome.pkl','rb'))
IN=0.0254
def key(v,t): return (len(t), tuple(sorted(int(round(x*10)) for x in (v.max(0)-v.min(0))*IN)))
keys=[key(*geoms[g]) for g,_ in inst]; cnt=collections.Counter(keys)
center_xy=np.array([105.41,72.08])
parts=[]  # (centroid world m, verts world m, tris)
anchors={(20,(0,4,4)):'lower_a',(4,(4,5,5)):'upper'}
anc=[]
for (g,M),k in zip(inst,keys):
    if not (max(k[1])<=10 and cnt[k]>=300): continue
    v,t=geoms[g]; w=(np.c_[v,np.ones(len(v))]@M.T)[:,:3]*IN
    parts.append((w.mean(0),w,t))
    if k in anchors: anc.append((anchors[k], w.mean(0)))
C=np.array([p[0] for p in parts])
from scipy.spatial import cKDTree
tree=cKDTree(C[:,:2])
for want in ('lower_a','upper'):
    # pick an anchor in the middle of the bowl, average neighbourhood
    cand=[a for kind,a in anc if kind==want]
    a=cand[len(cand)//2]
    idx=tree.query_ball_point(a[:2],0.40)
    V=[];T=[];b=0
    for i in idx:
        _,w,t=parts[i]
        if abs(w.mean(0)[2]-a[2])>1.0: continue
        V.append(w);T.append(t+b);b+=len(w)
    V=np.vstack(V);T=np.vstack(T)
    floor=V[:,2].min(); eye=np.array([a[0],a[1],floor+1.15])
    f=center_xy-a[:2]; f/=np.linalg.norm(f)
    d=V-eye
    # local: x right, y up, z forward (toward arena centre)
    loc=np.c_[d[:,0]*f[1]-d[:,1]*f[0], d[:,2], d[:,0]*f[0]+d[:,1]*f[1]]
    # sign check: local +x must equal three.js right for yaw convention (f.z,-f.x) in Y-up world (x, z=-y)
    m=trimesh.Trimesh(loc,T,process=True)
    print(want,'parts',len(idx),'tris',len(m.faces),'bounds',m.bounds.round(2).tolist())
    vs,fs=(m.vertices,m.faces) if len(m.faces)<=400 else fast_simplification.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),target_count=400)
    ms=trimesh.Trimesh(vs,fs,process=False); ms.export(f'chair_{want}.glb'); print(' simplified',len(fs))
    # quick side + front render
    from PIL import Image, ImageDraw
    img=Image.new('RGB',(600,300),'white'); dr=ImageDraw.Draw(img)
    for (ax,ay),ox in (((2,1),0),((0,1),300)):
        P=ms.vertices[ms.faces]
        for tri in P:
            pts=[(ox+150+p[ax]*220, 250-(p[1]+1.2)*220) for p in tri]
            dr.polygon(pts,outline=(40,40,120))
    img.save(f'chair_{want}.png')
