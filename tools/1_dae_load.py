import sys, pickle, numpy as np, collections
from lxml import etree
path = sys.argv[1]
NS = '{http://www.collada.org/2005/11/COLLADASchema}'
def T(e): return e.tag.replace(NS,'')
geoms = {}   # id -> (verts Nx3, tris Mx3)
keep = []
for ev, el in etree.iterparse(path, events=('end',), huge_tree=True):
    t = T(el)
    if t == 'geometry':
        mesh = el.find(NS+'mesh')
        if mesh is None: el.clear(); continue
        srcs = {s.get('id'): s for s in mesh.findall(NS+'source')}
        vmap = {}
        for v in mesh.findall(NS+'vertices'):
            for i in v.findall(NS+'input'):
                if i.get('semantic') == 'POSITION': vmap[v.get('id')] = i.get('source')[1:]
        allv = []; allt = []; base = 0
        for prim in mesh:
            pt = T(prim)
            if pt not in ('triangles','polylist'): continue
            ins = prim.findall(NS+'input')
            stride = max(int(i.get('offset',0)) for i in ins)+1
            vin = [i for i in ins if i.get('semantic')=='VERTEX'][0]
            off = int(vin.get('offset',0)); sid = vmap.get(vin.get('source')[1:])
            if sid is None or sid not in srcs: continue
            fa = srcs[sid].find(NS+'float_array')
            pos = np.fromstring(fa.text or '', sep=' ').reshape(-1,3)
            pe = prim.find(NS+'p')
            if pe is None or not pe.text: continue
            idx = np.fromstring(pe.text, sep=' ', dtype=np.int64)[off::stride]
            if pt == 'polylist':
                vc = np.fromstring(prim.find(NS+'vcount').text, sep=' ', dtype=np.int64)
                tris = []; k = 0
                for c in vc:
                    for j in range(1, c-1): tris.append((idx[k], idx[k+j], idx[k+j+1]))
                    k += c
                tri = np.array(tris, dtype=np.int64).reshape(-1,3)
            else:
                tri = idx.reshape(-1,3)
            allv.append(pos); allt.append(tri + base); base += len(pos)
        if allv:
            geoms[el.get('id')] = (np.vstack(allv).astype(np.float32), np.vstack(allt).astype(np.int32))
        el.clear()
    elif t in ('library_nodes','visual_scene'):
        keep.append((t, el))
lib = {}
for t, ln in keep:
    if t == 'library_nodes':
        for n in ln.iter(NS+'node'):
            if n.get('id'): lib[n.get('id')] = n
inst = []  # (geom id, 4x4 world)
def mat(n):
    M = np.eye(4)
    for c in n:
        tg = T(c)
        if tg == 'matrix': M = M @ np.array(c.text.split(), float).reshape(4,4)
        elif tg == 'translate': X=np.eye(4); X[:3,3]=np.array(c.text.split(),float); M=M@X
        elif tg == 'scale': X=np.diag(list(map(float,c.text.split()))+[1]); M=M@X
    return M
def walk(n, M, d=0):
    M = M @ mat(n)
    for c in n:
        tg = T(c)
        if tg == 'instance_geometry':
            g = c.get('url')[1:]
            if g in geoms: inst.append((g, M))
        elif tg == 'instance_node':
            t2 = lib.get(c.get('url')[1:])
            if t2 is not None and d < 50: walk(t2, M, d+1)
        elif tg == 'node': walk(c, M, d+1)
for t, vs in keep:
    if t == 'visual_scene':
        for n in vs.findall(NS+'node'): walk(n, np.eye(4))
print('geoms', len(geoms), 'instances', len(inst))
pickle.dump((geoms, inst), open('dome.pkl','wb'), protocol=4)
cnt = collections.Counter(g for g,_ in inst)
print('top geometries by instance count:')
for g, c in cnt.most_common(30):
    v, t = geoms[g]; sz = (v.max(0)-v.min(0))*0.0254
    print(f'  {g:10s} x{c:6d} tris {len(t):6d} size_m {sz.round(2)}')
tot = sum(len(geoms[g][1]) for g,_ in inst)
print('total world triangles', tot)
