import pickle, numpy as np, collections, json, trimesh, fast_simplification
from scipy.spatial import cKDTree
geoms, inst = pickle.load(open('dome.pkl','rb'))
IN = 0.0254
def key(v,t): return (len(t), tuple(sorted(int(round(x*10)) for x in (v.max(0)-v.min(0))*IN)))
keys = [key(*geoms[g]) for g,_ in inst]
cnt = collections.Counter(keys)
anchors = {(4,(4,5,5)):'upper', (20,(0,4,4)):'lower_a', (20,(0,3,4)):'lower_b'}
seat_pts=[]; seat_kind=[]; chair_pts=[]; struct_v=[]; struct_t=[]; base=0
for (g,M),k in zip(inst,keys):
    v,t = geoms[g]
    w = (np.c_[v, np.ones(len(v))] @ M.T)[:,:3]*IN
    small = max(k[1]) <= 10
    if small and cnt[k] >= 300:
        chair_pts.append(w)
        if k in anchors: seat_pts.append(w.mean(0)); seat_kind.append(anchors[k])
        continue
    struct_v.append(w); struct_t.append(t+base); base += len(w)
seat = np.array(seat_pts); chair = np.vstack(chair_pts)
center_xy = (np.percentile(seat[:,:2],0.5,0)+np.percentile(seat[:,:2],99.5,0))/2
print('seats', len(seat), 'center', center_xy.round(2))
# floor under each seat = min z of chair parts within 0.35 m horizontally
tree = cKDTree(chair[:,:2])
floor = np.array([chair[idx,2].min() if (idx:=tree.query_ball_point(p[:2], 0.35)) else p[2]-0.5 for p in seat])
V = np.vstack(struct_v); T = np.vstack(struct_t)
print('structure tris', len(T), 'verts', len(V))
arena_floor = float(np.percentile(floor, 0.1))
print('arena floor z', round(float(arena_floor),2))
def to3(p):  # Z-up meters -> Y-up, centred
    q = p.copy(); q[:,0]-=center_xy[0]; q[:,1]-=center_xy[1]; q[:,2]-=arena_floor
    return np.c_[q[:,0], q[:,2], -q[:,1]]
# merge duplicate verts then simplify
W = to3(V)
tc = W[T].mean(1)
rr = np.hypot(tc[:,0], tc[:,2]); keepf = (rr < 72) & (tc[:,1] > -1.0) & ~((rr < 24) & (tc[:,1] > 0.3))
Tk = T[keepf]; tck = W[Tk].mean(1); rk = np.hypot(tck[:,0], tck[:,2])
Es = to3(np.c_[seat[:,:2], floor + 1.15]); re = np.hypot(Es[:,0], Es[:,2])
bins = np.arange(0, 80, 2.0); env = np.full(len(bins), 0.0)
for j,b in enumerate(bins):
    mm = (re >= b-3) & (re < b+3)
    env[j] = Es[mm,1].max() if mm.any() else np.nan
# beyond the last seat ring keep the outer top seat height; inside first ring use 0
last = np.nanmax(np.where(np.isnan(env), -1, np.arange(len(env))))
env[int(last)+1:] = env[int(last)]
env = np.nan_to_num(env, nan=0.0)
lim = np.interp(rk, bins, env) + 3.0
roof = tck[:,1] > lim
print('roof tris', int(roof.sum()), 'bowl tris', int((~roof).sum()))
for name, sel, red in (('dome_structure.glb', ~roof, 0.8), ('dome_roof.glb', roof, 0.85)):
    mm = trimesh.Trimesh(W, Tk[sel], process=True); mm.remove_unreferenced_vertices()
    vs, fs = fast_simplification.simplify(mm.vertices.astype(np.float32), mm.faces.astype(np.int32), target_reduction=red)
    trimesh.Trimesh(vs, fs, process=False).export(name)
    print(name, len(fs))
eye = seat.copy(); eye[:,2] = floor + 1.15
E = to3(eye)
json.dump({'count': len(E), 'kind': seat_kind, 'eye': np.round(E,2).tolist()}, open('seats.json','w'))
import os; print('glb MB', os.path.getsize('dome_structure.glb')/1e6, os.path.getsize('dome_roof.glb')/1e6, 'json MB', os.path.getsize('seats.json')/1e6)
print('eye height range', E[:,1].min().round(1), E[:,1].max().round(1))
