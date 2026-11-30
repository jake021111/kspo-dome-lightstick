import json, numpy as np
lab = {1:(608,430),2:(697,420),3:(775,420),4:(858,435),5:(985,540),6:(1040,610),7:(1075,690),8:(1090,790),9:(1070,875),10:(1040,960),11:(990,1045),12:(860,1145),13:(780,1165),14:(692,1165),15:(608,1150),16:(447,1015),17:(395,945),18:(362,865),19:(345,775),20:(358,690),21:(388,600),22:(437,525),
23:(425,295),24:(548,250),25:(660,240),26:(770,230),27:(882,250),28:(990,290),29:(1075,355),30:(1160,430),31:(1225,525),32:(1265,615),33:(1290,720),34:(1280,860),35:(1260,960),36:(1220,1050),37:(1157,1140),38:(1080,1250),39:(985,1290),40:(880,1340),41:(780,1355),42:(662,1355),43:(510,1330),44:(395,1295),45:(270,1185),46:(205,1095),47:(162,965),48:(150,860),49:(150,760),50:(170,650),51:(222,540),52:(290,465)}
exp = {**{i:282 for i in (1,2,3,4,12,13,14,15)}, **{i:292 for i in range(5,12)}, 16:310,17:310,18:311,19:311,20:312,21:310,22:308,23:417,24:270,25:236,26:217,27:248,28:247,29:244,30:259,31:306,32:326,33:250,34:245,35:326,36:306,37:269,38:241,39:248,40:248,41:219,42:244,43:277,44:288,45:329,46:221,47:206,48:116,49:104,50:176,51:160,52:233}
cx, cy = 718, 788
ang = {k: np.arctan2(-(y-cy), x-cx) for k,(x,y) in lab.items()}
s = json.load(open('seats.json')); E = np.array(s['eye']); K = np.array(s['kind'])
inner = K != 'upper'
a0 = np.arctan2(-E[:,2], E[:,0])
def assign(theta, mirror):
    a = (-a0 if mirror else a0) + theta
    out = np.zeros(len(E), int)
    for ring, ids in ((inner, range(1,23)), (~inner, range(23,53))):
        ids = list(ids); A = np.array([ang[i] for i in ids])
        d = np.abs(np.angle(np.exp(1j*(a[ring][:,None]-A[None,:]))))
        out[ring] = np.array(ids)[d.argmin(1)]
    return out
best=None
for mirror in (False, True):
    for th in np.radians(np.arange(0,360,1.0)):
        sec = assign(th, mirror); c = np.bincount(sec, minlength=53)
        err = sum(abs(c[i]-exp[i]) for i in exp)
        if best is None or err < best[0]: best=(err, th, mirror)
err, th, mirror = best
print('best err', err, 'deg', round(np.degrees(th)), 'mirror', mirror, 'total expected', sum(exp.values()))
# refine 0.1 deg
for t in np.radians(np.arange(np.degrees(th)-1, np.degrees(th)+1, 0.1)):
    sec = assign(t, mirror); c=np.bincount(sec,minlength=53); e=sum(abs(c[i]-exp[i]) for i in exp)
    if e<err: err,th=e,t
sec = assign(th, mirror); c=np.bincount(sec,minlength=53)
print('refined err', err, 'deg', round(np.degrees(th),1))
print(' '.join(f'{i}:{c[i]}/{exp[i]}' for i in range(1,53)))
s['section'] = sec.tolist(); s['align'] = {'theta_deg': float(np.degrees(th)), 'mirror': bool(mirror)}
json.dump(s, open('seats.json','w'))
