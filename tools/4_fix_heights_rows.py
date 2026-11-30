"""Fix wrongly low seat heights and number the rows of each section.

Run after 3_sections.py, from the folder that holds assets/seats.json.

A few hundred chairs next to aisle railings get their floor height from the
railing posts, which reach down to the aisle, so their eye height comes out
too low. Each such seat takes the median height of seats in the same section
at the same distance from the arena centre. Rows are then the distinct
terrace heights of each section, counted from the front.
"""
import json
import numpy as np

PATH = 'assets/seats.json'
s = json.load(open(PATH))
E = np.array(s['pos']).reshape(-1, 3)
sec = np.array(s['section'])
r = np.hypot(E[:, 0], E[:, 2])

fixed = 0
for _ in range(3):
    for k in range(1, 53):
        idx = np.where(sec == k)[0]
        for i in idx:
            near = idx[(np.abs(r[idx] - r[i]) < 0.45) & (idx != i)]
            if len(near) < 4:
                continue
            med = np.median(E[near, 1])
            if abs(E[i, 1] - med) > 0.4:
                E[i, 1] = med
                fixed += 1
print('fixed seats', fixed)

row = np.zeros(len(E), int)
rows = {}
for k in range(1, 53):
    idx = np.where(sec == k)[0]
    h = E[idx, 1]
    hs = np.sort(h)
    lab = np.r_[0, np.cumsum(np.diff(hs) > 0.08)]
    cent = np.array([hs[lab == g].mean() for g in range(lab.max() + 1)])
    big = np.where(np.bincount(lab) >= 4)[0]          # 1–3 seat "rows" are noise
    row[idx] = np.abs(h[:, None] - cent[big][None, :]).argmin(1) + 1
    rows[str(k)] = int(len(big))

s['pos'] = np.round(E, 2).ravel().tolist()
s['row'] = row.tolist()
s['rows'] = rows
for k in range(1, 53):
    s['sectionCenter'][str(k)] = [round(float(v), 2) for v in E[sec == k].mean(0)]
json.dump(s, open(PATH, 'w'), separators=(',', ':'))
