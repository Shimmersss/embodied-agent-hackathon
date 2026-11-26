"""Pairwise axis-aligned footprint check of case layouts, like the X2Real layout solver (multi_box). Touching is
allowed; objects stacked on purpose (z differs) are skipped. Usage: python check_layouts.py [case ids]"""
import math, sys
sys.path.insert(0, ".")
import shida_cases as S
def aabb(name, o):
    x, y = o["pos"][:2]; yaw = o["yaw"] or 0
    if name == "box":
        ex = S.BOX_L/2*abs(math.cos(yaw)) + S.BOX_W/2*abs(math.sin(yaw)); ey = S.BOX_L/2*abs(math.sin(yaw)) + S.BOX_W/2*abs(math.cos(yaw))
    elif name == "card":
        bars = o["asset"].split("_o")[-1]
        ex, ey = (0.05, 0.072) if set(bars) <= {"W", "N"} else ((0.016 * len(bars) + 0.02) / 2, 0.04)
    elif o["asset"].startswith("shida_towel_d5_"):
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        x_half, y_half = (dim / 2 for dim in S.D5_SIZE)
        ex, ey = c * x_half + s * y_half, s * x_half + c * y_half
    elif name.startswith("tape"): ex = ey = 0.045
    elif name.startswith("plate"): ex = ey = 0.09
    elif name.startswith("cube"):
        h = 0.0135; c, s = abs(math.cos(yaw)), abs(math.sin(yaw)); ex = ey = h*(c + s)
    else: ex = ey = 0.03
    return x-ex, x+ex, y-ey, y+ey
ids = sys.argv[1:] or list(S.CASES)
for cid in ids:
    o = S.CASES[cid]["objects"]; bad = []
    n = list(o)
    for i in range(len(n)):
        for j in range(i+1, len(n)):
            a, b = n[i], n[j]
            if abs(o[a]["pos"][2] - o[b]["pos"][2]) > 0.015 and "box" not in (a, b): continue     # stacked on purpose
            A, B = aabb(a, o[a]), aabb(b, o[b])
            if A[0] < B[1] - 1e-9 and B[0] < A[1] - 1e-9 and A[2] < B[3] - 1e-9 and B[2] < A[3] - 1e-9:
                bad.append((a, b))
    print(cid, "OK" if not bad else bad)
