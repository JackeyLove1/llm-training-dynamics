import math

p = 31
u = [(math.cos(2*math.pi*k/p), math.sin(2*math.pi*k/p)) for k in range(p)]
for a, (x, y) in enumerate(u):
    for b, (s, t) in enumerate(u):
        c, d = x*s - y*t, y*s + x*t
        scores = [c*i + d*j for i, j in u]
        assert scores.index(max(scores)) == (a+b) % p
print("all", p*p, "pairs decoded")
