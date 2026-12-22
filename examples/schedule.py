import math

def lr(t, W=6, T=60, peak=.3, floor=.03):
    if t <= W:
        return peak * t / W
    u = (t - W) / (T - W)
    return floor + (peak - floor) * (1 + math.cos(math.pi*u)) / 2

for warm in (False, True):
    x = 1.
    for t in range(1, 7):
        x *= 1 - (lr(t) if warm else .3) * (12 if t <= 3 else 3)
        if t == 3:
            print(warm, abs(x))
            assert math.isclose(abs(x), .064 if warm else 17.576)
assert math.isclose(lr(6), .3) and math.isclose(lr(60), .03)
