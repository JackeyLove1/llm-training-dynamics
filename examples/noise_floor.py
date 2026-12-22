from math import isclose

# λ = 1，噪声方差 = 1，起点 x = 1
for eta in (1.8, 1.2, 1., .2):
    mean, q = 1., 1.
    for t in range(1, 101):
        mean = (1-eta)*mean
        q = (1-eta)**2*q + eta**2
        if t == 1:
            print("learning rate, residual bias:", eta, abs(mean))
    assert isclose(q, eta/(2-eta))
assert abs(1-1.2) < abs(1-1.8)
