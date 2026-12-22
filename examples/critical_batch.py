# L(x) = x²/2，在 x=1 处用两个等概率噪声点精确计算期望
for B in [1, 4, 16, 64, 256]:
    def drop(lr):
        sigma = (16 / B)**.5
        losses = [(1 - lr*(1+e))**2 / 2 for e in [-sigma, sigma]]
        return .5 - sum(losses)/2
    best = max((k/10000 for k in range(10001)), key=drop)
    print(B, best, drop(best))
    assert abs(best - B/(B+16)) < .0001
