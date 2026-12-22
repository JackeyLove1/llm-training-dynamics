import math

eta = .1
for rho in (0., .25, .5, 1.):
    w = 1.
    for _ in range(300):
        w -= eta * (rho*(w-1) + (1-rho)*(w+1))
    print(rho, w)
    assert math.isclose(w, 2*rho-1, abs_tol=1e-12)
    assert abs(.5*(w-1)**2 - 2*(1-rho)**2) < 1e-12
