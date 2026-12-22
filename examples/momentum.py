def run(eta, beta, steps=60):
    y, v = 1.55, 0.0
    for _ in range(steps):
        v = beta*v + 8*y
        y -= eta*v
    return y

for eta, beta in [(0.1, 0), (0.25, 0), (0.3, 0), (0.3, 0.6)]:
    print(eta, beta, run(eta, beta))
assert abs(run(0.25, 0)) == 1.55
assert abs(run(0.3, 0)) > 1e6 and abs(run(0.3, 0.6)) < 1e-5
