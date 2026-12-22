for p in (.5, .6, .7, .85, .95):
    q = p**20
    print("p, exact, zero in 100, zero in 10000:", p, q, (1-q)**100, (1-q)**10000)
assert .92 < (1-.7**20)**100 < .93
