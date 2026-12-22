a, b, k = .34, .28, 10

def cost(s):
    return b*k**(-a*s) + a*k**(-b*(1-s))

grid = min((i/10000 for i in range(10001)), key=cost)
exact = b / (a + b)
print(grid, exact, k**exact, k**(1-exact))
assert abs(grid-exact) < 1e-4
assert cost(exact) < cost(0.5)
