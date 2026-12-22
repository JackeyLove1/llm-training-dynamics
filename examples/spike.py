def loss(w, target):
    return (w-target)**2 / 2

for w, y in [(0., 10.), (10., 0.)]:
    before = loss(w, y)
    change = loss(w, y) - loss(0., y)
    batch = loss(0., y) - loss(0., 0.)
    w_next = w - 0.1*(w-y)
    print(before, change, batch, loss(w_next, 0.))
    assert before == 50 and change + batch == before
