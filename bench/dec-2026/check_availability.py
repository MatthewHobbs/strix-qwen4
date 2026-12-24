import random
from availability import free_windows

rng = random.Random(1207)
for _ in range(1200):
    lo = rng.randrange(-9, 8)
    hi = lo + rng.randrange(13)
    minimum = rng.randrange(1, 8)
    busy = [tuple(sorted(rng.choices(range(-15, 22), k=2))) for _ in range(rng.randrange(13))]
    free = [t for t in range(lo, hi) if not any(a <= t < b for a, b in busy)]
    expected = []
    for t in free:
        if expected and expected[-1][1] == t:
            expected[-1] = (expected[-1][0], t + 1)
        else:
            expected.append((t, t + 1))
    expected = [(a, b) for a, b in expected if b - a >= minimum]
    got = free_windows((lo, hi), iter(busy), minimum)
    assert got == expected, ((lo, hi), busy, minimum, expected, got)
for args in [((4, 2), []), ((2, 2), [(4, 3)]), ((0, 5), [(12, 10)]), ((0, 5), [], 0)]:
    try:
        free_windows(*args)
    except ValueError:
        continue
    raise AssertionError(('Missing ValueError', args))
assert free_windows((0, 10**12), [(3, 5), (5, 7), (9, 9)], 3) == [(0, 3), (7, 10**12)]
busy = [(i * 2, i * 2 + 1) for i in range(20000)]
assert len(free_windows((0, 40000), reversed(busy))) == 20000
print('PASS: 1200 oracle cases, 4 invalid inputs, large span and 20K bookings')
