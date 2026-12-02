import sys, numpy as np
import adaptive_precision_microbenchmark as m


def run(seed, tau=0.50):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.06, size=(m.N_OUT, m.N_IN))
    packed = [m.pack_row(W[r]) for r in range(m.N_OUT)]
    gs = rng.lognormal(0, 0.75, size=m.GROUPS)
    X = rng.normal(0, 1, size=(m.N_SAMPLES, m.GROUPS, m.GROUP)) * gs[None, :, None]
    mask = rng.random(size=X.shape) < 0.012
    X += mask * rng.normal(0, 9, size=X.shape)
    X = X.reshape(m.N_SAMPLES, m.N_IN)
    corr = {"block-aware": [], "group-naive": []}
    viol = 0
    checks = 0
    for x in X:
        l1 = np.sum(np.abs(x.reshape(m.GROUPS, m.GROUP)), axis=1)
        for row in packed:
            gb = l1 * row.rmax
            for pol in corr:
                fetched = m.choose_blocks(gb, tau, pol)
                yref = float(np.dot(x, row.ref_w))
                y = m.output_with_blocks(row, x, fetched)
                bound = m.certified_remaining_bound(gb, fetched)
                if abs(y - yref) > bound + 1e-9 * max(1, abs(yref)):
                    viol += 1
                checks += 1
                corr[pol].append(int(fetched.sum()) * m.BLOCK_BYTES)
    a = np.mean(corr["block-aware"])
    n = np.mean(corr["group-naive"])
    return a, n, (1 - a / n) * 100, viol, checks


for s in range(6005, 6010):
    a, n, save, v, c = run(s)
    print(s, a, n, save, v, c)
