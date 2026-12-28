"""Python port of Song et al. (2022) latent-cause particle filter (RL variant, maxpost),
from simu_particle_filter.m (github.com/mingyus/fear-extinction-latent-cause-inference)."""
import numpy as np

SHOCKS = {"standard": [], "gradual": [1, 3, 6, 10, 15], "reverse": [1, 6, 10, 13, 15]}
KMAX = 12


def protocol(exp, cond):
    """Features F [T,2] (tone, shock) and inter-trial intervals in hours [T-1]."""
    n_ext = 24
    F = [(1, 1)] * 3 + [(1, 1 if i in SHOCKS[cond] else 0) for i in range(1, n_ext + 1)]
    iti = 180.0
    iv = [iti, iti + 40, 24 * 3600] + [iti] * (n_ext - 1)
    if exp == 1:
        F += [(1, 0)] * 8
        iv += [24 * 3600] + [iti] * 3 + [30 * 24 * 3600] + [iti] * 3
    else:
        F += [(0, 1)] * 2 + [(1, 0)] * 4
        iv += [24 * 3600, iti, 24 * 3600] + [iti] * 3
    return np.array(F, float), np.array(iv) / 3600.0


def simulate(pars, exp, cond, n_particles=3000, seed=0, maxpost=True):
    alpha, A, slope, base, e0t, e1t, e0s, e1s, v0t, v0s = pars[:10]
    eta0 = np.array([e0t, e0s]); eta1 = np.array([e1t, e1s]); v0 = np.array([v0t, v0s])
    rng = np.random.default_rng(seed)
    F, iv = protocol(exp, cond)
    T, P = len(F), n_particles
    t = np.r_[0.0, np.cumsum(iv)]
    c = np.zeros((T, P), int)
    ncause = np.zeros(P, int)
    K = np.zeros((P, KMAX))               # kernel sum per cause at the current time
    V = np.zeros((P, KMAX, 2))            # values per cause and feature
    pred = np.zeros(T)
    ar = np.arange(P)
    for i in range(T):
        if i > 0:
            K *= np.exp(-slope * (t[i] - t[i - 1]))
        if i == 0:
            ci = np.zeros(P, int); isnew = np.ones(P, bool)
        else:
            w = A * K + base
            w[np.arange(KMAX)[None, :] >= ncause[:, None]] = 0.0
            w[ar, np.minimum(ncause, KMAX - 1)] = np.where(ncause < KMAX, alpha, w[ar, KMAX - 1])
            cm = np.cumsum(w, 1); cm /= cm[:, -1:]
            ci = (rng.random(P)[:, None] > cm).sum(1)
            isnew = ci >= ncause
        V[ar[isnew], ci[isnew]] = v0
        ncause = np.where(isnew, ci + 1, ncause)
        c[i] = ci
        pf = V[ar, ci]                     # [P,2]
        lik = np.where(F[i] == 1, pf, 1 - pf)
        logw = np.log(lik).sum(1)
        predict = pf[:, 1]
        pred[i] = np.sum(lik[:, 0] / lik[:, 0].sum() * predict)
        eta = np.where(F[i] == 1, eta1, eta0)
        V[ar, ci] = pf + eta * (F[i] - pf)
        K[ar, ci] += 1.0
        if i > 0:
            w = np.exp(logw - logw.max()); w /= w.sum()
            idx = rng.choice(P, P, p=w)
            c, ncause, K, V = c[:, idx], ncause[idx], K[idx], V[idx]
        if maxpost and i < T - 1 and iv[i] > 23:
            seqs, inv, counts = np.unique(c[: i + 1].T, axis=0, return_inverse=True, return_counts=True)
            best = np.flatnonzero(counts == counts.max())
            keep = np.flatnonzero(np.isin(inv.ravel(), best))
            idx = rng.choice(keep, P)
            c, ncause, K, V = c[:, idx], ncause[idx], K[idx], V[idx]
    return pred
