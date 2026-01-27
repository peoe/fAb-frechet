from functools import partial
from time import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps

from lib import eval_fAb_krylov_sparse, scalar_gradient_descent

rng = np.random.default_rng(2222)

N = 100
T = 1
h = 1e-2
xx, dx = np.linspace(-1, 1, N, retstep=True)

# 2D FD Laplace
id = sps.eye_array(N)
lapl = sps.diags_array([1, -2, 1], offsets=[-1, 0, 1], shape=(N, N), format="lil")
lapl[[0, -1], [-1, 0]] = 1
mat = 1 / (dx**2) * (sps.kron(id, lapl) + sps.kron(lapl, id))
A = lambda param: param * mat

# rhs with central block
b = np.zeros((N, N))
b[: N // 2, : N // 2] = 10
b = b.flatten()
n = len(b)

# select random parameter for ref solution
prange = np.linspace(0.5, 2, 2 * N + 1)
refp = 0.85  # 1.5

# ref solution
y = sps.linalg.expm_multiply(T * A(refp), b)
# plt.figure()
# plt.imshow(y.reshape(N, N))
# plt.axis("off")
# plt.savefig("figs/ref_sol.jpg", bbox_inches="tight", pad_inches=0)

# # plot for errors over parameter space
# from tqdm import tqdm
# perrs = []
# for p in tqdm(prange, ncols=80):
#     xp = sps.linalg.expm_multiply(T * A(p), b)
#     perrs.append(np.linalg.norm(y - xp) / np.linalg.norm(y))

# plt.figure()
# plt.semilogy(prange, perrs)
# plt.xlabel(r"Parameter $\sigma$")
# plt.ylabel("Relative error")
# plt.savefig("figs/perrs.jpg", bbox_inches="tight", pad_inches=0)

### PARAMETER FITTING

maxits = 50
step = 1
rge = range(step, maxits + step, step)
initp = 1


def sol(y, mat, b, T):
    expv = sps.linalg.expm_multiply(T * mat, b)
    x = y - expv
    return x, expv


def func_ex(param, y, Af, b, T):
    _A = Af(param)
    x, _ = sol(y, _A, b, T)
    return np.linalg.norm(x) ** 2 * N


ex_time = 0.0
semi_time = 0.0


def func_and_grad_ex(param, y, Af, b, T, mat):
    global ex_time
    _E = mat  # del_param A(param)
    _A = Af(param)
    bp = np.pad(b, (mat.shape[0], 0))
    bmat = sps.block_array([[_A, _E], [None, _A]])
    tic = time()
    expv = sps.linalg.expm_multiply(T * bmat, bp)
    toc = time()
    ex_time += toc - tic
    exp_m, L_exp = expv[n:], -T * expv[:n]
    x = y - exp_m
    df = 2 * (x @ L_exp) * N
    r = np.linalg.norm(x) ** 2 * N
    return r, df


def func_and_grad_semi(param, y, Af, b, T, mat, maxits):
    global semi_time
    _E = mat  # del_param A(param)
    _A = Af(param)
    tic = time()
    _, L_exp = eval_fAb_krylov_sparse(sps.linalg.expm, T * _A, b, _E, maxits)
    toc = time()
    semi_time += toc - tic
    x, _ = sol(y, _A, b, T)
    L_exp *= -T
    df = 2 * (x @ L_exp) * N
    r = np.linalg.norm(x) ** 2 * N
    return r, df


print("RUNNING EXACT GRAD DESC...")
tic = time()
pstar_ex, phist_ex, fhist_ex = scalar_gradient_descent(
    partial(func_ex, y=y, Af=A, b=b, T=T),
    partial(func_and_grad_ex, y=y, Af=A, b=b, T=T, mat=mat),
    initp,
    step_size=5e-1,
)
toc = time()
print(f"EXACT TOOK {toc - tic} SECONDS AND {len(phist_ex) - 1} ITERATIONS.")
print(f"BLOCK COMPS TOOK {ex_time} SECONDS.")

print("RUNNING GRAD DESC WITH SEMI KRYLOV...")
tic = time()
pstar_semi, phist_semi, fhist_semi = scalar_gradient_descent(
    partial(func_ex, y=y, Af=A, b=b, T=T),
    partial(func_and_grad_semi, y=y, Af=A, b=b, T=T, mat=mat, maxits=maxits),
    initp,
    step_size=5e-1,
)
toc = time()
print(f"KRYLOV TOOK {toc - tic} SECONDS AND {len(phist_semi) - 1} ITERATIONS.")
print(f"BLOCK COMPS TOOK {semi_time} SECONDS.")

plt.rcParams.update({'font.size': 16})
plt.figure()
rge_ex = range(1, len(fhist_ex) + 1)
rge_semi = range(1, len(fhist_semi) + 1)
plt.semilogy(rge_ex, fhist_ex, label="Exact")
plt.semilogy(rge_semi, fhist_semi, label="Modified Arnoldi")
plt.legend()
plt.xlabel("Iteration")
plt.ylabel("Objective function value")
plt.savefig("figs/heat_conv.pgf")
plt.title("Gradient Descent Convergence of Objective Function")
plt.figure()
plt.plot(rge_ex, phist_ex, label="Exact")
plt.plot(rge_semi, phist_semi, label="Modified Arnoldi")
plt.axhline(refp, linestyle="--", color="k", label="True")
plt.legend()
plt.xlabel("Iteration")
plt.ylabel("Parameter value")
plt.savefig("figs/heat_param.pgf", bbox_inches="tight")
plt.title("Gradient Descent Convergence of Parameter Value")

plt.show()
