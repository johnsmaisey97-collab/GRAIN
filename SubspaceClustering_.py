import torch
import torch.nn.functional as F

device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")

def ssc(X, lambda_=50, tol=1e-6, max_iter=1000, rho = 1.1,max_mu = 1e30, mu = 1e-6):
    d, n = X.shape
    device = X.device
    xtx = torch.mm(X.t(), X)
    eye = torch.eye(n).to(device)
    inv_x = torch.inverse(xtx + eye)
    J = torch.zeros(n, n, device=device)  # Initialize J as (n, n) matrix
    E = torch.zeros(d, n, device=device)  # Initialize E as (n, n) matrix
    Z = J
    Y1 = torch.zeros(d, n, device=device)
    Y2 = torch.zeros(n, n, device=device)
    iter = 0
    while iter < max_iter:
        iter += 1
        temp = Z + Y2 / mu
        J = torch.clamp(temp - 1 / mu, min=0) - torch.clamp(-temp - 1 / mu, min=0)
        J = J - torch.diag(torch.diag(J))  # Jii = 0
        Z = torch.mm(inv_x, xtx - torch.mm(X.t(), E)+ J + (torch.mm(X.t(), Y1) - Y2) / mu)
        xmaz = X - torch.mm(X, Z)
        temp = X - torch.mm(X, Z) + Y1 / mu
        E = mu * temp / (2 * lambda_ + mu)
        leq1 = xmaz - E
        leq2 = Z - J
        stopC = torch.max(torch.max(torch.abs(leq1)), torch.max(torch.abs(leq2)))
        # if iter == 1 or iter % 50 == 0 or stopC < tol:
        #     print(f'iter {iter}, mu={mu:.2e}, stopALM={stopC:.3e}')

        if stopC < tol:
            break
        else:
            Y1 = Y1 + mu * leq1
            Y2 = Y2 + mu * leq2
            mu = min(max_mu, mu * rho)

    return Z


def solve_l1l2(W, lambda_):
    return torch.sign(W) * torch.relu(torch.abs(W) - lambda_)



def idr(X, k, maxIter, gamma, lambda_, mu=1e-6):
    tol = 1e-7
    rho = 1.1
    max_mu = 1e30

    # Initializing optimization variables
    d, n = X.shape
    e = torch.ones((1, n), dtype=X.dtype, device=X.device)
    I = torch.eye(n, dtype=X.dtype, device=X.device)
    Z = torch.zeros(n, n, device=X.device)
    S = torch.zeros(n, n, device=X.device)
    E = torch.zeros(d, n, device=X.device)
    C = torch.ones(n, n, dtype=X.dtype, device=X.device)
    D = torch.zeros(n, n, dtype=X.dtype, device=X.device)

    XtX = torch.mm(X.t(), X)
    ete = torch.mm(e.t(), e)
    Y1 = torch.zeros(d, n, dtype=X.dtype, device=X.device)
    Y2 = torch.zeros(n, n, dtype=X.dtype, device=X.device)
    Y3 = torch.zeros(1, n, dtype=X.dtype, device=X.device)
    Y4 = torch.zeros(n, n, dtype=X.dtype, device=X.device)

    iter = 0
    while iter < maxIter:

        iter = iter + 1
        A = 2 * I + mu * XtX
        B = 2 * S + mu * (XtX - torch.mm(X.t(), E)) + torch.mm(X.t(), Y1)
        Z = torch.linalg.solve(A, B)
        del A
        del B
        I_C = I - C

        A = 2 * (1 + mu) * I + 2 * gamma * torch.mm(I_C, I_C.t())
        B = 2 * Z + mu * C - Y2 + mu * D - Y4
        # S = torch.linalg.solve(A, B, left=False)
        Y = torch.linalg.solve(A.T, B.T)
        S = Y.T
        del A
        del B
        S = 0.5 * (S + S.t())
        S = torch.relu(S) #torch.max(S, torch.zeros_like(S))

        A = 2 * gamma * torch.mm(S.t(), S) + mu * (I + ete)
        B = 2 * gamma * torch.mm(S.t(), S) + mu * S + Y2 + mu * ete - torch.mm(e.t(), Y3)
        #Inv_A = torch.linalg.pinv(A)
        #C = torch.mm(Inv_A, B)
        C = torch.linalg.solve(A, B)
        del A
        del B

        A = S + Y4 / mu
        t = torch.diag(A)
        D = A - torch.diag(t)
        tau = 1
        eta = 2 * (k * tau - t.sum()) / n
        d = t + eta / 2
        D = D + torch.diag(d)

        del A
        A = mu * (X - torch.mm(X, Z)) + Y1
        E = solve_l1l2(A / mu, lambda_ / mu)
        leq1 = X - torch.mm(X, Z) - E
        leq2 = S - C
        leq3 = torch.mm(e, C) - e
        leq4 = S - D

        stopC = max([leq1.abs().max(), leq2.abs().max(), leq3.abs().max(), leq4.abs().max()])

        # if iter == 1 or iter % 50 == 0 or stopC < tol:
        #     print(f'iter {iter}, mu={mu:e}, stopALM={stopC:.3e}')

        if stopC < tol:
            break
        else:
            Y1 = Y1 + mu * leq1
            Y2 = Y2 + mu * leq2
            Y3 = Y3 + mu * leq3
            Y4 = Y4 + mu * leq4
            mu = min(max_mu, mu * rho)

    return Z.t(), S.t()


def errorCoef(Z, C):
    err = torch.max(torch.abs(Z - C))
    return err
