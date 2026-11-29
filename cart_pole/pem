import numpy as np


class PEM:
    def __init__(self, n, m, un):
        self.n = n  # states
        self.m = m  # outputs
        self.un = un  # inputs
        self.t = n + n * un + n * m

        self.x = np.zeros((n, 1))
        self.A = np.eye(n, k=1)
        self.B = np.zeros((n, un))
        self.C = np.eye(m, n)
        self.K = np.zeros((n, m))
        self.theta = np.zeros((self.t, 1))

        # PEM initialization
        np.random.seed(3)
        self.theta_old = np.random.rand(self.t, 1) * 1e-2
        self.p_prev = np.eye(self.t, self.t) * 9e-2

        self.x_derivative = np.zeros((n, self.t))
        self.phi_prev = np.zeros((self.t, m))

        def x_deriva(self, u, err):
            D = np.zeros((self.n, self.t))
            D[-1, :self.n] = self.x[:, 0]
            b_start = self.n
            for i in range(self.n):
                start = b_start + i * self.un
                end = start + self.un
                D[i, start:end] = u[:, 0]
            k_start = self.n + self.n * self.un
            for i in range(self.n):
                start = k_start + i * self.m
                end = start + self.m
                D[i, start:end] = err[:, 0]
            S_next = D + self.A @ self.x_derivative - self.K @ self.phi.T
            return S_next

        def pem(self, y, u):
            y = np.asarray(y, dtype=float).reshape(self.m, 1)
            u = np.asarray(u, dtype=float).reshape(self.un, 1)
            yhat = self.C @ self.x
            err = y - yhat
            self.phi = np.dot(self.C, self.x_derivative).T
            L = np.eye(self.m) + self.phi.T @ self.p_prev @ self.phi
            self.P = self.p_prev - (self.p_prev @ self.phi @ np.linalg.inv(L) @ self.phi.T @ self.p_prev)
            self.theta = self.theta_old + self.P @ self.phi @ err

            # assigning theta values
            self.A[-1, :] = self.theta[:self.n, 0]
            b_start = self.n
            b_end = self.n + self.n * self.un
            self.B = self.theta[b_start:b_end, 0].reshape(self.n, self.un)
            self.K = self.theta[b_end:, 0].reshape(self.n, self.m)
            x_next = self.A @ self.x + self.B @ u + self.K @ err

            S_next = self.x_deriva(u, err)

            self.x = x_next.copy()
            self.x_derivative = S_next.copy()

            self.p_prev = self.P.copy()
            self.theta_old = self.theta.copy()

            return self.x.copy()





