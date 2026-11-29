
import numpy as np
import matplotlib.pyplot as plt

# Constants
M = 2.4
m = 0.23
l = 0.36
dt = 0.01
g = 9.81

# PD gains
kp_theta = -40
kd_theta = -8
kp_x = -1
kd_x = -3

# Reference values
x_ref = 0.1   #position
theta_ref = 0   #angle

def cartpole(state, u, M, m):
    p = state[0]  #cart position
    theta =state[1] #pengulum angle
    p_dot =state[2] #cart velocity
    theta_dot =state[3] #pendulum angular velocity
    p_ddot =(u + m*l*np.sin(theta)*theta_dot**2 - m*g*np.sin(theta)*np.cos(theta))/(M + m - m*np.cos(theta)**2)
    theta_ddot = (u*np.cos(theta) -(M + m)*g*np.sin(theta) + m*l*np.cos(theta)*np.sin(theta)*theta_dot**2)/(m*l*np.cos(theta)**2 - (M + m)*l)
    dx = np.array([p_dot, theta_dot, p_ddot, theta_ddot]) #cange in state
    return dx
#Forward Euler
def forward(x, dx, dt):
    x_next = x + dt*dx
    return x_next
#pd controller generates input
def pd(state):
    p = state[0]
    theta = state[1]
    p_dot = state[2]
    theta_dot = state[3]
    u_theta = kp_theta*(theta_ref - theta) + kd_theta*(-theta_dot)
    u_pos = kp_x*(x_ref - p) + kd_x*(-p_dot)
    u = u_theta + u_pos
    return u

# Simulation settings
T = 30 #total simulation time
N = int(T/dt)
time = np.arange(N+1)*dt
#changed parameter values
m_new = 0.8*m
M_new = 0.8*M

# Initial conditions
state = np.array([0, 0.04, 0, 0])
#Initial condition to generate test data
state_test = np.array([0.02, 0.03, 0, 0])


X = np.zeros((N+1, 4))
U = np.zeros(N)
X[0] = state
X_test = np.zeros((N+1, 4))
U_test = np.zeros(N)
X_test[0] = state_test
X_changed = np.zeros((N+1, 4))
U_changed = np.zeros(N)
X_changed[0] = state

# Nominal training data gen
for k in range(N):
    u = pd(X[k])
    dx = cartpole(X[k], u, M, m)
    X[k + 1] = forward(X[k], dx, dt)
    U[k] = u

# Nominal test data generation
for k in range(N):
    u_test = pd(X_test[k])
    dx = cartpole(X_test[k], u_test, M, m)
    X_test[k + 1] = forward(X_test[k], dx, dt)
    U_test[k] = u_test

#Changed system data gen
for k in range(N):
    u_changed = pd(X_changed[k])
    dx = cartpole(X_changed[k], u_changed, M_new, m_new)
    X_changed[k + 1] = forward(X_changed[k], dx, dt)
    U_changed[k] =u_changed

# Measurement noise
np.random.seed(3)
noise= 1e-4

X_changed[:,0] += np.random.randn(N+1) *noise
X_changed[:,1] += np.random.randn(N+1) * noise

#Plot nominal training data
fig, axs = plt.subplots(3, 1, sharex=True)
axs[0].plot(time, X[:, 0], label="Cart position")
axs[0].axhline(x_ref, linestyle="--", color="red", label="Reference")
axs[0].set_title("Cart Position")
axs[0].set_ylabel("Position (m)")
axs[0].legend()
axs[0].grid()
axs[1].plot(time, X[:, 1], label="Pendulum Angle")
axs[1].axhline(theta_ref, linestyle="--", color="red", label="Reference")
axs[1].set_title("Pendulum Angle")
axs[1].set_ylabel("Angle (rad)")
axs[1].legend()
axs[1].grid()
axs[2].plot(time[:-1], U, label="Control Input")
axs[2].set_title("Control Input")
axs[2].set_xlabel("Time (s)")
axs[2].set_ylabel("Force (N)")
axs[2].legend()
axs[2].grid()
plt.tight_layout()
plt.show()

#Compare all three datasets
fig, axs = plt.subplots(2, 1, sharex=True)
axs[0].plot(time, X[:, 0], label="Nominal Data")
#axs[0].plot(time, X_test[:, 0], "--", label="Test Data")
axs[0].plot(time, X_changed[:, 0], ":", label="Changed Data")
axs[0].set_ylabel("Position (m)")
axs[0].legend()
axs[0].grid()
axs[1].plot(time, X[:, 1], label="Nominal Data")
#axs[1].plot(time, X_test[:, 1], "--", label="Test Data")
axs[1].plot(time, X_changed[:, 1], ":", label="Changed Data")
axs[1].set_xlabel("Time (s)")
axs[1].set_ylabel("Angle (rad)")
axs[1].legend()
axs[1].grid()
plt.tight_layout()
plt.show()

#Save data
np.save("X_nominal.npy", X.astype(np.float32))
np.save("Input.npy", U.astype(np.float32))
np.save("X_test.npy", X_test.astype(np.float32))
np.save("Input_test.npy", U_test.astype(np.float32))
np.save("X_changed.npy", X_changed.astype(np.float32))
np.save("Input_changed.npy", U_changed.astype(np.float32))


