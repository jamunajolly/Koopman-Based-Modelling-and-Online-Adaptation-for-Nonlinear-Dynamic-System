#This file creates the data set.The first plot shows the nominal data generation and the the 2nd shows the plot where parameter is changed halfway

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
data = pd.read_csv("dataBenchmark.csv")
u = data["uEst"].to_numpy()
kp=3.3 #flow constant
D1=4.45 #diameter of tank 1
d1=0.48 #diameter of tank1 opening
g=980 #gravitational constant

#calculating the area of tank1 and tank2
a1=np.pi*((d1/2)**2)
a2=a1
A1=np.pi*((D1/2)**2)
A2=A1
dt=0.1 #integration time
T=4 #sampling time

#tanks constants
k1=(a1*np.sqrt(2*g))/A1
k2=(a1*np.sqrt(2*g))/A2
k3=(a2*np.sqrt(2*g))/A2
k4=kp/A1
L=int(T/dt)
#defining leakage
af=0.3
r_leak=0.2
a_leak=np.pi*(r_leak**2)
kleak=(af*a_leak*np.sqrt(2*g))/A1


class cascaded_tanks:
    def __init__(self,dt,k1,k2,k3,k4):
        self.k1=k1
        self.k2=k2
        self.k3=k3
        self.k4=k4
        self.dt=dt
        self.kleak=0
        self.x1=2
        self.x2=2

    def tank(self,u):
        self.x1dot=-self.k1*np.sqrt(self.x1)+self.k4*u-self.kleak*np.sqrt(self.x1)+w1
        self.x2dot=self.k2*np.sqrt(self.x1)-self.k3*np.sqrt(self.x2)+w2
        self.x1=self.x1+self.x1dot*self.dt
        self.x2 = self.x2+self.x2dot * self.dt
        y=self.x2
        return y
N=len(u)#length of simulation

x_nominal=cascaded_tanks(dt,k1,k2,k3,k4)
x_changed=cascaded_tanks(dt,k1,k2,k3,k4)
X_nominal=np.zeros((N+1,2))
X_changed=np.zeros((N+1,2))
X_nominal[0]=[x_nominal.x1,x_nominal.x2]
X_changed[0]=[x_changed.x1,x_changed.x2]
change=N//2
#nominal data
for i in range(N):
    w1=w2=e=0
    for j in range(L):
        x_nominal.tank(u[i])

    X_nominal[i+1]=[x_nominal.x1,x_nominal.x2]

#changed dynamics introduced halfway the simulation

for i in range(N):
    if i>=change:
        x_changed.k1 = 0.7 * k1 #due to clogging area of tank1 opening is reduced by 30percent which affects k1 and k2
        x_changed.k2 = 0.7 * k2
        x_changed.kleak = kleak #leakage
        w1 = np.random.normal(0, 0.01)
        w2 = np.random.normal(0, 0.01)
        e = np.random.normal(0, 0.01)
    else:
        w1 = w2 = e = 0
    for j in range(L):
        x_changed.tank(u[i])

    X_changed[i+1]=[x_changed.x1,x_changed.x2+e]

np.save("X_nominal.npy",X_nominal)
np.save("X_changed.npy", X_changed)

np.save("output.npy",X_nominal[:,1])
np.save("Input.npy", u)
t=np.arange(N+1)*T
plt.figure()
plt.plot(t,X_nominal[:,1],label="Water Level in Tank2")
plt.plot(t,X_changed[:,1],label="Changed Water Level in Tank2")
plt.xlabel("Time[s]")
plt.ylabel("Water Level(cm)")
plt.title("Output")
plt.grid()
plt.legend()
plt.show()


plt.figure()
plt.plot(t[:-1], u, label="Multisine Input")
plt.xlabel("Time (s)")
plt.ylabel("Input Voltage (V)")
plt.title("Input Signal")
plt.grid(True)
plt.legend()
plt.show()

#creating a test trajectory inorder to test koopman

u_test = data["uVal"].to_numpy()
N_test = len(u_test)
x_test = cascaded_tanks(dt, k1, k2, k3, k4)
X_test = np.zeros((N_test+1, 2))
X_test[0] = [x_test.x1, x_test.x2]
w1 = 0
w2 = 0
e = 0


for i in range(N_test):
    for j in range(L):
        x_test.tank(u_test[i])

    X_test[i+1] = [x_test.x1, x_test.x2]

np.save("X_test.npy", X_test)
np.save("Input_test.npy", u_test)


t_test = np.arange(N_test+1)*T

plt.figure()
plt.plot(t_test, X_test[:,1], label="Test Data")
plt.xlabel("Time (s)")
plt.ylabel("Water Level (cm)")
plt.title("Nominal Test Dataset")
plt.grid()
plt.legend()
plt.show()








