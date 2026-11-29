import numpy as np
import torch
import matplotlib.pyplot as plt

from pem import PEM
from header import normalize, koopmanautoencoder, R_2
#Load data
X_changed = np.load("X_changed.npy").astype(np.float32)
U =np.load("input_changed.npy").astype(np.float32)
kae_out = np.load("cartpole_frozen_prediction.npy").astype(np.float32)
X_changed=normalize(X_changed, r=1)
U=normalize(U, r=1)

#Model parameters
n=4
m=2
hidden_dim=64
latent_dim=43
un=latent_dim+1

#Load pretrained Koopman model
model=koopmanautoencoder(n=n,hidden_dim=hidden_dim,latent_dim=latent_dim)
model_para=torch.load("cartpole_koopman.pth",weights_only=True)
model.load_state_dict(model_para)
model.eval()

#Prepare data
X_tensor=torch.tensor(X_changed, dtype=torch.float32)
U_tensor=torch.tensor(U, dtype=torch.float32).reshape(-1, 1)
N=len(X_changed) - 1
X_true=X_changed[1:, :]
x_step=X_tensor[0, :].reshape(1, n)

pem_model=PEM(n=n, m=m, un=un)
pem_out=np.zeros((N,m))

#Online adaptation
for i in range(N):
    u_step =U_tensor[i, :].reshape(1, 1)
    with torch.no_grad():
        z = model.encoder(x_step)
        z_plus = model.k(z)
        z_next = z_plus + model.b(u_step)
        x_nn = model.decoder(z_next)

    #Convert to NumPy
    x_nn=x_nn[0,:].numpy()
    z_plus=z_plus[0,:].numpy()
    u_numpy=u_step[0,:].numpy()
    y_true=X_changed[i + 1,[0,1]]#measured
    y_nn=x_nn[[0,1]]#predicted
    error=y_true - y_nn#error
    u_in=np.concatenate((z_plus, u_numpy))#input to regulator
    x_nn_corr=pem_model.pem(error, u_in)
    x_nn_corr=x_nn_corr.reshape(n)
    x_nn_corr = x_nn_corr[:m]#pem updation

    # Corrected outputs
    y_out = y_nn + x_nn_corr
    x_out = x_nn.copy()
    x_out[:m] = y_out
    pem_out[i, :] =y_out #store predicted out

    x_step =torch.tensor(x_out,dtype=torch.float32).reshape(1, n)#feeding back


#Prediction accuracy
print("Frozen Koopman")
print("Position R2 =",R_2(X_true[:, 0], kae_out[:, 0]))
print("Angle R2 =",R_2(X_true[:, 1], kae_out[:, 1]))

print("\nKoopman + PEM")
print("Position R2 =", R_2(X_true[:, 0], pem_out[:, 0]))
print("Angle R2 =", R_2(X_true[:, 1], pem_out[:, 1]))

#Plot
fig, ax = plt.subplots(2, 1, sharex=True)

ax[0].plot(X_true[:, 0], label="Measured")
ax[0].plot(kae_out[:, 0], label="Frozen Koopman")
ax[0].plot(pem_out[:, 0], label="Koopman + PEM")
ax[0].set_ylabel("Normalized position")
ax[0].legend()
ax[0].grid()

ax[1].plot(X_true[:, 1], label="Measured")
ax[1].plot(kae_out[:, 1], label="Frozen Koopman")
ax[1].plot(pem_out[:, 1], label="Koopman + PEM")
ax[1].set_ylabel("Normalized angle")
ax[1].set_xlabel("Sample")
ax[1].legend()
ax[1].grid()

plt.tight_layout()
plt.show()
