#tsem training
import numpy as np
import torch
import matplotlib.pyplot as plt
import time
from header import koopmanautoencoder, R_2, normalize

#Load data
X_train=np.load("X_nominal.npy").astype(np.float32)
U_train =np.load("Input.npy").astype(np.float32).reshape(-1, 1)
X_test =np.load("X_test.npy").astype(np.float32)
U_test =np.load("Input_test.npy").astype(np.float32).reshape(-1, 1)
X_changed=np.load("X_changed.npy").astype(np.float32)
U_changed =np.load("Input_changed.npy").astype(np.float32).reshape(-1, 1)

#Normalization
X_train =normalize(X_train,r=1)
X_test =normalize(X_test,r=1)
X_changed= normalize(X_changed,r=1)
U_train= normalize(U_train,r=1)
U_test=normalize(U_test,r=1)
U_changed = normalize(U_changed,r=1)

#Training parameters used
N =len(X_train)
num_epoch =10000
batch_num =32
batch_length=64
weight =1
lr =0.0001
n = 4
hidden_dim=64
latent_dim = 43
np.random.seed(3)
torch.manual_seed(3407)

X_tensor = torch.tensor(X_train,dtype=torch.float32)
U_tensor = torch.tensor(U_train,dtype=torch.float32)
Y_tensor = X_tensor[:,[0, 1]]
X_fit = torch.nn.Parameter(X_tensor.clone())

model = koopmanautoencoder(n=n, hidden_dim=hidden_dim, latent_dim=latent_dim)
optimizer = torch.optim.Adam(list(model.parameters())+[X_fit], lr=lr)

#batch_creation
def get_batch():
    start_idx =np.random.choice(np.arange(N-batch_length), batch_num, replace=False)
    seq_idx =start_idx[:, np.newaxis] +np.arange(batch_length)
    x0_batch =X_fit[start_idx, :]
    x_batch =X_fit[seq_idx+1, :]
    u_batch =U_tensor[seq_idx, :]
    y_batch =Y_tensor[seq_idx+1, :]
    return x0_batch, x_batch, u_batch, y_batch

model.train()
with torch.no_grad():
    x0_batch, x_batch, u_batch, y_batch = get_batch()
    batch_xhat=model.simulator(x0_batch, u_batch)
    batch_yhat=batch_xhat[:, :, [0, 1]]
    error_output_init=batch_yhat-y_batch
    error_state_init=batch_xhat-x_batch
    error_scale_output=torch.sqrt(torch.mean(error_output_init**2, dim=(0, 1))).clamp_min(1e-6)
    error_scale_state=torch.sqrt(torch.mean(error_state_init**2, dim=(0, 1))).clamp_min(1e-6)

#TSEM training
Loss = []
Loss_fit = []
Loss_reg = []
start_time = time.time()
for epoch in range(num_epoch):
    x0_batch, x_batch, u_batch, y_batch = get_batch()
    batch_xhat = model.simulator(x0_batch, u_batch)
    batch_yhat = batch_xhat[:, :, [0, 1]]
    error_output = batch_yhat-y_batch
    error_state = batch_xhat-x_batch
    loss_fit = torch.mean((error_output/error_scale_output)**2)
    loss_con = torch.mean((error_state/error_scale_state)**2)
    loss = loss_fit+weight*loss_con
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    Loss.append(loss.item())
    Loss_fit.append(loss_fit.item())
    Loss_reg.append(loss_con.item())
    if (epoch+1)%100 == 0:
        print(f"Epoch {epoch+1}/{num_epoch}: Total={loss.item():.6f}")

train_time = time.time()-start_time
print("Training time (s) =", train_time)

#Save model and optimized states
torch.save(model.state_dict(), "cartpole_koopman.pth")
np.save("cartpole_x_fit.npy", X_fit.detach().cpu().numpy().astype(np.float32))

#koopman rollout

model.eval()

# Nominal training
x0 = torch.tensor(X_train[0:1], dtype=torch.float32)
u = torch.tensor(U_train, dtype=torch.float32)

with torch.no_grad():
    train_pred = model.simulator(x0, u.unsqueeze(0))

train_pred = train_pred[0].numpy()
train_true = X_train[1:]

print("Nominal training")
print("Position R2 =", R_2(train_true[:, 0], train_pred[:, 0]))
print("Angle R2 =", R_2(train_true[:, 1], train_pred[:, 1]))


# Nominal testing
x0 = torch.tensor(X_test[0:1], dtype=torch.float32)
u = torch.tensor(U_test, dtype=torch.float32)

with torch.no_grad():
    test_pred = model.simulator(x0, u.unsqueeze(0))

test_pred = test_pred[0].numpy()
test_true = X_test[1:]

print("Nominal testing")
print("Position R2 =", R_2(test_true[:, 0], test_pred[:, 0]))
print("Angle R2 =", R_2(test_true[:, 1], test_pred[:, 1]))


# Changed system
x0 = torch.tensor(X_changed[0:1], dtype=torch.float32)
u = torch.tensor(U_changed, dtype=torch.float32)

with torch.no_grad():
    changed_pred = model.simulator(x0, u.unsqueeze(0))

changed_pred = changed_pred[0].numpy()
changed_true = X_changed[1:]

print("Changed system")
print("Position R2 =", R_2(changed_true[:, 0], changed_pred[:, 0]))
print("Angle R2 =", R_2(changed_true[:, 1], changed_pred[:, 1]))


# Save predictions
np.save("cartpole_nominal_prediction.npy", train_pred.astype(np.float32))
np.save("cartpole_test_prediction.npy", test_pred.astype(np.float32))
np.save("cartpole_frozen_prediction.npy", changed_pred.astype(np.float32))

# Plot training loss
plt.figure()
plt.plot(Loss, label="Total loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

# Nominal training
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

axs[0].plot(train_true[:, 0], label="Actual position")
axs[0].plot(train_pred[:, 0], "--", label="Koopman prediction")
axs[0].set_title("Nominal Training")
axs[0].set_ylabel("Normalized position")
axs[0].grid()
axs[0].legend()

axs[1].plot(train_true[:, 1], label="Actual angle")
axs[1].plot(train_pred[:, 1], "--", label="Koopman prediction")
axs[1].set_xlabel("Sample")
axs[1].set_ylabel("Normalized angle")
axs[1].grid()
axs[1].legend()

plt.tight_layout()
plt.show()


# Nominal testing
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

axs[0].plot(test_true[:, 0], label="Actual position")
axs[0].plot(test_pred[:, 0], "--", label="Koopman prediction")
axs[0].set_title("Nominal Testing")
axs[0].set_ylabel("Normalized position")
axs[0].grid()
axs[0].legend()

axs[1].plot(test_true[:, 1], label="Actual angle")
axs[1].plot(test_pred[:, 1], "--", label="Koopman prediction")
axs[1].set_xlabel("Sample")
axs[1].set_ylabel("Normalized angle")
axs[1].grid()
axs[1].legend()

plt.tight_layout()
plt.show()


# Changed system
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

axs[0].plot(changed_true[:, 0], label="Actual position")
axs[0].plot(changed_pred[:, 0], "--", label="Koopman prediction")
axs[0].set_title("Changed System")
axs[0].set_ylabel("Normalized position")
axs[0].grid()
axs[0].legend()

axs[1].plot(changed_true[:, 1], label="Actual angle")
axs[1].plot(changed_pred[:, 1], "--", label="Koopman prediction")
axs[1].set_xlabel("Sample")
axs[1].set_ylabel("Normalized angle")
axs[1].grid()
axs[1].legend()

plt.tight_layout()
plt.show()
