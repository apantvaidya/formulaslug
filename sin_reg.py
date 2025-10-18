import math
import random
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    else "cpu"
)


#synthetic data
N = 2000
x = torch.linspace(-2*math.pi, 2*math.pi, N).unsqueeze(1) #[N,1]
noise = 0.05 * torch.randn_like(x)
y = torch.sin(x) + noise


#train validation (80/20)
split = int(0.8*N)
idx = torch.randperm(N)
train_idx, val_idx = idx[:split], idx[split:]
x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]

x_train, y_train = x_train.to(device), y_train.to(device)
x_val, y_val = x_val.to(device), y_val.to(device)

#regression neural net
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.Tanh(),
    nn.Linear(64,64),
    nn.Tanh(),
    nn.Linear(64,1)
).to(device)

#loss func
criter = nn.MSELoss()
optimize = torch.optim.Adam(model.parameters(),lr=1e-3)

#train loop

def evaluate(xb,yb):
    model.eval()
    with torch.no_grad():
        pred = model(xb)
        loss = criter(pred,yb)
    return loss.item()

EPOCHS = 500
for epoch in range(1,EPOCHS+1):
    model.train()
    optimize.zero_grad()

    y_pred = model(x_train)

    loss = criter(y_pred,y_train)

    loss.backward()
    optimize.step()

    if epoch%50 == 0 or epoch == 1:
        val_loss = evaluate(x_val,y_val)
        print(f"Epoch {epoch:4d} | train MSE: {loss.item():.6f} | val MSE: {val_loss:.6f}")

#eval and plot
model.eval()
with torch.no_grad():
    xx = torch.linspace(-2*math.pi, 2*math.pi, 1000).unsqueeze(1).to(device)
    yy_pred = model(xx)

xx_cpu = xx.cpu().squeeze().numpy()
yy_cpu = yy_pred.cpu().squeeze().numpy()
x_train_cpu = x_train.cpu().squeeze().numpy()
y_train_cpu = y_train.cpu().squeeze().numpy()
x_val_cpu = x_val.cpu().squeeze().numpy()
y_val_cpu = y_val.cpu().squeeze().numpy()

plt.figure(figsize=(8, 4.5))
plt.title("Sine Regression with a Neural Net")
plt.plot(xx_cpu, yy_cpu, label="Model prediction")
plt.scatter(x_train_cpu, y_train_cpu, s=6, alpha=0.4, label="Train points")
plt.scatter(x_val_cpu,   y_val_cpu,   s=6, alpha=0.4, label="Val points")
plt.legend()
plt.tight_layout()
plt.show()