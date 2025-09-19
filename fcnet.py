import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


# ---------------------------
# Simple 2-layer FCNet
# ---------------------------
class FCNet(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=6, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.LeakyReLU(0.2)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        h1 = self.fc1(x)
        u1 = self.act(h1)
        h2 = self.fc2(u1)
        return h2, h1  # return logits + hidden pre-activation

def get_batches(X, y, batch_size):
    idx = torch.randperm(X.size(0))
    for i in range(0, X.size(0), batch_size):
        batch_idx = idx[i:i+batch_size]
        yield X[batch_idx], y[batch_idx]


def prune_model(model, amount=0.2, structured=False):
    """
    Prunes the model in-place.
    - amount: fraction of weights to prune (e.g., 0.2 = 20%)
    - structured: if True, prune entire neurons; if False, prune individual weights
    """
    if structured:
        # Structured pruning: remove entire columns (neurons)
        prune.ln_structured(model.fc1, name="weight", amount=amount, n=2, dim=0)  # prune neurons in fc1
        prune.ln_structured(model.fc2, name="weight", amount=amount, n=2, dim=1)  # prune neurons in fc2 input
    else:
        # Unstructured pruning: smallest weights by magnitude
        prune.l1_unstructured(model.fc1, name="weight", amount=amount)
        prune.l1_unstructured(model.fc2, name="weight", amount=amount)

    return model


# Example: load a checkpoint, prune it, and get numpy arrays
def load_and_prune(checkpoint_path, prune_ratio=0.2, structured=False):
    model = FCNet()
    state_dict = torch.load(checkpoint_path)
    model.load_state_dict(state_dict)

    # Apply pruning
    prune_model(model, amount=prune_ratio, structured=structured)

    # Remove pruning reparametrization so .weight is the real tensor
    prune.remove(model.fc1, "weight")
    prune.remove(model.fc2, "weight")

    # Return numpy arrays for visualization
    W1 = model.fc1.weight.detach().T.numpy()
    B1 = model.fc1.bias.detach().numpy()
    W2 = model.fc2.weight.detach().T.numpy()
    B2 = model.fc2.bias.detach().numpy()

    return W1, B1, W2, B2

if __name__ == "__main__":
    # ---------------------------
    # Dataset (2D input space)
    # ---------------------------
    X, y = make_moons(n_samples=2000, noise=0.1, random_state=42)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_val   = torch.tensor(X_val, dtype=torch.float32)
    y_val   = torch.tensor(y_val, dtype=torch.long)
    X_test  = torch.tensor(X_test, dtype=torch.float32)
    y_test  = torch.tensor(y_test, dtype=torch.long)

    model = FCNet()
    initial_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(torch.load("checkpoints/epoch_200.pt"))   
    prune_model(model, amount=0.8, structured=False)
    buffers = dict(model.named_buffers())
    model.fc1.weight.data = initial_state_dict['fc1.weight'] * buffers['fc1.weight_mask']
    model.fc2.weight.data = initial_state_dict['fc2.weight'] * buffers['fc2.weight_mask']
    prune.remove(model.fc1, "weight")
    prune.remove(model.fc2, "weight")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ---------------------------
    # Training loop
    # ---------------------------
    epochs = 200
    batch_size = 64
    save_dir = "checkpoints_lotticket_80"
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, epochs+1):
        model.train()
        for xb, yb in get_batches(X_train, y_train, batch_size):
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        
        # Validation accuracy
        model.eval()
        with torch.no_grad():
            logits_val, _ = model(X_val)
            preds = torch.argmax(logits_val, dim=1)
            acc = (preds == y_val).float().mean().item()
        
        print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | Val Acc: {acc:.4f}")
        
        # Save weights every 10 epochs
        if epoch % 10 == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f"epoch_{epoch}.pt"))

    # ---------------------------
    # Final test accuracy
    # ---------------------------
    model.eval()
    with torch.no_grad():
        logits_test, _ = model(X_test)
        preds = torch.argmax(logits_test, dim=1)
        test_acc = (preds == y_test).float().mean().item()
    print(f"Final Test Accuracy: {test_acc:.4f}")
