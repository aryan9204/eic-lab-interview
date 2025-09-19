import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from fcnet import load_and_prune

def lrelu(x):
    return x * (x > 0).astype('float32') + 0.2 * x * (x <= 0).astype('float32')

def DN(x, W1, B1, W2, B2):
    h1 = np.dot(x, W1)+B1
    u1 = lrelu(h1)
    h2 = np.dot(u1, W2) + B2
    return h1, h2

i = 0
save_dir = "fcnet_lotticket_80"
os.makedirs(save_dir, exist_ok=True)

for filename in sorted(os.listdir('./checkpoints_lotticket_80'), key=lambda x: int(x.split('_')[1].split('.')[0])):
    file_path = os.path.join('./checkpoints_lotticket_80', filename)
    i += 1
    L = 2
    N = 200
    grid = np.meshgrid(np.linspace(-L, L, N),
                    np.linspace(- L, L, N))
    x = np.stack([grid[0].reshape(-1), grid[1].reshape(-1)], 1)
    state_dict = torch.load(file_path)
    W1 = state_dict["fc1.weight"].T.numpy()   # shape (2, hidden_dim)
    B1 = state_dict["fc1.bias"].numpy()
    W2 = state_dict["fc2.weight"].T.numpy()   # shape (hidden_dim, 2)
    B2 = state_dict["fc2.bias"].numpy()
    #W1, B1, W2, B2 = load_and_prune(file_path, prune_ratio=0.8, structured=False)
    h = DN(x, W1, B1, W2, B2)

    plt.figure(figsize=(12,4))

    plt.subplot(1, 3, 1)
    for k in range(6):
        plt.contour(grid[0], grid[1], h[0][:, k].reshape((N, N)), levels=[0], colors='b')
    plt.xticks([])
    plt.yticks([])
    plt.title('layer1')

    plt.subplot(1, 3, 2)
    for k in range(2):
        plt.contour(grid[0], grid[1], h[1][:, k].reshape((N, N)), levels=[0], colors='r')
    plt.xticks([])
    plt.yticks([])
    plt.title('layer2')

    plt.subplot(1, 3, 3)
    for k in range(6):
        plt.contour(grid[0], grid[1], h[0][:, k].reshape((N, N)), levels=[0], colors='b')
    for k in range(2):
        plt.contour(grid[0], grid[1], h[1][:, k].reshape((N, N)), levels=[0], colors='r')
    plt.xticks([])
    plt.yticks([])
    plt.title('layer1+2')

    plt.savefig(os.path.join(save_dir, f'fcnet_epoch_{i*10}.png'))