import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from tqdm import tqdm
import torch
import os
from convnet import ConvNet

def lrelu(x):
    return x * (x > 0).astype("float32") + 0.2 * x * (x <= 0).astype("float32")


def DN(x, W1, B1, W2, B2):
    h1 = np.dot(x, W1) + B1
    u1 = lrelu(h1)
    h2 = np.dot(u1, W2) + B2
    return h1, h2


def DN_conv(X, W1, B1, W2, B2):
    """
    args:

    x : 2d image

    W1 : 3d tensor (n filters, height, width)

    B1 : vector (n filters)

    W2 : 4d tensor (n filters 2, n filters, height, width)

    B2 : vector (n filters 2)

    """

    H1 = []
    H2 = []
    for n in tqdm(range(len(X))):
        x = X[n]
        h1 = np.stack([convolve2d(x, W1[k]) for k in range(W1.shape[0])]) + B1[:, None, None]
        u1 = lrelu(h1)
        h2 = (
            np.stack(
                [
                    np.stack(
                        [
                            convolve2d(u1[c], W2[k, c])
                            for c in range(W2.shape[1])
                        ]
                    ).sum(0)
                    for k in range(W2.shape[0])
                ]
            )
            + B2[:, None, None]
        )
        H1.append(h1)
        H2.append(h2)
    return np.stack(H1), np.stack(H2)

currEpoch = 0
save_dir = "./visualization/convnet_lotticket_80"
os.makedirs(save_dir, exist_ok=True)

for filename in sorted(os.listdir('./model_checkpoints/convnet_checkpoints_lotticket_80'), key=lambda x: int(x.split('_')[1].split('.')[0])):
    file_path = os.path.join('./model_checkpoints/convnet_checkpoints_lotticket_80', filename)
    currEpoch += 1
    model = ConvNet()
    state_dict = torch.load(file_path)
    model.load_state_dict(state_dict)
    convW1 = model.features[0].weight.detach().numpy() 
    convW1 = convW1[:, 0, :, :]
    convB1 = model.features[0].bias.detach().numpy()  
    convW2 = model.features[2].weight.detach().numpy()  
    convB2 = model.features[2].bias.detach().numpy() 
    W1 = model.classifier[1].weight.detach().T.numpy()   
    B1 = model.classifier[1].bias.detach().numpy()
    W2 = model.classifier[3].weight.detach().T.numpy()   
    B2 = model.classifier[3].bias.detach().numpy()
    L = 2
    N = 200
    grid = np.meshgrid(np.linspace(-L, L, N), np.linspace(-L, L, N))
    x = np.stack([grid[0].reshape(-1), grid[1].reshape(-1)], 1)
    h = DN(
        x,
        W1,
        B1,
        W2,
        B2
    )

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    for k in range(6):
        plt.contour(
            grid[0], grid[1], h[0][:, k].reshape((N, N)), levels=[0], colors="b"
        )
    plt.xticks([])
    plt.yticks([])
    plt.title("layer1")

    plt.subplot(1, 3, 2)
    for k in range(3):
        plt.contour(
            grid[0], grid[1], h[1][:, k].reshape((N, N)), levels=[0], colors="r"
        )
    plt.xticks([])
    plt.yticks([])
    plt.title("layer2")

    plt.subplot(1, 3, 3)
    for k in range(6):
        plt.contour(
            grid[0], grid[1], h[0][:, k].reshape((N, N)), levels=[0], colors="b"
        )
    for k in range(3):
        plt.contour(
            grid[0], grid[1], h[1][:, k].reshape((N, N)), levels=[0], colors="r"
        )
    plt.xticks([])
    plt.yticks([])
    plt.title("layer1+2")

    plt.savefig(os.path.join(save_dir, f"epoch_{currEpoch*10}_decision.png"))


    N = 200
    T = 8
    image_to_study = np.random.randn(T, T)
    direction = np.random.randn(T, T)

    alpha, beta = np.meshgrid(np.linspace(0, 2, N), np.linspace(-1, 1, N))
    alpha = alpha.reshape(-1)[:, None, None]
    beta = beta.reshape(-1)[:, None, None]

    x = alpha * image_to_study + beta * direction

    h = DN_conv(
        x,
        convW1,
        convB1,
        convW2,
        convB2
    )

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    for k in range(h[0].shape[1]):
        for i in range(T - 2):
            for j in range(T - 2):
                plt.contour(
                    alpha.reshape((N, N)),
                    beta.reshape((N, N)),
                    h[0][:, k, i, j].reshape((N, N)),
                    levels=[0],
                    colors="b",
                )
    plt.xticks([])
    plt.yticks([])
    plt.title("layer1")

    plt.subplot(1, 2, 2)
    for k in range(h[1].shape[1]):
        for i in range(T - 4):
            for j in range(T - 4):
                plt.contour(
                    alpha.reshape((N, N)),
                    beta.reshape((N, N)),
                    h[1][:, k, i, j].reshape((N, N)),
                    levels=[0],
                    colors="b",
                )
    plt.xticks([])
    plt.yticks([])
    plt.title("layer2")

    plt.savefig(os.path.join(save_dir, f'epoch_{currEpoch*10}_conv.png'))