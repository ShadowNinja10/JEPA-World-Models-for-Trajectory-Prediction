import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import os
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageFilter
import random
from torchvision import transforms
import torch.nn.functional as F
import copy

import matplotlib.pyplot as plt  

device = torch.device("mps")

from dataset import create_wall_dataloader
from models import JEPA_Model
from schedulers import Scheduler, LRSchedule


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n-1, n+1)[:,1:].flatten()

def vicreg_loss(x, y, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0):
    """
    Returns a tuple:
       total_loss, repr_loss, std_loss, cov_loss
    """

    # Representation Loss (MSE)
    repr_loss = F.mse_loss(x, y)

    # Variance
    std_x = torch.sqrt(x.var(dim=0) + 1e-4)
    std_y = torch.sqrt(y.var(dim=0) + 1e-4)
    std_loss = (F.relu(1 - std_x).mean() + F.relu(1 - std_y).mean()) / 2

    # Covariance
    x_centered = x - x.mean(dim=0, keepdim=True)
    y_centered = y - y.mean(dim=0, keepdim=True)

    cov_x = (x_centered.T @ x_centered) / (x.size(0) - 1)
    cov_y = (y_centered.T @ y_centered) / (y.size(0) - 1)

    cov_loss_x = off_diagonal(cov_x).pow(2).sum() / x.size(1)
    cov_loss_y = off_diagonal(cov_y).pow(2).sum() / y.size(1)
    cov_loss = (cov_loss_x + cov_loss_y) / 2

    total_loss = sim_coeff * repr_loss + std_coeff * std_loss + cov_coeff * cov_loss
    
    return total_loss, repr_loss, std_loss, cov_loss/50


def update_average(beta, old, new):
    if old is None:
        return new
    return old * beta + (1 - beta) * new

def update_moving_average(ma_model, current_model):
    beta = 0.99
    for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
        old_weight, up_weight = ma_params.data, current_params.data
        ma_params.data = update_average(beta, old_weight, up_weight)


def main():
    parser = argparse.ArgumentParser(description='Train JEPA model')
    parser.add_argument('--data_path', type=str, default='../../DL24FA/train', help='Path to training data')
    parser.add_argument('--save_path', type=str, default='./model.pth', help='Path to save the trained model')
    parser.add_argument('--epochs', type=int, default=9, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Training batch size')
    
    # Additional arguments if needed
    parser.add_argument('--weight_decay', default=1e-6, type=float, help='Weight decay')
    parser.add_argument('--learning_rate_weights', default=0.2, type=float, help='Base learning rate for weights')
    parser.add_argument('--learning_rate_biases', default=0.0048, type=float, help='Base learning rate for biases')

    args = parser.parse_args()

    print(f"Using device: {device}")

    train_loader = create_wall_dataloader(
        data_path=args.data_path,
        probing=False,
        device=device, 
        batch_size=args.batch_size,
        train=True,
    )
    
    model = JEPA_Model().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-6)

    target_encoder = copy.deepcopy(model.encoder)

    # -------------------------------------------------------------------
    # Lists to track each batch's loss throughout the entire training
    # -------------------------------------------------------------------
    total_loss_history = []
    mse_loss_history   = []
    var_loss_history   = []
    cov_loss_history   = []

    global_step = 0  # We'll use this as the "x-axis" for the batch-by-batch plot

    for epoch in range(args.epochs):
        model.train()
        print(f"\n--- Epoch [{epoch+1}/{args.epochs}] ---")

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")):
            states  = batch.states.to(device)
            actions = batch.actions.to(device)

            B, T = states.size(0), states.size(1)

            # Build target encodings with the target encoder
            targets = []
            for n in range(T):
                if n == 0:
                    s_n_target = model.encoder(states[:, n])
                else:
                    s_n_target = target_encoder(states[:, n])
                targets.append(s_n_target)

            s_n_target_all = torch.stack(targets, dim=1)  # (B, T, C, H, W)

            # Predict encodings
            s_n = s_n_target_all[:, 0]
            preds = [s_n]
            for n in range(1, T):
                s_n = model.predictor(s_n, actions[:, n-1])
                preds.append(s_n)
            s_n_pred_all = torch.stack(preds, dim=1)

            # Flatten encodings
            pred_flat = s_n_pred_all.view(B*T, -1)
            tgt_flat  = s_n_target_all.view(B*T, -1)

            # Compute VICReg losses
            loss, repr_loss, std_loss, cov_loss = vicreg_loss(pred_flat, tgt_flat,
                                                              sim_coeff=25, 
                                                              std_coeff=50, 
                                                              cov_coeff=1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update moving average of encoder every 10 batches (example)
            if batch_idx % 10 == 0:
                update_moving_average(target_encoder, model.encoder)

            # --------------------------------------
            # Record losses in our batch-level lists
            # --------------------------------------
            total_loss_history.append(loss.item())
            mse_loss_history.append(repr_loss.item())
            var_loss_history.append(std_loss.item())
            cov_loss_history.append(cov_loss.item())

            global_step += 1  # increment batch step

            # Optionally print each batch's losses
            # print(f"Batch {batch_idx} => loss={loss.item():.4f} | MSE={repr_loss.item():.4f} | "
            #       f"Var={std_loss.item():.4f} | Cov={cov_loss.item():.4f}")

    # After training completes, save model
    torch.save(model.state_dict(), args.save_path)

    # ----------------------------------------------------------------------
    # Now that we have each batch's losses in lists, we can plot them below.
    # ----------------------------------------------------------------------
    steps = range(len(total_loss_history))  # x-axis = total number of training steps
    plt.figure(figsize=(10, 6))

    # Plot each sub-loss
    plt.plot(steps, mse_loss_history,   label='MSE (repr_loss)')
    plt.plot(steps, var_loss_history,   label='Variance (std_loss)')
    plt.plot(steps, cov_loss_history,   label='Covariance (cov_loss)')

    plt.xlabel('Batch Steps')
    plt.ylabel('Loss Value')
    plt.title('VICReg Sub-Losses Over All Batches')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
