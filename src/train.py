import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from src.loss import fm_loss

def train_loop(model: nn.Module, dataloader: DataLoader, optimizer: Optimizer, n_epochs: int, verbose: bool=False) -> list[float]:
    """
    Training loop for flow matching loss

    Args: 
        model: Flow model, nn.Module
        dataloader: training dataloader
        optimizer: optimizer
        n_epochs: number of epochs
        verbose: flag to print training loss per iteration


    Returns:
        Loss: loss history per epoch
    """
    device = next(model.parameters()).device
    model.train()
    num_dataset = len(dataloader.dataset)
    epoch_loss_list = []
    for epoch in range(n_epochs):
        epoch_loss = 0
        for i, (X_batch,) in enumerate(dataloader):
            X_batch = X_batch.to(device)
            loss = fm_loss(model, X_batch)

            # backpropagate
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_loss = loss.detach().cpu().item()
            epoch_loss += iter_loss * len(X_batch)
            
            if verbose:
                print(f"Iter {i}, Loss: {iter_loss:0.4f}")

        epoch_loss /= num_dataset
        print(f"Epoch {epoch}, Loss: {epoch_loss:0.4f}")        
        epoch_loss_list.append(epoch_loss)      

    return epoch_loss_list