from torch import nn
import torch
from datetime import datetime

class NeuralNetwork(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Conv1d(in_channels=1,out_channels=20,  kernel_size=3, stride=1, groups=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=5, stride=1),
            nn.Conv1d(in_channels=20,out_channels=40,  kernel_size=7, stride=5, groups=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(1560, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits

class NeuralNetworkID(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(401, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.5),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits

def train_loop(dataloader, model, loss_function, optimizer, device, verbose=True):
    dset_size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_function(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * len(X)
            if verbose:
                print(f"loss: {loss:>7f}  [{current:>5d}/{dset_size:>5d}]")

def test_loop(dataloader, model, loss_function, device, verbose=True, class_weights=None):
    model.eval()
    num_batches = len(dataloader)
    test_loss, correct, sum_weights = 0, 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_function(pred, y).item()
            
            weights = torch.ones_like(y, dtype=torch.float).to(device)
            weights = weights * class_weights[y]
            correct_preds = (pred.argmax(1) == y).type(torch.float)
            weighted_correct = (correct_preds * weights).sum().item()
            correct += weighted_correct
            sum_weights += weights.sum().item()

        test_loss /= num_batches
        correct /= sum_weights
        if verbose:
            print(f"Val Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
        return correct, test_loss

def train_epochs(num_epochs, train_dataloader, val_dataloader, model, loss_fn, optimizer, logfile, device, class_weights=None, is_regression=False, early_stopping_epochs=3, return_epochs = False):
    times_no_improvement = 0
    greatest_acc = 0

    for t in range(num_epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer, device)
        acc, loss = test_loop(val_dataloader, model, loss_fn, device, class_weights=class_weights, is_regression=is_regression)

        # write to csv
        with open(f"Applsci_neural_nets\\NETS_OUT\\LOGS\\{logfile}.csv", "a") as f:
            if t == 0:
                f.write("epoch,accuracy,loss\n")
            f.write(f"{t+1},{acc},{loss}\n")

        if(t>0 and acc< greatest_acc): 
            times_no_improvement = times_no_improvement+1
        else: 
            times_no_improvement = 0
            greatest_acc = acc

        if(times_no_improvement >= early_stopping_epochs): 
            if return_epochs:
                return model, t+1
            else:
                return model

    if return_epochs:
        return model, t+1

    return model
    print("Training done!")