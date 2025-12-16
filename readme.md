# Introduction 
This is a repository containing the neural network training loops as well as the networks structures in Pytorch connected with the manuscript "Honey Bee Lifecycle Activity Prediction Using Non-Invasive Vibration Monitoring". 
The repository contains two files, one of which shows the neural networks used in the manuscript and the other contains the classical ML methods used, namely the logistic regression as well as the extra trees method.
# Content description
Within Neural_Nets.py there are two constructors for neural networks:
 - NeuralNetwork(nn.Module) - this is a CNN used for the task of time of year classification
 - NeuralNetworkID(nn.Module) - this is an MLP used for hive identification

Additionally, the file contains three functions
 - test_loop(dataloader, model, loss_function, device, verbose=True, class_weights=None) - the testing procedure used for printing the metrics after each epoch
 - train_epochs(num_epochs, train_dataloader, val_dataloader, model, loss_fn, optimizer, logfile, device, class_weights=None, is_regression=False, early_stopping_epochs=3, return_epochs = False) - the training loop of the neural networks, implementing the early stopping mechanism as well as the weighted accuracy function.
 - train_loop(dataloader, model, loss_function, optimizer, device, verbose=True) - training loop used in the training of each epoch.

The dataset for the manuscript is available from the authors at request, contact piotr.ksiazek@pwr.edu.pl for access to the full set. A minimal dataset was submitted to MDPI [here will be the link to the published manuscript].

## Citing this code

This section will contain the citation data for citing this code in future works.