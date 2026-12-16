# File name: makemore_pt2
# Author: Gentry Clark
# Created: 2026-12-12
# Description: character-level MLP name generator from Karpathy makemore lecture #2. See README.md for details.
# Requires: names.txt in the working directory, torch, matplotlib

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random

def makemore_pt2_lec(c_win, n_dim):
    # Structure:
    #   - Read in list of names, turn it into input/output data
    #   - Divide data into training, dev, and validation sets
    #   - Initialize model parameters
    #   - Run learning rate sweep to determine lres_opt
    #   - Run training loop
    #   - Report final training loss, dev loss, and validation loss
    #   - Sample a list of names from the network
    #   - Plot LR optimization curve, training loss vs time, and
    #        learning rate vs time (for when scheduling gets added)
    #
    # Arguments (hyperperameters):
    #   - c_win = context window length
    #   - n_dim = dimension of embedding space

    # Read names file
    names = open("names.txt", 'r').read().splitlines()

    # Make char <--> string mappings
    chars = sorted(list('.qwertyuiopasdfghjklzxcvbnm'))
    stoi = {s:i for i,s in enumerate(chars)}
    itos = {i:s for i,s in enumerate(chars)}

    # Create training data X ~ N_batch x c_win, Y ~ N_batch, where:
    #   Y[i] = sample character ch from the list of names
    #   X[i] = list of the c_win (qty) characters that precede
    #          ch in the relevant name (padded with preliminary "."s)
    random.shuffle(names)
    X_l,Y_l = [],[]
    for name in names:
        cont = c_win*[0]
        for c in name + '.':
            ix = stoi[c]
            X_l.append(cont)
            Y_l.append(ix)
            cont = cont[1:] + [ix]
    X = torch.tensor(X_l)
    Y = torch.tensor(Y_l)

    # Total data size (number of examples)
    N = X.shape[0]

    # Create training, dev, and validation datasets
    fr_tr, fr_dev = 0.8, 0.1
    N_tr, N_dev = int(N*fr_tr), int(N*fr_dev)
    X_tr, X_dev, X_val = X[:N_tr], X[N_tr:N_tr+N_dev], X[N_tr+N_dev:]
    Y_tr, Y_dev, Y_val = Y[:N_tr], Y[N_tr:N_tr+N_dev], Y[N_tr+N_dev:]
    N_val = X_val.shape[0]
    
    # Create and initialize embedding matrix C ~ R^(n_dim x 27)
    #   C: X -> e, where
    #   X ~ (num examples x 27) = matrix of one-hot vectors for each character
    #   e ~ (n_dim x 27) = dense vector embedding each word from X into an n_dim size space
    # But in practice we can just use C like an embedding table because C[5] is the same thing as 
    # a one-hot vector representing the int 5 multiplied by C
    C = torch.randn(27, n_dim)

    # Initialize first hidden layer parameters
    n1 = 100
    W1 = torch.randn(c_win*n_dim, n1)
    b1 = torch.rand(n1)

    # Initialize output layer parameters
    n_out = 27
    W2 = torch.randn(n1, n_out)
    b2 = torch.rand(n_out)

    params = [C, W1, b1, W2, b2]
    for p in params:
        p.requires_grad = True


    ### Determine optimal learning rate

    # Minibatch for lr optimization
    Batch_frac_lr = 1/1000

    # Learning rate exponent values
    lres = torch.linspace(-3, 0, 100)
    # lrs = 10**lres

    # Run SGD for all the learning rates to determine the optimal one
    losses = sgd(N_tr, Batch_frac_lr, X_tr, Y_tr, params, lres)

    # Estimate the optimum lr (this is a really bush league technique, but it might work for now)
    vals, ids = torch.topk(losses, 1, largest=False)
    # min10_lres = lres[ids]
    # lres_opt = min10_lres
    # lres_opt = min10_lres.mean()
    lres_opt = lres[ids] - 0.2

    plt.close('all')
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    fig.suptitle('Training Run Info')

    ax1.plot(lres, losses, 'o-')
    # ax1.show(block=False)   # returns immediately
    ax1.set_xlabel('lres'), ax1.set_ylabel('loss'), ax1.set_title('determine training step size')
    # ax1.pause(0.1)

    # plt.plot(lres,losses)
    plt.show(block=False)   # returns immediately
    # plt.xlabel("lres"), plt.ylabel("loss"), plt.title("Training Step Size Determination")
    plt.pause(0.1)          # lets the GUI draw the window
    print("Estimated optimimum step size =", lres_opt.item(), "\n")
    # Use the individualized values if we want to have different step sizes for the weights and biases
    # lr = 0.1*[100, 100, 1, 100, 1]
    # lr = len(params)*[0.1]

    # L_del = 1
    # dW, db = 500, 10


    ### Training loop: Gradient descent with step size scheduling (to be added later)

    # Define number of steps
    n_steps = 1*10**(6)
    ns = range(n_steps)
    lres_tr = lres_opt.view(1)

    # count = 0
    # min_loss = 1000
    Batch_frac = 1/1000

    lrs, losses_tr = [], []
    # num_nonmon = 0
    for n in range(n_steps):
        lr = 10**lres_tr.item()
        lrs.append(lr)
        loss = sgd(N_tr, Batch_frac, X_tr, Y_tr, params, lres_tr)
        if n % 1000 == 0:
            print("n =", n, "lr =", round(lr,3), \
            "lres =", round(lres_tr.item(), 3), "Loss =", loss.item())
        losses_tr.append(loss.item())

        ## Step size scheduling (previous attemps commented out for now)

        # Update count of losses above the min loss
        # min_loss = min(loss, min_loss)
        # count = (count + 1)*(loss > min_loss)

        # If we haven't gotten a lower loss in a while, the step size is probably too large - reduce it
        # if count >= 200:
        #     print("Too unstable - switch to smaller lr")
        #     lres_tr = lres_tr - 0.05
        #     count = 0
        #     min_loss = 1000
        # num_nonmon = (num_nonmon + 1)*(loss >= loss_old)

    
    ### Loss evaluations on all 3 datasets

    # Final training loss
    logits_tr = forward(params, X_tr)
    loss_tr = F.cross_entropy(logits_tr, Y_tr)
    print("\nFinal Training Loss =", round(loss_tr.item(), 3))

    # Evaluate network on dev set
    logits_dev = forward(params, X_dev)
    loss_dev = F.cross_entropy(logits_dev, Y_dev)
    print("Dev Loss =", round(loss_dev.item(), 3))

    # Evaluate network on validation set
    logits_val = forward(params, X_val)
    loss_val = F.cross_entropy(logits_val, Y_val)
    print("Validation Loss =", round(loss_val.item(), 3))


    ### Sample from the MLP

    num_samples = 20
    # names_samp = num_samples*[None]
    print("\nSample names:")

    for i in range(num_samples):
        cont = c_win*[0]
        name_samp = []
        while True:
            X_cont = torch.tensor([cont])
            logits = forward(params, X_cont)
            probs = logits.softmax(dim=1)
            ix_samp = torch.multinomial(probs, num_samples=1).item()
            if ix_samp == 0:
                break
            c_samp = itos[ix_samp]
            name_samp.append(c_samp)
            cont = cont[1:] + [ix_samp]
        print(''.join(name_samp))
        # names_samp[i] = ''.join(name_samp)

    # Plot results
    ax2.plot(ns, losses_tr, '.-')
    ax2.set_xlabel('steps'), ax2.set_ylabel('loss')
    ax2.set_title('Training Loss vs Time')

    ax3.plot(ns, lrs, '.-')
    ax3.set_xlabel('steps'), ax3.set_ylabel('lr')
    ax3.set_title('Learning Rate vs Time'), ax3.set_ylim(bottom=0)

    plt.show()

    return

def sgd(N, Batch_frac, X, Y, params, lres):
    # Purpose:
    #   Perform stochasitc gradient descent for a number of steps equal to the size
    #   of the lres list supplied. When lres.shape > 1, this function is to be used to 
    #   find the optimal lres from the list. When lres.shape = 1, this function performs
    #   exactly 1 SGD step and is to be used in the primary model training loop.
    #
    # Arguments:
    #   - N: size of dataset to train on
    #   - Batch_frac: Minibatch fraction - portion of data to train on during each step
    #   - X: training input data
    #   - Y: training output data
    #   - params: List of model parameters
    #   - lres: list of learning rate exponents
    # 
    # Returns:
    #   - losses: List of losses corresponding to each lres value

    # Size of minibatch
    N_batch = int(N*Batch_frac)

    # Learning rates
    lrs = 10**lres
    
    losses = []

    for lr in lrs:
        ix = torch.randint(0, N, (N_batch,))
        X_batch, Y_batch = X[ix], Y[ix]

        ### Forward pass
        logits = forward(params, X_batch)

        ## Loss (originally meant to be NLL but switched to cross-entropy)
        # Softmax
        # probs = logits.softmax(dim=1)
    
        # NLL Loss
        # L = -(logits - logits.exp().sum(1, keepdim=True).log()).mean(1)
        # nll = -probs[torch.arange(N),Y].log().mean()
    
        # Cross entropy loss
        cel = F.cross_entropy(logits, Y_batch)
    
        # Total loss (add smoothing later)
        # L = nll
        L = cel

        # Turn this on if we want to add a convergence criteria for stopping training
        # if L_del.item() <= 10**(-2):
        #     break

        # Backward pass
        for p in params:
            p.grad = None
        L.backward()

        # Updates
        for p in params:
            p.data -= lr*p.grad

        losses.append(L.item())

    return torch.tensor(losses)


def forward(params, X):
    # Purpose:
    #   Perform a forward pass of the model
    #
    # Arguments:
    #   - params: List of model parameters
    #   - X: model input data for this forward pass
    # 
    # Returns:
    #   logits: logits corresponding to X


    C,W1,b1,W2,b2 = params[0],params[1],params[2],params[3],params[4]

    # This returns the embedding of each int in X
    emb = C[X]
    
    # First layer output
    h1 = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)

    # Output layer output
    logits = h1 @ W2 + b2

    return logits

c_win = 3
n_dim = 2
makemore_pt2_lec(c_win, n_dim)