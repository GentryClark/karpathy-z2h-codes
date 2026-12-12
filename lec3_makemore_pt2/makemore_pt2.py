import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def lec_fun(c_win, n_dim):

    # Read names file
    names = open("names.txt", 'r').read().splitlines()

    # int to string and string to int
    chars = sorted(list('.qwertyuiopasdfghjklzxcvbnm'))
    # ints = list(range(27))

    stoi = {s:i for i,s in enumerate(chars)}
    itos = {i:s for i,s in enumerate(chars)}
    # stoi = {s:i for s in chars, i in ints}

    # Create training data X ~ N_batch x c_win, Y ~ N_batch, where:
    #   Y[i] = sample character ch from the list of names
    #   X[i] = list of the c_win (qty) characters that precede
    #          ch in the relevant name (padded with preliminary "."s)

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

    # Number of training examples
    N = X.shape[0]

    # Minibatch size
    Batch_frac = 1/10
    N_batch = int(N*Batch_frac)

    ix = torch.randint(0, N, (N_batch,))
    X_batch, Y_batch = X[ix], Y[ix]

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

    # Learning rate
    lres = torch.linspace(-3, 0, 100)
    # lrs = 10**lres

    # Run SGD for all the learning rates to determine the optimal one
    losses = sgd(N_batch, X_batch, Y_batch, c_win, n_dim, params, lres)

    # Estimate the optimum lr (this is a really bush league technique, but it might work for now)
    vals, ids = torch.topk(losses, 1, largest=False)
    min10_lres = lres[ids]
    lres_opt = min10_lres
    # lres_opt = min10_lres.mean()

    plt.close('all')
    plt.plot(lres,losses)
    print("Estimated optimimum step size =", lres_opt.item())
    # Use the individualized values if we want to have different step sizes for the weights and biases
    # lr = 0.1*[100, 100, 1, 100, 1]
    # lr = len(params)*[0.1]

    # L_del = 1
    # dW, db = 500, 10

    ### Training loop: Gradient descent
    n_steps = 10000
    # loss_old = 1000
    lres_tr = lres_opt.view(1)
    count = 0
    min_loss = 1000
    # num_nonmon = 0
    for n in range(n_steps):
        loss = sgd(N_batch, X_batch, Y_batch, c_win, n_dim, params, lres_tr)
        if n % 10 == 0: print("Loss =", loss.item()) 
        min_loss = min(loss, min_loss)
        count = (count + 1)*(loss > min_loss)

        if count >= 10:
            print("Too unstable - switch to smaller lr")
            lres_tr = lres_tr - 0.1
            count = 0
            min_loss = 1000
        # num_nonmon = (num_nonmon + 1)*(loss >= loss_old)

        # loss_old = loss

    plt.show()

    return

def sgd(N_batch, X_batch, Y_batch, c_win, n_dim, params, lres):
    # Perform stochasitc gradient descent until the model is fully trained or the specified number of iterations is reached

    lrs = 10**lres
    # L_old = 1000
    C,W1,b1,W2,b2 = params[0],params[1],params[2],params[3],params[4]
    losses = []

    for lr in lrs:
        ### Forward pass

        # This returns the embedding of each int in X
        emb = C[X_batch]
        
        # First layer output
        h1 = torch.tanh(emb.view(N_batch, c_win*n_dim) @ W1 + b1)

        # Output layer output
        logits = h1 @ W2 + b2

        # Softmax
        # probs = logits.softmax(dim=1)

        # NLL Loss
        # L = -(logits - logits.exp().sum(1, keepdim=True).log()).mean(1)
        # nll = -probs[torch.arange(N_batch),Y].log().mean()

        # Cross entropy loss
        cel = F.cross_entropy(logits, Y_batch)

        # Total loss (add smoothing later)
        # L = nll
        L = cel

        # print("Loss = ", L.item())

        # L_del = torch.abs(L - L_old)

        # Turn this on if we want to add a convergence criteria for stopping training
        # if L_del.item() <= 10**(-2):
        #     break


        # Backward pass
        # W1.grad, b1.grad, W2.grad, b2.grad = None, None, None, None
        for p in params:
            p.grad = None
        L.backward()

        # Updates
        # for p, dp in zip(params, lrs):
        for p in params:
            p.data -= lr*p.grad

        # L_old = L
        losses.append(L.item())

    return torch.tensor(losses)

c_win = 3
n_dim = 2
lec_fun(c_win, n_dim)