import torch
import torch.nn.functional as F

def trigram(count_flag, nn_flag, num_names, lam_count, lam_nn):
    ###Steps
    # Read in data


    # Build P tensor (dim 3)
        # P(i,j,k) = prob char k follows chars i and j

        # Create stoi and itos
            # Add . char to both
        # Turn word list into trigram list
        # Use 3 nested for loops to calculate number of each trigram
            # Initialize P to zeroes(3)
            # P(ijk) = (1_N_trigrams) * number of times the trigram ijk appears in the name list
            # Eliminate the trigrams with a . in the middle


    # plot P tensor using matplotlib from lecture



    ### Counting first
    # if count_flag = 1, do this

    # for N_tri = number of requested trigrams
        # while true
            # choose next trigram
            # if trigram ends in a ".", break


    ### NN second
    # if count_nn = 1, do this


    # Read in data
    names = open('names.txt', 'r').read().splitlines()

    # Create stoi and itos
    letters = list('.abcdefghijklmnopqrstuvwxyz')
    n_l = len(letters)
    stoi = {s:i for i,s in enumerate(letters)}
    itos = {i:s for s,i in stoi.items()}
    # inds = list(range(n_l))
    # stoi = list(zip(letters,inds))

    # names_join = '.'.join(names)

    # Build tensor for number of each trigram
    N_tri = torch.zeros(n_l, n_l, n_l)
    xs, ys = [], []
    # max_i, max_j = 0, 0
    for n in names:
        name = ['.'] + list(n) + ['.']
        for c1, c2, c3 in list(zip(name, name[1:], name[2:])):
            i,j,k = stoi[c1],stoi[c2],stoi[c3]
            # print([c1, c2, c3])
            N_tri[i,j,k] += 1

            # max_i, max_j = max(max_i,i), max(max_j,j)
            # print("max_i = ", max_i, " max_j = ", max_j)

            # Inputs and outputs for the neural net
            xs.append(i*n_l+j)
            ys.append(k)

    # print("max_i = ", max_i, " max_j = ", max_j)
        

    # Initialize the list of names
    names_gen = num_names*[None]

    ### Counting
    if count_flag == 1:
        ### Build probs tensors

        # Sum over number of trigrams
        # (result is the bigram matrix from the makemore lecture example)
        N_bi = N_tri.sum(2,keepdim=True)

        # Sum over number of bigrams
        N_bi_sum = N_bi.sum(1,keepdim=True)

        # Model smoothing
        # lam_count = 1
    
        P_bi = (N_bi + lam_count)/(N_bi_sum + n_l*lam_count)
        P_tri = (N_tri + lam_count)/(N_bi + n_l*lam_count)
    
        # P_tri check
        # for i in range(n_l):
        #     for j in range(n_l):
        #         print(P_tri[i,j,:].sum().item())
    
        # NLL of the model
        # L = (-P_tri[P_tri != 0].log().sum() / N_tri[P_tri != 0].sum()).item()
        L = -P_tri[P_tri != 0].log().mean().item()
    
        # Need bigram tensor for the first character in each word
        P_first = P_bi[stoi['.']].flatten()
    
        for i in range(num_names):
            ind_start = torch.multinomial(P_first, 1, replacement=True).item()
            # ch_start = itos[ind_start]
            tri = [stoi['.'], ind_start]
            name_gen = [itos[tri[1]]]
            while True:
                ind_next = torch.multinomial(P_tri[tri[0], tri[1], :], 1, replacement=True).item()
                if ind_next == 0: break

                ch_next = itos[ind_next]
                name_gen.append(ch_next)
                tri = [tri[-1], ind_next]
            names_gen[i] = ''.join(name_gen)

        print("With counting: \nLoss = ", L, "\nnames list = ")
        for name in names_gen:
            print(" ", name)
        

    ### Neural Network
    if nn_flag == 1:

        # Initialize everything
        xs, ys = torch.tensor(xs), torch.tensor(ys)
        xenc = F.one_hot(xs, n_l**2).float()
        yenc = F.one_hot(ys, n_l).float()

        W = torch.randn(n_l**2, n_l, requires_grad=True)
        # logits = xenc @ W
        # logprobs = logits - logits.exp().sum(0, keepdim=True)
        # NLL = -logprobs[torch.arange(ys.size(0)), ys].mean()
        l_old = float('inf')

        W.grad = None
        # W_grad_norm = 1
        h = 500
        delta = 1
        # lam_nn = 1

        # Training loop
        while delta >= 10**(-5):
            ### Forward pass

            # Softmax
            # logits = xenc @ W

            # Faster way of doing the matrix multiplication with one-hot vectors
            logits = W[xs]
            logprobs = logits - logits.exp().sum(1, keepdim=True).log()
            nll = -logprobs[torch.arange(ys.size(0)), ys].mean()
            L = nll + lam_nn*(W**2).mean()
            l_new = L.item()

            # l_old = NLL.data.item()

            ### Backward pass
            W.grad = None
            L.backward()
            W.data -= h*W.grad
            
            delta = abs(l_new - l_old)
            l_old = l_new

            # W_grad_norm = W.grad.norm()
            print(l_new)

        # Prob matrix (output of the neural net)
        P_nn = logprobs.exp()

        # Probability of choosing the beginning character of each word
        P_nn_start = P_nn[torch.where(xs<=27)[0]]
        P_nn_bi = P_nn_start.sum(0)/P_nn_start.sum()

        for i in range(num_names):
            ind_start = torch.multinomial(P_nn_bi, 1, replacement=True).item()
            # ch_start = itos[ind_start]
            tri = [stoi['.'], ind_start]
            name_gen = [itos[tri[1]]]
            while True:
                bi_ind = tri[0]*(n_l-1) + tri[1]
                ind_next = torch.multinomial(P_nn[bi_ind, :], 1, replacement=True).item()
                if ind_next == 0: break

                ch_next = itos[ind_next]
                name_gen.append(ch_next)
                tri = [tri[-1], ind_next]
            names_gen[i] = ''.join(name_gen)

        print("\nWith a one-layer NN: \n Loss = ", L.item(), "\n names list = ")
        for name in names_gen:
            print(" ", name)


count_flag = 1
nn_flag = 1
num_names = 5
lam_count = 1
lam_nn = 0
trigram(count_flag, nn_flag, num_names, lam_count, lam_nn)