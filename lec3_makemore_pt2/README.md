# MLP From Karpathy's Makemore Lectures

A character-level MLP language model that generates new names, built from scratch in PyTorch following (but not copying) Andrej Karpathy's Building makemore Lecture 2 (https://www.youtube.com/watch?v=TCH_1BHY58I), which in turn replicates the MLP described in Bengio et al. (2003).

## My process

For each step of the lecture, I:

1. Listened to Karpathy explain what he was about to build, then paused the video.
2. Wrote my own attempt using what I learned from the micrograd and makemore part 1 lectures.
3. Resumed the video and compared my code to his.
4. Substituted his version only where mine was wrong or clearly less efficient, and kept mine where it was equivalent. 

## Important Info

- **Data:** A long list of names  from `names.txt`, converted to (context, next character) training examples. `.` is character index 0 and serves as both the start-of-name padding and the end-of-name token.
- **Loss:** cross entropy, minimized with minibatch stochastic gradient descent (SGD).
- **Splits:** 80% train / 10% dev / 10% test
- **Hyperparameters:** `c_win = [3]` (context length), `n_dim = [2]` (embedding size), hidden units = 100, batch fractions = 1/1000, training steps = 1e6.

## What's my own work

I didn't think ahead well enough to produce exhaustive documention for which parts of the code are purely mine and which are influenced by Karpathy's work. But a general, nonexhaustive list of items that I developed on my own includes:

- Original step size scheduling scheme attempt (commented out for this version)
- Packaging the forward pass into a forward() function to be used for evaluating losses outside training runs
- Packaging the gradient descent function into an sgd method that can be used for either training or learning rate selection
- Minibatch size selections
- Learning-rate selection criteria
- Train/dev/test data split implementation
- Three-panel diagnostic plot
- Hyperparameterized context window and embedding size

## How to run

```bash
python makemore_pt2.py
```
Requires `names.txt` in the same folder.

## Learning-rate selection

To pick a learning rate, I implemented the process Karpathy spelled out in words and demonstrated (but didn't actually code up). My code sets up a list of 100 lres values spaced linearly from -3 to 0, then runs one SGD update at each value and records the loss. I then take the lres value corresponding to lowest loss and subtract a small value to ensure stability during training, then use that value for the SGD loop. From running this code many times, I found that subtracting 0.2 seems to produce stable descent while still maintaining an acceptably fast converging time. In the future, I want to implement step size scheduling to improve the rate of convergence further.

## Known limitations

I know these aren't ideal. I'm leaving them as-is for now and listing them so they're documented:

- The learning-rate sweep updates the model weights, so the real training run starts from partially trained parameters.
- The sweep uses one noisy minibatch per learning rate, so the chosen rate is approximate.
- The learning rate is constant throughout SGD and could be improved with more intelligent scheduling.
- Many values are hardcoded (batch fraction size, number of neurons in each layer, etc.).

## Future work

- [ ] Implement a learning-rate decay schedule
- [ ] Add one of the improvements suggested in the [Bengio et al. (2003) paper](https://www.jmlr.org/papers/v3/bengio03a.html)
- [ ] Tune hyperparameters to beat the loss from the lecture
- [ ] Add exponential-moving-average (smoothed) weights
- [ ] Scaled parameter initialization
- [ ] Set currently hardcoded hyperparameters as user inputs (example: user determines the number of neurons in the hidden layer)

## Acknowledgments

- names.txt taken from the makemore repo(https://github.com/karpathy/makemore)
- Code based the accompanying lecture series by Andrej Karpathy (https://www.youtube.com/watch?v=TCH_1BHY58I)
- Bengio et al., "A Neural Probabilistic Language Model" (2003).