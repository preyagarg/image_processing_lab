import numpy as np

np.random.seed(0)

# random 3x3 input matrix
x = np.random.randint(0, 10, (3, 3)).astype(np.float64)
print('Input 3x3 matrix:')
print(x)

# ---------------- padding (P = 1) ----------------
P = 1
padded = np.zeros((3 + 2 * P, 3 + 2 * P), dtype=np.float64)
padded[P:P+3, P:P+3] = x
print('\nZero padded matrix (P = 1):')
print(padded)

# ---------------- convolution ----------------
kernel = np.array([[ 1, 0, -1],
                   [ 1, 0, -1],
                   [ 1, 0, -1]], dtype=np.float64)
bias = 0.5
print('\nKernel:')
print(kernel)

# output size = (N - F + 2P) / S + 1 = (3 - 3 + 2) / 1 + 1 = 3
k = kernel.shape[0]
out_size = padded.shape[0] - k + 1
conv = np.zeros((out_size, out_size), dtype=np.float64)
for i in range(out_size):
    for j in range(out_size):
        conv[i, j] = np.sum(padded[i:i+k, j:j+k] * kernel) + bias
print('\nConvolution output (stride 1, P = 1):')
print(conv)

# ---------------- activation functions ----------------
relu = np.maximum(0, conv)
sigmoid = 1 / (1 + np.exp(-conv))
print('\nReLU output:')
print(relu)
print('\nSigmoid output:')
print(np.round(sigmoid, 4))

# ---------------- pooling (2x2 window, stride 1) ----------------
pool = 2
stride = 1
p_size = (relu.shape[0] - pool) // stride + 1
max_pool = np.zeros((p_size, p_size), dtype=np.float64)
min_pool = np.zeros((p_size, p_size), dtype=np.float64)
for i in range(p_size):
    for j in range(p_size):
        region = relu[i*stride:i*stride+pool, j*stride:j*stride+pool]
        max_pool[i, j] = np.max(region)
        min_pool[i, j] = np.min(region)
global_avg = np.mean(relu)
print('\nMax pooling (2x2, stride 1):')
print(max_pool)
print('\nMin pooling (2x2, stride 1):')
print(min_pool)
print('\nGlobal average pooling: %.4f' % global_avg)

# ---------------- flattening ----------------
flat = max_pool.flatten()
print('\nFlattened vector:')
print(flat)

# ---------------- fully connected (dense) layer ----------------
units = 3
W = np.random.randn(flat.shape[0], units) * 0.5
b = np.zeros(units)
dense = flat @ W + b
print('\nDense layer weights:')
print(np.round(W, 4))
print('\nDense layer output (3 units):')
print(np.round(dense, 4))

# ---------------- batch normalization ----------------
# a batch of 4 dense outputs (the one above + 3 random ones)
batch = np.vstack([dense, np.random.randn(3, units) * 3])
eps = 1e-5
gamma = np.ones(units)
beta = np.zeros(units)
mu = np.mean(batch, axis=0)
var = np.var(batch, axis=0)
batch_norm = gamma * (batch - mu) / np.sqrt(var + eps) + beta
print('\nBatch (4 samples x 3 units):')
print(np.round(batch, 4))
print('\nBatch normalized (mean ~ 0, variance ~ 1 per unit):')
print(np.round(batch_norm, 4))

# ---------------- dropout ----------------
rate = 0.5
mask = (np.random.rand(*batch_norm.shape) >= rate).astype(np.float64)
dropout = batch_norm * mask / (1 - rate)
print('\nDropout mask (rate = 0.5):')
print(mask)
print('\nAfter dropout (inverted dropout scaling):')
print(np.round(dropout, 4))

# softmax to turn dense output into class probabilities
exp = np.exp(dense - np.max(dense))
softmax = exp / np.sum(exp)
print('\nSoftmax probabilities:')
print(np.round(softmax, 4))

# ---------------- early stopping ----------------
# simulated validation losses over epochs
val_losses = [1.10, 0.92, 0.81, 0.76, 0.75, 0.77, 0.78, 0.80, 0.83]
patience = 3
best = np.inf
best_epoch = 0
wait = 0
print('\nEarly stopping (patience = %d):' % patience)
for epoch in range(len(val_losses)):
    loss = val_losses[epoch]
    if loss < best:
        best = loss
        best_epoch = epoch + 1
        wait = 0
        print('Epoch %d: val_loss = %.2f (improved)' % (epoch + 1, loss))
    else:
        wait += 1
        print('Epoch %d: val_loss = %.2f (no improvement %d/%d)' % (epoch + 1, loss, wait, patience))
        if wait >= patience:
            print('Stopped at epoch %d, best epoch = %d with val_loss = %.2f' % (epoch + 1, best_epoch, best))
            break
