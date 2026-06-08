import cupy as cp

def fc_forward(X, W, B):
    return cp.dot(X, W) + B

def fc_backward(delta, W, X_previous):
    dW = cp.dot(X_previous.T, delta)
    dB = cp.sum(delta, axis=0, keepdims=True)
    d_upstream = cp.dot(delta, W.T)
    return dW, dB, d_upstream

def softmax(Z):
    Z_max = cp.max(Z, axis=1, keepdims=True)
    exp_Z = cp.exp(Z - Z_max)
    return exp_Z / cp.sum(exp_Z, axis=1, keepdims=True)

def conv_fw(X, W, B, stride=1, padding=0):
    N, C, H, W_dim = X.shape
    F, _, KH, KW = W.shape
    X_padded = cp.pad(X, ((0,0), (0,0), (padding, padding), (padding, padding)), mode="constant") if padding > 0 else X
    H_out = int((H - KH + 2 * padding) / stride + 1)
    W_out = int((W_dim - KW + 2 * padding) / stride + 1)
    Z = cp.zeros((N, F, H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            h_start, w_start = i * stride, j * stride
            X_slice = X_padded[:, :, h_start:h_start+KH, w_start:w_start+KW]
            for a in range(F):
                Z[:, a, i, j] = cp.sum(X_slice * W[a], axis=(1, 2, 3)) + B[a]
    return Z

def conv_backward(delta, X, W, stride=1, padding=0):
    N, C, H, W_dim = X.shape
    F, _, KH, KW = W.shape
    _, _, H_out, W_out = delta.shape
    dW = cp.zeros_like(W)
    dB = cp.zeros((F, 1))
    X_padded = cp.pad(X, ((0,0), (0,0), (padding, padding), (padding, padding)), mode='constant') if padding > 0 else X
    d_upstream_padded = cp.zeros_like(X_padded)
    for f in range(F):
        dB[f] = cp.sum(delta[:, f, :, :])
    for i in range(H_out):
        for j in range(W_out):
            h_start, w_start = i * stride, j * stride
            X_slice = X_padded[:, :, h_start:h_start+KH, w_start:w_start+KW]
            for f in range(F):
                delta_pixel = delta[:, f, i, j].reshape(N, 1, 1, 1)
                dW[f] += cp.sum(X_slice * delta_pixel, axis=0)
                d_upstream_padded[:, :, h_start:h_start+KH, w_start:w_start+KW] += W[f] * delta_pixel
    delta_upstream = d_upstream_padded[:, :, padding:-padding, padding:-padding] if padding > 0 else d_upstream_padded
    return dW, dB, delta_upstream

def relu_fw(Z): return cp.maximum(0, Z)
def relu_bw(delta, Z): return delta * (Z > 0)

def maxpool_fw(A_conv):
    N, F, H, W = A_conv.shape
    H_out, W_out = H // 2, W // 2
    Pool_Out = cp.zeros((N, F, H_out, W_out))
    pool_mask = cp.zeros_like(A_conv, dtype=bool)
    for i in range(H_out):
        for j in range(W_out):
            h_start, w_start = i * 2, j * 2
            patch = A_conv[:, :, h_start:h_start+2, w_start:w_start+2]
            max_val = cp.max(patch, axis=(2, 3), keepdims=True)
            Pool_Out[:, :, i, j] = max_val.squeeze()
            pool_mask[:, :, h_start:h_start+2, w_start:w_start+2] = (patch == max_val)
    return Pool_Out, pool_mask

def maxpool_bw(delta_incoming, pool_mask):
    delta_expanded = cp.repeat(cp.repeat(delta_incoming, 2, axis=2), 2, axis=3)
    return delta_expanded * pool_mask

def flatten_fw(Z):
    N, F, H, W_dim = Z.shape
    cache_shape = Z.shape
    return Z.reshape(N, F * H * W_dim), cache_shape

def flatten_backward(delta_fc, cache_shape):
    return delta_fc.reshape(cache_shape)

def dropout_fw(A_flat, drop_rate=0.5, training=True):
    if not training or drop_rate == 0.0: return A_flat, cp.ones_like(A_flat, dtype=bool)
    dropout_mask = (cp.random.rand(*A_flat.shape) >= drop_rate)
    return (A_flat * dropout_mask) / (1.0 - drop_rate), dropout_mask

def dropout_backward(delta_fc, dropout_mask, drop_rate=0.5):
    return (delta_fc * dropout_mask) / (1.0 - drop_rate)


# THE COMPLETE ARCHITECTURE CONTAINER

class AlexNetScratch:
    def __init__(self):
        self.W_conv = cp.random.randn(4, 1, 3, 3) * cp.sqrt(2.0 / (1 * 3 * 3))
        self.B_conv = cp.zeros((4, 1))
        # Input features are now exactly 676 because Max Pooling downsampled the spatial sizing!
        self.W_fc = cp.random.randn(676, 2) * cp.sqrt(2.0 / 676)
        self.B_fc = cp.zeros((1, 2))
        self.forward_states = {}

    def forward(self, X_images, training=True):
        Z_conv = conv_fw(X_images, self.W_conv, self.B_conv, stride=1, padding=0)
        A_conv = relu_fw(Z_conv)
        A_pool, pool_mask = maxpool_fw(A_conv)
        A_flat, cache_shape = flatten_fw(A_pool)
        A_drop, dropout_mask = dropout_fw(A_flat, drop_rate=0.5, training=training)
        Z_fc = fc_forward(A_drop, self.W_fc, self.B_fc)
        
        self.forward_states = {
            'X_images': X_images, 'Z_conv': Z_conv, 'pool_mask': pool_mask,
            'cache_shape': cache_shape, 'dropout_mask': dropout_mask, 'A_drop': A_drop, 'A_flat': A_flat
        }
        return Z_fc

    def backward(self, initial_delta):
        X_images = self.forward_states['X_images']
        Z_conv = self.forward_states['Z_conv']
        pool_mask = self.forward_states['pool_mask']
        dropout_mask = self.forward_states['dropout_mask']
        cache_shape = self.forward_states['cache_shape']
        A_drop = self.forward_states['A_drop']
        A_flat = self.forward_states['A_flat']
        
        dW_fc, dB_fc, delta_upstream_fc = fc_backward(initial_delta, self.W_fc, A_drop)
        delta_drop = dropout_backward(delta_upstream_fc, dropout_mask, drop_rate=0.5)
        delta_pool_flat = flatten_backward(delta_drop, cache_shape)
        delta_pool = maxpool_bw(delta_pool_flat, pool_mask)
        delta_conv_gated = relu_bw(delta_pool, Z_conv)
        dW_conv, dB_conv, _ = conv_backward(delta_conv_gated, X_images, self.W_conv, stride=1, padding=0)
        
        return {'dW_fc': dW_fc, 'dB_fc': dB_fc, 'dW_conv': dW_conv, 'dB_conv': dB_conv}

def train_model(model, X_train, Y_train, epochs=10, learning_rate=0.01):
    print("Firing up complete bare-metal AlexNet optimization engine...")
    for epoch in range(epochs):
        logits = model.forward(X_train, training=True)
        exp_logits = cp.exp(logits - cp.max(logits, axis=1, keepdims=True))
        probs = exp_logits / cp.sum(exp_logits, axis=1, keepdims=True)
        loss = -cp.sum(Y_train * cp.log(probs + 1e-15)) / X_train.shape[0]
        initial_delta = (probs - Y_train) / X_train.shape[0]
        gradients = model.backward(initial_delta)
        
        model.W_fc   -= learning_rate * gradients['dW_fc']
        model.B_fc   -= learning_rate * gradients['dB_fc']
        model.W_conv -= learning_rate * gradients['dW_conv']
        model.B_conv -= learning_rate * gradients['dB_conv']
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} -> Categorical Cross-Entropy Loss: {loss:.6f}")

if __name__ == "__main__":
    alexnet = AlexNetScratch()
    mock_dataset = cp.random.randn(3, 1, 28, 28)
    true_targets = cp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    train_model(alexnet, mock_dataset, true_targets, epochs=10, learning_rate=0.05)