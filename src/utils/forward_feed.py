
import numpy as np


def initialise(n, m, k):
    W_xh = np.random.randn(m, n) * np.sqrt(2.0 / (m + n))
    W_hh = np.random.randn(m, m) * np.sqrt(1.0 / m)
    W_hy = np.random.randn(k, m) * np.sqrt(2.0 / (k + m))

    b_h = np.zeros((m, 1))
    b_y = np.zeros((k, 1))

    return W_xh, W_hh, W_hy, b_h, b_y


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def softmax(x):
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def forward_pass(W_xh, W_hh, W_hy, b_h, b_y, x_t, h_tminus1):
    x_t = x_t.reshape(-1, 1)

    a_t = W_xh @ x_t + W_hh @ h_tminus1 + b_h
    h_t = np.tanh(a_t)  

    logits = W_hy @ h_t + b_y
    y_pred_t = softmax(logits)

    return a_t, h_t, y_pred_t


def rnn_forward(X, h_0, W_xh, W_hh, W_hy, b_h, b_y):
    T = len(X)

    x_list = []
    a_list = []
    h_list = [h_0]
    y_pred_list = []

    for t in range(T):
        x_t = X[t].reshape(-1, 1)
        h_tminus1 = h_list[-1]

        a_t, h_t, y_pred_t = forward_pass(
            W_xh, W_hh, W_hy, b_h, b_y,
            x_t, h_tminus1
        )

        x_list.append(x_t)
        a_list.append(a_t)
        h_list.append(h_t)
        y_pred_list.append(y_pred_t)

    return x_list, a_list, h_list, y_pred_list
