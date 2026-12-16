
import numpy as np


def sigmoid_diff(x):
    from utils.forward_feed import sigmoid
    s = sigmoid(x)
    return s * (1 - s)


def bptt(
    y_pred_t, y_t, h_t,
    W_hy, W_hh,
    delta_tplus1a,
    a_t, x_t, h_tminus1
):
    delta_ty = y_pred_t - y_t

    delta_th = (
        W_hy.T @ delta_ty +
        W_hh.T @ delta_tplus1a
    )

    delta_ta = delta_th * sigmoid_diff(a_t)

    dW_hy = delta_ty @ h_t.T
    dW_hh = delta_ta @ h_tminus1.T
    dW_xh = delta_ta @ x_t.T

    db_h = delta_ta
    db_y = delta_ty

    return (
        dW_xh, dW_hh, dW_hy,
        db_h, db_y, delta_ta
    )


def rnn_backward(
    x_list, a_list, h_list, y_pred_list,
    Y, W_xh, W_hy, W_hh, b_h, b_y
):
    T = len(Y)

    dW_xh_total = np.zeros_like(W_xh)
    dW_hh_total = np.zeros_like(W_hh)
    dW_hy_total = np.zeros_like(W_hy)

    db_h_total = np.zeros_like(b_h)
    db_y_total = np.zeros_like(b_y)

    delta_tplus1a = np.zeros_like(h_list[0])

    for t in reversed(range(T)):
        (
            dW_xh, dW_hh, dW_hy,
            db_h, db_y, delta_ta
        ) = bptt(
            y_pred_list[t], Y[t], h_list[t + 1],
            W_hy, W_hh,
            delta_tplus1a,
            a_list[t], x_list[t], h_list[t]
        )

        dW_xh_total += dW_xh
        dW_hh_total += dW_hh
        dW_hy_total += dW_hy

        db_h_total += db_h
        db_y_total += db_y

        delta_tplus1a = delta_ta

    return (
        dW_xh_total / T,
        dW_hh_total / T,
        dW_hy_total / T,
        db_h_total / T,
        db_y_total / T
    )
