from utils import sigmoid,tanh
def sigmoid_diff(x):
    return sigmoid(x)*(1-sigmoid(x))
def tanh_diff(x):
    return 1-(tanh(x))**2
def bptt(y_pred_t,y_t,h_t,W_hy,W_hh,delta_tplus1a,a_t,x_t,h_tminus1):
    delta_tplus1a=delta_tplus1a.reshape(-1,1)
    delta_ty=(y_pred_t-y_t).reshape(-1,1)
    h_t=h_t.reshape(-1,1)
    h_tminus1=h_tminus1.reshape(-1,1)
    x_t=x_t.reshape(-1,1)
    a_t=a_t.reshape(-1,1)

    delta_th=W_hy.T@ delta_ty+W_hh.T @delta_tplus1a
    delta_ta=delta_th*sigmoid_diff(a_t)

    dW_hy=delta_ty@h_t.T
    dW_hh=delta_ta@h_tminus1.T
    dW_xh=delta_ta@x_t.T
    db_h=delta_ta
    db_y=delta_ty

    return dW_xh,dW_hh,dW_hy,db_h,db_y,delta_ta


def rnn_backward(x_list, a_list, h_list, y_pred_list,
                 Y, W_xh, W_hy, W_hh, b_h, b_y):

    T = len(Y)

    dW_xh_total = np.zeros_like(W_xh)
    dW_hh_total = np.zeros_like(W_hh)
    dW_hy_total = np.zeros_like(W_hy)

    db_h_total = np.zeros_like(b_h)
    db_y_total = np.zeros_like(b_y)

    delta_tplus1a = np.zeros((W_hh.shape[0], 1))

    for t in reversed(range(T)):

        y_pred_t = y_pred_list[t]
        y_t = Y[t]

        h_t = h_list[t+1]
        a_t = a_list[t]
        x_t = x_list[t]
        h_tminus1 = h_list[t]

        dW_xh, dW_hh, dW_hy, db_h, db_y, delta_ta = bptt(
            y_pred_t, y_t, h_t,
            W_hy, W_hh,
            delta_tplus1a,
            a_t, x_t, h_tminus1
        )

        dW_xh_total += dW_xh
        dW_hh_total += dW_hh
        dW_hy_total += dW_hy

        db_h_total += db_h
        db_y_total += db_y

        delta_tplus1a = delta_ta

    return (
        dW_xh_total,
        dW_hh_total,
        dW_hy_total,
        db_h_total,
        db_y_total
    )
