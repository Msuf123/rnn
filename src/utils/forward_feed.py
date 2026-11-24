import numpy as np
def initialise(n,m,k):
    W_xh=np.random.randn(m,n)*np.sqrt(2.0/(m+n))
    W_hh=np.random.randn(m,m)*np.sqrt(2.0/(2*m))
    W_hy=np.random.randn(k,m)*np.sqrt(2.0/(k+m))
    b_h=np.zeros((m,1))
    b_y=np.zeros((k,1))
    return W_xh,W_hh,W_hy,b_h,b_y
def sigmoid(x):
    return 1/(1+np.exp(-x))
def tanh(x):
    return np.tanh(x)
def forward_pass(W_xh,W_hh,W_hy,b_h,b_y,x_t,h_tminus1):
    x_t=x_t.reshape(-1,1)
    a_t=W_xh @ x_t + W_hh @h_tminus1+b_h
    h_t=sigmoid(a_t)
    y_pred_t=W_hy@h_t+b_y
    return a_t,h_t,y_pred_t
##Till this above code we are only having one pass now we need a way to make everthing in sequence.
def rnn_forward(X,h_0,W_xh,W_hh,W_hy,b_h,b_y):
    T=len(X)
    x_list=[]
    a_list=[]
    h_list=[h_0]
    y_pred_list=[]
    for t in range(T):
        x_t=X[t].reshape(-1,1)
        h_tminus1=h_list[-1]
        x_list.append(x_t)
        a_t,h_t,y_pred_t=forward_pass(W_xh,W_hh,W_hy,b_h,b_y,x_t,h_tminus1)
    return x_list,a_list,h_list,y_pred_list
