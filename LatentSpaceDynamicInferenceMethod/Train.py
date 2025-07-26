import os

import ot
from torchdiffeq import odeint
import torch
import torch.nn as nn
import torch.optim as optim

import time


# --------------------
# loss
# --------------------

class ODEFunc(nn.Module):
    def __init__(self, net, para_v_g=(1,1)):
        super().__init__()
        self.net = net
        # para
        self.lambda_v = para_v_g[0]
        self.lambda_g = para_v_g[1]

    def forward(self, t, state):
        # state = (xt, lnwt, wfrt)
        xt, lnwt, _ = state
        v = self.net.v(t, xt)
        g = self.net.g(t, xt)
        dwfr = (self.lambda_v * torch.norm(v,dim=1)**2 + self.lambda_g * torch.norm(g,dim=1)**2).unsqueeze(1) * torch.exp(lnwt)
        return v, g, dwfr
    
def LossesForTimeSeries(data, net, autoencoder=None, time_indices=(0,1), WFR_mode='global', para_v_g=(1,1)):
    n0 = data.mass[time_indices[0]].item()
    device = data.device
    times = data.times[torch.tensor(time_indices)].type(torch.float32).to(device)
    n_times = len(time_indices)
    t1 = time.time()
    # x0_data, w0_data
    x0_data = data.info[data.labels==times[0].item()]
    if autoencoder: x0_data = autoencoder.encoded(x0_data)
    else: x0_data = x0_data[:,1:]
    w0_data = (torch.ones(n0, 1) / data.mass[0].item()).type(torch.float32).to(device)
    t2 = time.time()
    # wfr
    init_value = (x0_data, torch.zeros(n0, 1).type(torch.float32).to(device), torch.zeros(n0, 1).type(torch.float32).to(device))
    xt_pred, lnwt_pred, wfr = odeint(ODEFunc(net, para_v_g), init_value, times, options=dict(step_size=0.1),method='euler')
    wt_pred = torch.exp(lnwt_pred) * w0_data
    t3 = time.time()
    # WFR
    if WFR_mode=='global': Loss_WFR = wfr[-1].mean()
    elif WFR_mode=='local': Loss_WFR = wfr[1].mean()
    elif WFR_mode=='all': Loss_WFR = wfr.sum((0)).mean()
    else: raise ValueError('`WFR_mode` must be `global` or `local` or `all`!')
    t4 = time.time()
    # Matching: Mass
    mass_pred = wt_pred.sum((1,2))
    Loss_Mass = torch.abs(data.mass_relative[torch.tensor(time_indices)] - mass_pred).sum()
    t5 = time.time()
    # Matching: OT
    loss_OT = torch.zeros(n_times).type(torch.float32).to(device)
    th1 = th2 = 0.
    for i in range(n_times):
        tt1 = time.time()
        w1 = torch.ones(data.mass[time_indices[i]]).type(torch.float32).to(device)
        w1 /= w1.sum()
        w2 = wt_pred[i].reshape(-1)
        w2 /= w2.sum()
        xt_data = data.info[data.labels==times[i].item()]
        if autoencoder: xt_data = autoencoder.encoded(xt_data)
        else: xt_data = xt_data[:,1:]
        M = torch.cdist(xt_data, xt_pred[i], p=2)
        tt2 = time.time()
        loss_OT[i] = ot.emd2(w1, w2, M, numThreads=4)
        # loss_OT[i] = torch.sum(ot.sinkhorn(w1, w2, M, 1) * M)
        # loss_OT[i] = torch.sum(ot.emd(w1, w2, M) * M)
        tt3 = time.time()
        th1 += tt2-tt1
        th2 += tt3-tt2
    Loss_OT = loss_OT.sum()
    t6 = time.time()
    # time
    # print(f'Time_OT = {t6-t5}')
    # print(f'half time 1 = {th1}')
    # print(f'half time 2 = {th2}')
    # print(f'time else = {t5-t1}')
    return Loss_WFR, Loss_Mass, Loss_OT

def Losses(data, net, autoencoder=None, time_indices_list=[(0,1)], WFR_mode='global', para=(1,1,1,1), para_v_g=(1,1)):
    Loss_WFR = torch.tensor([0.], requires_grad=True).type(torch.float32).to(data.device)
    Loss_Mass = torch.tensor([0.], requires_grad=True).type(torch.float32).to(data.device)
    Loss_OT = torch.tensor([0.], requires_grad=True).type(torch.float32).to(data.device)
    Loss_AE = torch.tensor([0.], requires_grad=True).type(torch.float32).to(data.device)
    if (para[0]!=0) or (para[1]!=0) or (para[2]!=0):
        for time_indices in time_indices_list:
            loss_WFR, loss_Mass, loss_OT = LossesForTimeSeries(data, net, autoencoder, time_indices=time_indices, WFR_mode=WFR_mode, para_v_g=para_v_g)
            Loss_WFR = Loss_WFR + loss_WFR
            Loss_Mass = Loss_Mass + loss_Mass
            Loss_OT = Loss_OT + loss_OT
    if autoencoder and (para[3]!=0): Loss_AE = nn.MSELoss()(data.info, autoencoder(data.info))
    return para[0]*Loss_WFR, para[1]*Loss_Mass, para[2]*Loss_OT, para[3]*Loss_AE

# --------------------
# train
# --------------------

# train autoencoder or net
def train(data, net, autoencoder, time_indices_list, train_mode='autoencoder', 
    WFR_mode='global', lr=1e-2, iters=30, para=(1,1,1,1), para_v_g=(1,1), output_gap=1
):
    if train_mode=='autoencoder':
        if autoencoder==None: raise AttributeError('autoencoder is missing.')
        for param in net.parameters():
            param.requires_grad = False
        for param in autoencoder.parameters():
            param.requires_grad = True
        parameters = autoencoder.parameters()
    elif train_mode=='net':
        for param in net.parameters():
            param.requires_grad = True
        if not autoencoder==None:
            for param in autoencoder.parameters():
                param.requires_grad = False
        parameters = net.parameters()
    else: raise ValueError('`train_mode` must be `net` or `autoencoder`.')

    optimizer = optim.Adam(parameters, lr=lr, weight_decay=0.01)
    # lr_adjust = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[iters-200,iters-100, iters-50], gamma=0.5, last_epoch=-1)

    LOSS = []
    LOSS_WFR = []
    LOSS_Mass = []
    LOSS_OT = []
    LOSS_AE = []

    for iter in range(iters):
        optimizer.zero_grad()
        Loss_WFR, Loss_Mass, Loss_OT, Loss_AE = Losses(data, net, autoencoder, time_indices_list, WFR_mode=WFR_mode, para=para, para_v_g=para_v_g)
        Loss = Loss_WFR + Loss_Mass + Loss_OT + Loss_AE
        Loss.backward()
        optimizer.step()
        # lr_adjust.step()

        LOSS.append(Loss.item())
        LOSS_WFR.append(Loss_WFR.item())
        LOSS_Mass.append(Loss_Mass.item())
        LOSS_OT.append(Loss_OT.item())
        LOSS_AE.append(Loss_AE.item())

        if output_gap != 0:
            if (iter+1)%output_gap==0: print(f'iter: {iter+1}, \t Loss: {Loss.item():.6f}.')

    return LOSS, LOSS_WFR, LOSS_Mass, LOSS_OT, LOSS_AE



# --------------------
# save / load parameters
# --------------------

def save_params(data, net, autoencoder, path='../params/', name='final'):
    os.makedirs(path+data.name, exist_ok=True)
    torch.save(autoencoder.state_dict(), path+data.name+'/AE_'+name+'.pth')
    torch.save(net.state_dict(), path+data.name+'/net_'+name+'.pth')

def load_params(data, net, autoencoder, path='../params/', name='final'):
    autoencoder.load_state_dict(torch.load(path+data.name+'/AE_'+name+'.pth'))
    net.load_state_dict(torch.load(path+data.name+'/net_'+name+'.pth'))


