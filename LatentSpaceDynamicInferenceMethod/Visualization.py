import numpy as np
import matplotlib.pyplot as plt

import torch

# --------------------
# high dim data visualization
# --------------------

from sklearn.decomposition import PCA

def plot_PCA_2D(data, autoencoder=None, c='b', s=5, show=True):
    if not autoencoder==None: data = autoencoder.encoded(data)
    if isinstance(data, torch.Tensor): data = data.cpu().detach().numpy()
    pca = PCA(n_components=2, random_state=10)
    data = pca.fit_transform(data)
    # plot
    if show:
        plt.figure(figsize=(8, 6))
        plt.scatter(data[:,0], data[:,1], alpha=0.5, c=c, s=s)
        plt.title("PCA Visualization")
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.show()
    return pca

from sklearn.manifold import TSNE

def plot_TSNE_2D(data, autoencoder=None, c='b', s=1, show=True):
    if not autoencoder==None: data = autoencoder.encoded(data)
    if isinstance(data, torch.Tensor): data = data.cpu().detach().numpy()
    tsne = TSNE(n_components=2, random_state=10)
    data = tsne.fit_transform(data)
    # plot
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:,0], data[:,1], alpha=0.5, c=c, s=s)
    plt.title("t-SNE Visualization")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    if show: plt.show()
    return tsne

def plot_TSNE_3D(data, autoencoder=None, c='b', s=1, show=True):
    if not autoencoder==None: data = autoencoder.encoded(data)
    if isinstance(data, torch.Tensor): data = data.cpu().detach().numpy()
    tsne = TSNE(n_components=3, random_state=10)
    data = tsne.fit_transform(data)
    # plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(data[:,0], data[:,1], data[:,2], alpha=0.5, c=c, s=s)
    ax.set_title("t-SNE 3D Visualization")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_zlabel("Dimension 3")
    if show: plt.show()
    return tsne


import umap

def plot_UMAP_2D(data, autoencoder=None, c='b', s=1, show=True):
    if not autoencoder==None: data = autoencoder.encoded(data)
    if isinstance(data, torch.Tensor): data = data.cpu().detach().numpy()
    ump = umap.UMAP(n_components=2)
    data = ump.fit_transform(data)
    # plot
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:,0], data[:,1], alpha=0.5, c=c, s=s)
    plt.title("UMAP Projection")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    if show: plt.show()
    return ump

def plot_UMAP_3D(data, autoencoder=None, c='b', s=1, show=True):
    if not autoencoder==None: data = autoencoder.encoded(data)
    if isinstance(data, torch.Tensor): data = data.cpu().detach().numpy()
    ump = umap.UMAP(n_components=3)
    data = ump.fit_transform(data)
    # plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(data[:,0], data[:,1], data[:,2], alpha=0.5, c=c, s=s)
    ax.set_title("UMAP Projection")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_zlabel("UMAP 3")
    if show: plt.show()
    return ump

def scatter_data(data, autoencoder=None, dim1=0, dim2=1, mode='raw'):
    plt.figure(figsize=(6, 6))
    plot_data = data.info
    if mode=='raw': plot_data = plot_data[:,1:]
    elif (mode=='encode') & (autoencoder!=None): plot_data = autoencoder.encoded(plot_data)
    elif (mode=='decode') & (autoencoder!=None): plot_data = autoencoder(plot_data)[:,1:]
    else: raise ValueError('`mode` is undefined or `autoencoder` is missing!')
    plot_data = plot_data.cpu().detach().numpy()
    plt.scatter(plot_data[:, dim1], plot_data[:, dim2], c=data.labels.cpu().detach().numpy(), marker='o', s=2)
    # plt.title('Data Points in Latent Space')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.xlim([-0.1,1.1])
    plt.ylim([-0.1,1.1])
    if mode=='raw': plt.title('data in raw space')
    elif mode=='encode': plt.title('data in latent space')
    elif mode=='decode': plt.title('data in raw space (after decoder)')
    plt.grid(True)
    plt.show()



# --------------------
# plot dynamic process
# --------------------

def plot_dynamic(data, net, autoencoder=None, pca=None, dim1=0, dim2=1, color_mode='t', velocity=True, trajectory=False, num_plot=50, 
                 xlim=[0,1], ylim=[0,1], scale=1, s=2, ):
    device = data.device
    plt.figure(figsize=(6,6))
    title = 'data in latent space'
    # plot data
    for i in range(data.n_times):
        t = data.times[i]
        # plot_indices
        plot_indices = torch.randperm(data.mass[i])[:num_plot]
        # x
        if autoencoder==None: x = data.values[data.labels==t].cpu().detach().numpy()
        else: x = autoencoder.encoded(data.info[data.labels==t]).cpu().detach().numpy()
        # v
        v = net.v(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # g
        g = net.g(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # PCA
        if not pca==None: 
            x = pca.components_ @ np.expand_dims(x, axis=-1)
            x = np.squeeze(x, axis=-1) 
            v = pca.components_ @ np.expand_dims(v, axis=-1)
            v = np.squeeze(v, axis=-1)
            g = pca.components_ @ np.expand_dims(g, axis=-1)
            g = np.squeeze(g, axis=-1)
        # plot x
        if color_mode=='t':
            vmin = data.times[0]
            vmax = data.times[-1]
            c=t.item()*np.ones(data.mass[i])
        elif color_mode=='g':
            vmin = -1
            vmax = 1
            c=g
        sc = plt.scatter(x[:, dim1], x[:, dim2], c=c, 
                    marker='o', s=s, label=f'data at t = {t}', cmap='jet',
                    vmin=vmin, vmax=vmax)
        # plot velocity
        if velocity:
            title = 'velocity'
            plt.quiver(x[plot_indices,dim1], x[plot_indices,dim2], v[plot_indices,dim1], v[plot_indices,dim2], 
                       scale_units='xy', scale=scale, width=0.003)
    # plot trajectory
    if trajectory:
        title = 'trajectory'
        plot_indices = torch.randperm(data.mass[0])[:num_plot]
        if not autoencoder==None: x = autoencoder.encoded(data.info[data.labels==0])[plot_indices]
        else: x = data.values[data.labels==0][plot_indices]
        dt = 0.01
        t = torch.arange(data.times[0], data.times[-1], dt).type(torch.float32).to(device)
        num_steps = int( data.times[-1] / dt )
        point_trajectory = torch.zeros((num_steps+1, num_plot, x.shape[1])).type(torch.float32).to(device)
        point_trajectory[0] = x
        for i in range(num_steps):
            point_trajectory[i+1] = point_trajectory[i] + net.v(t[i], point_trajectory[i]) * dt
        point_trajectory = point_trajectory.cpu().detach().numpy()
        if not pca==None: 
            point_trajectory = pca.components_ @ np.expand_dims(point_trajectory, axis=-1)
            point_trajectory = np.squeeze(point_trajectory, axis=-1) 
        for i in range(num_plot):
            plt.plot(point_trajectory[:, i, dim1], point_trajectory[:, i, dim2], c='black', alpha=0.5)
    # other settings
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(title, fontsize=16, pad=0)  # 默认 pad=6
    plt.legend(loc='lower right')
    plt.axis('off')
    # add coordinate axis
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.06 * (xmax - xmin) # arrow starting point
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  # arrow length
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    # show
    plt.show()

def plot_dynamic_velocity(net, data, autoencoder=None, pca=None, dim1=0, dim2=1, num_plot=50, 
                 xlim=[0,1], ylim=[0,1], scale=1, s=2, ):
    device = next(net.parameters()).device
    plt.figure(figsize=(6,6))
    # plot data
    if not autoencoder==None: plot_data = autoencoder.encoded(data.info).cpu().detach().numpy()
    else: plot_data = data.values.cpu().detach().numpy()
    if not pca==None: 
        plot_data = pca.components_ @ np.expand_dims(plot_data, axis=-1)
        plot_data = np.squeeze(plot_data, axis=-1) 
    plt.scatter(plot_data[:, dim1], plot_data[:, dim2], c=data.labels.cpu().detach().numpy(), 
                marker='o', s=s, alpha=0.5, cmap='jet')
    # v
    for i in range(data.n_times):
        t = data.times[i]
        # plot_indices
        plot_indices = torch.randperm(data.mass[i])[:num_plot]
        # x
        if autoencoder==None: x = data.values[data.labels==t][plot_indices].cpu().detach().numpy()
        else: x = autoencoder.encoded(data.info[data.labels==t])[plot_indices].cpu().detach().numpy()
        # v
        v = net.v(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # PCA
        if not pca==None: 
            x = pca.components_ @ np.expand_dims(x, axis=-1)
            x = np.squeeze(x, axis=-1) 
            v = pca.components_ @ np.expand_dims(v, axis=-1)
            v = np.squeeze(v, axis=-1)
        # plot x
        plt.scatter(x[:, dim1], x[:, dim2], c=t.item()*np.ones(num_plot), 
                    marker='o', s=10*s, label=f'data at t = {t}', cmap='jet',
                    vmin=data.times[0], vmax=data.times[-1])
        # plot velocity
        plt.quiver(x[:,dim1], x[:,dim2], v[:,dim1], v[:,dim2], scale_units='xy', scale=scale, width=0.003)
    # other settings
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(f"velocity", fontsize=16, pad=0)  # 默认 pad=6
    plt.legend(loc='lower right')
    plt.axis('off')
    # 添加自定义坐标轴箭头（左下角）
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.06 * (xmax - xmin) # 设置箭头起点，略微内缩，避免紧贴边缘
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  # 可调节箭头长度
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    # show
    plt.show()

def plot_dynamic_growth(net, data, autoencoder=None, pca=None, dim1=0, dim2=1, 
                 xlim=[0,1], ylim=[0,1], s=0.5, vmin=-0.5, vmax=0.5, scale=1):
    device = next(net.parameters()).device
    plt.figure(figsize=(6.3,6))
    # v, g
    for i in range(data.n_times):
        t = data.times[i]
        # plot_indices
        plot_indices = torch.randperm(data.mass[i])# [:num_plot]
        # x
        if autoencoder==None: x = data.values[data.labels==t][plot_indices].cpu().detach().numpy()
        else: x = autoencoder.encoded(data.info[data.labels==t])[plot_indices].cpu().detach().numpy()
        # v
        v = net.v(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # g
        g = net.g(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # PCA
        if not pca==None: 
            x = pca.components_ @ np.expand_dims(x, axis=-1)
            x = np.squeeze(x, axis=-1) 
            v = pca.components_ @ np.expand_dims(v, axis=-1)
            v = np.squeeze(v, axis=-1)
            g = pca.components_ @ np.expand_dims(g, axis=-1)
            g = np.squeeze(g, axis=-1)
        # plot x
        sc = plt.scatter(x[:, dim1], x[:, dim2], c=g, 
                    marker='o', s=10*s, label=f'data at t = {t}', cmap='jet',
                    vmin=vmin, vmax=vmax)
        # plot velocity
        # plt.quiver(x[:,dim1], x[:,dim2], v[:,dim1], v[:,dim2], scale_units='xy', scale=scale, width=0.003)
    # other settings
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(f"growth", fontsize=16, pad=0)  # 默认 pad=6
    # plt.legend(loc='lower right')
    plt.axis('off')
    cbar = plt.colorbar(sc, shrink=0.5, aspect=20, pad=-0.05, fraction=0.03)
    cbar.outline.set_visible(False)
    cbar.set_label("growth", fontsize=12, labelpad=-20)
    cbar.set_ticks([vmin, vmax])
    # 添加自定义坐标轴箭头（左下角）
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.05 * (xmax - xmin) # 设置箭头起点，略微内缩，避免紧贴边缘
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  # 可调节箭头长度
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    # show
    plt.show()

def plot_data_latent(data, autoencoder=None, pca=None, dim1=0, dim2=1, xlim=[0,1], ylim=[0,1], s=2, ):
    plt.figure(figsize=(6,6))
    # v
    for i in range(data.n_times):
        t = data.times[i]
        # x
        if autoencoder==None: x = data.values[data.labels==t].cpu().detach().numpy()
        else: x = autoencoder.encoded(data.info[data.labels==t]).cpu().detach().numpy()
        # PCA
        if not pca==None: 
            x = pca.components_ @ np.expand_dims(x, axis=-1)
            x = np.squeeze(x, axis=-1) 
            v = pca.components_ @ np.expand_dims(v, axis=-1)
            v = np.squeeze(v, axis=-1)
        # plot x
        plt.scatter(x[:, dim1], x[:, dim2], c=t.item()*np.ones(data.mass[i].item()), 
                    marker='o', s=s, label=f'data at t = {t}', cmap='jet',
                    vmin=data.times[0], vmax=data.times[-1])
    # other settings
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(f"data in latent space", fontsize=16, pad=0)  # 默认 pad=6
    plt.legend(loc='lower right')
    plt.axis('off')
    # 添加自定义坐标轴箭头（左下角）
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.06 * (xmax - xmin) # 设置箭头起点，略微内缩，避免紧贴边缘
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  # 可调节箭头长度
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    # show
    plt.show()

def plot_dynamic_streamline(net, data, autoencoder=None, pca=None, dim1=0, dim2=1, num_plot=50, 
                 xlim=[0,1], ylim=[0,1], scale=1, s=2, ):
    device = data.device
    plt.figure(figsize=(6,6))
    # plot data
    if not autoencoder==None: plot_data = autoencoder.encoded(data.info).cpu().detach().numpy()
    else: plot_data = data.values.cpu().detach().numpy()
    if not pca==None: 
        plot_data = pca.components_ @ np.expand_dims(plot_data, axis=-1)
        plot_data = np.squeeze(plot_data, axis=-1) 
    plt.scatter(plot_data[:, dim1], plot_data[:, dim2], c=data.labels.cpu().detach().numpy(), 
                marker='o', s=s, alpha=0.5, cmap='jet')
    # v
    for i in range(data.n_times):
        t = data.times[i]
        # plot_indices
        plot_indices = torch.randperm(data.mass[i])[:num_plot]
        # x
        if autoencoder==None: x = data.values[data.labels==t][plot_indices].cpu().detach().numpy()
        else: x = autoencoder.encoded(data.info[data.labels==t])[plot_indices].cpu().detach().numpy()
        # v
        v = net.v(t, torch.tensor(x).type(torch.float32).to(device)).cpu().detach().numpy()
        # PCA
        if not pca==None: 
            x = pca.components_ @ np.expand_dims(x, axis=-1)
            x = np.squeeze(x, axis=-1) 
            v = pca.components_ @ np.expand_dims(v, axis=-1)
            v = np.squeeze(v, axis=-1)
        # plot x
        plt.scatter(x[:, dim1], x[:, dim2], c=t.item()*np.ones(num_plot), 
                    marker='o', s=10*s, label=f'data at t = {t}', cmap='jet',
                    vmin=data.times[0], vmax=data.times[-1])
        # plot velocity
        plt.quiver(x[:,dim1], x[:,dim2], v[:,dim1], v[:,dim2], scale_units='xy', scale=scale, width=0.003)
    # streamline
    if not pca==None:
        x = pca.components_ @ np.expand_dims(plot_data, axis=-1)
        x = np.squeeze(x, axis=-1)
    else:
        x = plot_data
    x = torch.tensor(x).type(torch.float32).to(device)
    dt = 0.01
    t = torch.arange(data.times[0], data.times[-1], dt).type(torch.float32).to(device)
    num_steps = int( data.times[-1] / dt )
    point_streamline = torch.zeros((num_steps+1, num_plot, x.shape[1])).type(torch.float32).to(device)
    indices = torch.randperm(data.mass[0].item())[:num_plot]
    point_streamline[0] = x[data.labels==0.][indices]
    for i in range(num_steps):
        point_streamline[i+1] = point_streamline[i] + net.v(t[i], point_streamline[i]) * dt
    point_streamline = point_streamline.cpu().detach().numpy()
    # plot streamline
    for i in range(num_plot):
        plt.plot(point_streamline[:, i, dim1], point_streamline[:, i, dim2], c='black', alpha=0.5)

    # other settings
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(f"velocity", fontsize=16, pad=0)  # 默认 pad=6
    plt.legend(loc='lower right')
    plt.axis('off')
    # 添加自定义坐标轴箭头（左下角）
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.06 * (xmax - xmin) # 设置箭头起点，略微内缩，避免紧贴边缘
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  # 可调节箭头长度
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    # show
    plt.show()

# --------------------
# animation
# --------------------

from matplotlib.animation import FuncAnimation

class AnimatedScatter2D:
    def __init__(self, data, net, autoencoder, mode='g', decoded=False, dim1=0, dim2=1, time_step=0.05, cmap='viridis', num_samples=500):
        self.t_max = data.times[-1]
        self.time_step = time_step
        self.net = net
        self.autoencoder = autoencoder
        self.device = device = data.device
        self.decoded = decoded
        self.dim1 = dim1
        self.dim2 = dim2
        w = torch.ones(data.mass[0]).type(torch.float32).to(device)
        if data.mass[0]>num_samples: indices = torch.multinomial(w, num_samples=num_samples, replacement=False)
        else: indices = torch.arange(data.mass[0])
        self.x = data.info[data.labels==0][indices]
        self.z = autoencoder.encoded(self.x)
        self.points = self.z
        if decoded: self.points = autoencoder.decoded(self.z)[:,1:]
        # aim
        t = torch.tensor(0.).type(torch.float32).to(device)
        self.mode = mode
        if mode == 'g':
            aim = self.net.g(t,self.z).reshape(-1)
            self.vmin = -0.6
            self.vmax = 0.6
            self.label = 'g'
            self.cmap = cmap
        # 创建图形
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.sc = self.ax.scatter(
            self.points[:,self.dim1].cpu().detach().numpy(), 
            self.points[:,self.dim2].cpu().detach().numpy(), 
            vmin=self.vmin, vmax=self.vmax,
            c=aim.cpu().detach().numpy(),
            cmap=self.cmap,
            )
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')
        self.ax.set_title(f'Time: {0.00:.2f}')
        self.fig.colorbar(self.sc, ax=self.ax, label=self.label)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        # 创建动图
        self.ani = FuncAnimation(self.fig, self.update, frames=int(self.t_max/self.time_step), interval=100)

    def update(self, frame): # time_step*frame -> time_step*(frame+1)
        device = self.device
        # t
        dt = torch.tensor(0.0001).type(torch.float32).to(device)
        t = torch.tensor(self.time_step*frame).type(torch.float32).to(device)
        # self.points
        iters = int(self.time_step/dt)
        for i in range(iters):
            v = self.net.v(t,self.z)
            self.z = self.z.clone() + v * dt
            t += dt
        self.points = self.z
        if self.decoded: self.points = self.autoencoder.decoded(self.z)[:,1:]
        # aim
        t = torch.tensor(self.time_step*(frame+1)).type(torch.float32).to(device)
        if self.mode == 'g':
            aim = self.net.g(t,self.z).reshape(-1)
        # 更新散点图
        self.ax.cla()
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_title(f'Time: {(self.time_step * (frame+1)):.2f}')
        self.sc = self.ax.scatter(
            self.points[:,self.dim1].cpu().detach().numpy(), 
            self.points[:,self.dim2].cpu().detach().numpy(), 
            vmin=self.vmin, vmax=self.vmax,
            c=aim.cpu().detach().numpy(),
            cmap=self.cmap,
            s=1,
            )
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')









