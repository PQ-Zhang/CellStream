import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from matplotlib.lines import Line2D
import torch
import os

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
                    xlim=[0,1], ylim=[0,1], scale=1, s_pred=2, s_real=0.8, margin=0.02, max_attempts=100):
    device = data.device
    plt.figure(figsize=(6,6))
    title = 'real vs predicted data'
    
    real_points = {}
    
    for i in range(data.n_times):
        t = data.times[i]
        if autoencoder is None:
            real_points[i] = data.values[data.labels==t].cpu().detach().numpy()
        else:
            real_points[i] = autoencoder.encoded(data.info[data.labels==t]).cpu().detach().numpy()
        
        # PCA处理
        if pca is not None:
            real_points[i] = pca.components_ @ np.expand_dims(real_points[i], axis=-1)
            real_points[i] = np.squeeze(real_points[i], axis=-1)
    
    def is_within_cluster_bounds(point, real_points_time, time_idx, n_clusters=4):

        if len(real_points_time) < n_clusters:
            distances = np.linalg.norm(real_points_time - point, axis=1)
            return distances.min() < 0.1
        
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(real_points_time)
            
            # check if in the clusters
            for cluster_id in range(n_clusters):
                cluster_points = real_points_time[cluster_labels == cluster_id]
                if len(cluster_points) == 0:
                    continue
            
                x_min, x_max = cluster_points[:, dim1].min(), cluster_points[:, dim1].max()
                y_min, y_max = cluster_points[:, dim2].min(), cluster_points[:, dim2].max()
                
                if (x_min-margin <= point[dim1] <= x_max+margin) and (y_min-margin <= point[dim2] <= y_max+margin):
                    return True
            
            return False
        except Exception as e:
            distances = np.linalg.norm(real_points_time - point, axis=1)
            return distances.min() < 0.1
    
    valid_sequences = []
    attempt = 0
    
    while len(valid_sequences) < num_plot and attempt < max_attempts:
        attempt += 1
        
        # random select points from time=0
        initial_idx = torch.randint(0, data.mass[0], (1,)).item()
        if autoencoder is None:
            initial_point = data.values[data.labels==data.times[0]][initial_idx].clone()
        else:
            initial_point = autoencoder.encoded(data.info[data.labels==data.times[0]])[initial_idx].clone()
        
        pred_sequence = [initial_point]
        valid = True
        
        for i in range(1, data.n_times):
            # calculate the integral
            current_point = pred_sequence[-1].clone()
            t_start = data.times[i-1]
            t_end = data.times[i]
            dt = 0.01
            t_steps = torch.arange(t_start, t_end, dt).type(torch.float32).to(device)
            
            for t_step in t_steps:
                v = net.v(t_step, current_point.unsqueeze(0)).squeeze(0)
                current_point = current_point + v * dt
            
            # check if in the boundaries
            current_point_np = current_point.cpu().detach().numpy()
            if pca is not None:
                current_point_pca = pca.components_ @ np.expand_dims(current_point_np, axis=-1)
                current_point_pca = np.squeeze(current_point_pca, axis=-1)
                if not is_within_cluster_bounds(current_point_pca, real_points[i], i):
                    valid = False
                    break
            else:
                if not is_within_cluster_bounds(current_point_np, real_points[i], i):
                    valid = False
                    break
            
            pred_sequence.append(current_point)
        
        if valid:
            valid_sequences.append(pred_sequence)
    
    pred_points = {}
    for i in range(data.n_times):
        if len(valid_sequences) > 0:
            pred_points_raw = np.array([seq[i].cpu().detach().numpy() for seq in valid_sequences])
            if pca is not None:
                pred_points[i] = pca.components_ @ np.expand_dims(pred_points_raw, axis=-1)
                pred_points[i] = np.squeeze(pred_points[i], axis=-1)
            else:
                pred_points[i] = pred_points_raw
        else:
            pred_points[i] = np.array([]).reshape(0, 2)
    
    for i in range(data.n_times):
        t = data.times[i]
        
        if color_mode == 't':
            vmin = data.times[0].item()
            vmax = data.times[-1].item()
            color_val = t.item()
            if vmax > vmin:
                color = plt.cm.jet((color_val - vmin) / (vmax - vmin))
            else:
                color = plt.cm.jet(0.5)
        elif color_mode == 'g':
            vmin = -1
            vmax = 1
            real_g = net.g(t, torch.tensor(real_points[i]).type(torch.float32).to(device)).cpu().detach().numpy()
            if len(valid_sequences) > 0:
                pred_g = net.g(t, torch.stack([seq[i] for seq in valid_sequences])).cpu().detach().numpy()
            else:
                pred_g = np.array([])
        
        # plot observed points with hollow circles
        if color_mode == 't':
            plt.scatter(real_points[i][:, dim1], real_points[i][:, dim2], 
                       facecolors='none', edgecolors=color, s=s_real, alpha=1, linewidth=0.2)
        else:  # color_mode == 'g'
            plt.scatter(real_points[i][:, dim1], real_points[i][:, dim2], 
                       facecolors='none', edgecolors=plt.cm.jet((real_g.flatten() - vmin) / (vmax - vmin)), 
                       s=s_real, alpha=1, linewidth=0.2)
        
        # plot predicted points with solid circles
        if len(valid_sequences) > 0 and pred_points[i].shape[0] > 0:
            if color_mode == 't':
                colors = np.full(pred_points[i].shape[0], color_val)
                plt.scatter(pred_points[i][:, dim1], pred_points[i][:, dim2], 
                           c=colors, cmap='jet', vmin=vmin, vmax=vmax, s=s_pred, alpha=1)
            else:  # color_mode == 'g'
                plt.scatter(pred_points[i][:, dim1], pred_points[i][:, dim2], 
                           c=pred_g.flatten(), cmap='jet', vmin=vmin, vmax=vmax, s=s_pred, alpha=1)
        
        # plot velocity of predicted points
        if velocity and len(valid_sequences) > 0 and pred_points[i].shape[0] > 0:
            title = 'Velocity'
            pred_points_tensor = torch.stack([seq[i] for seq in valid_sequences])
            v = net.v(t, pred_points_tensor).cpu().detach().numpy()
            
            if pca is not None:
                v = pca.components_ @ np.expand_dims(v, axis=-1)
                v = np.squeeze(v, axis=-1)
            
            plt.quiver(pred_points[i][:, dim1], pred_points[i][:, dim2], 
                      v[:, dim1], v[:, dim2], 
                      scale_units='xy', scale=scale, width=0.003, alpha=0.7)
    
    # plot trajectory lines
    if trajectory and len(valid_sequences) > 0:
        title = 'Trajectory'
        for seq in valid_sequences:
            trajectory_points = np.array([point.cpu().detach().numpy() for point in seq])
            if pca is not None:
                trajectory_points = pca.components_ @ np.expand_dims(trajectory_points, axis=-1)
                trajectory_points = np.squeeze(trajectory_points, axis=-1)
            
            plt.plot(trajectory_points[:, dim1], trajectory_points[:, dim2], 
                    c='grey', alpha=0.8, linewidth=0.6)
    

    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(title, fontsize=16, pad=0)
    plt.axis('off')
    
    # set annotation style of legend
    def format_time_label(time_val):
        if time_val == int(time_val):
            return str(int(time_val))
        else:
            return str(time_val).rstrip('0').rstrip('.')
    if color_mode == 't':
        fig = plt.gcf()
        ax = plt.gca()
        pos = ax.get_position()
        
        vmin = data.times[0].item()
        vmax = data.times[-1].item() if len(data.times) > 1 else vmin + 1
        
        # initial location of legend
        legend_x = pos.x1 + 0.02  
        legend_start_y = pos.y1 - 0.2  
        
        # legend of observed
        fig.text(legend_x-0.04, legend_start_y, 'Observed', fontsize=8, ha='left')
        current_y = legend_start_y - 0.04
        
        for i, time_point in enumerate(data.times):
            time_val = time_point.item()
            
            if vmax > vmin:
                color = plt.cm.jet((time_val - vmin) / (vmax - vmin))
            else:
                color = plt.cm.jet(0.5)
            
            fig.add_artist(plt.Circle((legend_x + 0.01, current_y), 0.008, 
                                    facecolor='none', edgecolor=color, linewidth=1, 
                                    transform=fig.transFigure))
            
            time_label = format_time_label(time_val)
            fig.text(legend_x + 0.035, current_y, time_label, fontsize=8, ha='left', va='center')
            
            current_y -= 0.025
        
        # marginal between observed and predicted
        current_y -= 0.05
        
        # legend of predicted
        fig.text(legend_x-0.04, current_y, 'Predicted', fontsize=8, ha='left')
        current_y -= 0.04
        
        for i, time_point in enumerate(data.times):
            time_val = time_point.item()
            
            if vmax > vmin:
                color = plt.cm.jet((time_val - vmin) / (vmax - vmin))
            else:
                color = plt.cm.jet(0.5)
            
            fig.add_artist(plt.Circle((legend_x + 0.01, current_y), 0.008, 
                                    facecolor=color, edgecolor=color, linewidth=1,
                                    transform=fig.transFigure))
            
            time_label = format_time_label(time_val)
            fig.text(legend_x + 0.035, current_y, time_label, fontsize=8, ha='left', va='center')
            
            current_y -= 0.025
    
    else:
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none', 
                   markeredgecolor='black', markersize=8, label='Observed'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='black', 
                   markeredgecolor='black', markersize=8, label='Predicted')
        ]
        plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    
    # set axises
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.06 * (xmax - xmin)
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    
    if trajectory:
        file_type = "Trajectory"
    elif velocity:
        file_type = "Velocity"
    elif color_mode == 'g':
        file_type = "Growth"
    else:
        file_type = "Comparison"
    
    # save image
    save_dir = "./outcome/visualization"
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{data.name} {file_type}.png"
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"Figure saved as: {filepath}")
    
    #show image
    plt.show()
    print(f"Generated {len(valid_sequences)} valid prediction sequences out of {num_plot} requested (attempts: {attempt})")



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
                 xlim=[0,1], ylim=[0,1], s=0.5, scale=1):
    device = next(net.parameters()).device
    plt.figure(figsize=(6.3,6))
        
    # colarmapping
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#131423', '#FFEE6F']  
    custom_cmap = LinearSegmentedColormap.from_list('custom', colors)
    
    # let vmin and vmax depend on actual g
    all_g_values = []
    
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
        
        # get g 
        all_g_values.extend(g.flatten())
    
    # calculate vmin and vmax
    vmin = min(all_g_values)
    vmax = max(all_g_values)
    
    # visualize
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
                    marker='o', s=10*s, label=f'data at t = {t}', cmap=custom_cmap,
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
    cbar.set_ticklabels([f"{vmin:.2f}", f"{vmax:.2f}"])
    arrowprops = dict(arrowstyle='->', linewidth=2, color='black')
    xmin, xmax = xlim
    ymin, ymax = ylim
    base_x = xmin + 0.05 * (xmax - xmin)
    base_y = ymin + 0.06 * (ymax - ymin)
    arrow_len = 0.15 * (xmax - xmin)  
    plt.annotate('', xy=(base_x + arrow_len, base_y), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x + arrow_len + 0.01, base_y, f'latent dim {dim1+1}', fontsize=12, va='center', ha='left')
    plt.annotate('', xy=(base_x, base_y + arrow_len), xytext=(base_x, base_y), arrowprops=arrowprops)
    plt.text(base_x, base_y + arrow_len + 0.01, f'latent dim {dim2+1}', fontsize=12, va='bottom', ha='center', rotation=90)
    
    # save image
    save_dir = "./outcome/visualization"
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{data.name} growth.png"
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"Figure saved as: {filepath}")
    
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









