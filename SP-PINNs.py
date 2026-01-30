import torch
import torch.nn as nn
import torch.fft
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from sklearn.metrics import r2_score
import time
import os
import math

OMEGA_E = 1


class DM_MLP(nn.Module):

    def __init__(self, in_dim=8, hidden_dims=[16, 32, 16], out_dim=2, use_attention=True):
        super().__init__()
        self.use_attention = use_attention

        h0, h1, h2 = hidden_dims

        # 浅层残差块 (低频)
        self.shallow_block = nn.Sequential(
            nn.Linear(in_dim, h0),
            nn.Tanh(),
            nn.Linear(h0, h0),
            nn.Tanh()
        )
        self.shallow_skip = nn.Linear(in_dim, h0)
        self.shallow_out = nn.Linear(h0, out_dim)

        # 中层残差块 (中频)
        self.mid_block = nn.Sequential(
            nn.Linear(h0, h1), nn.Tanh(),
            nn.Linear(h1, h1), nn.Tanh()
        )
        self.mid_skip = nn.Linear(h0, h1)
        self.mid_out = nn.Linear(h1, out_dim)

        # 深层残差块 (高频)
        self.deep_block = nn.Sequential(
            nn.Linear(h1, h2), nn.Tanh(),
            nn.Linear(h2, h2), nn.Tanh(),
            nn.Linear(h2, h2), nn.Tanh()
        )
        self.deep_skip = nn.Linear(h1, h2)
        self.deep_out = nn.Linear(h2, out_dim)

        # 动态注意力机制
        if use_attention:
            input_attention_dim = 3 * out_dim + in_dim
            self.attention_net = nn.Sequential(
                nn.Linear(input_attention_dim, 16),
                nn.Tanh(),
                nn.Linear(16, 3),  # 输出3个权重
                nn.Softmax(dim=-1)
            )

    def forward(self, X):
        # 1. 各深度模块处理
        # 浅层
        h_shallow_res = self.shallow_block(X)
        h_shallow_skip = self.shallow_skip(X)
        h_shallow = h_shallow_res + h_shallow_skip
        shallow_pred = self.shallow_out(h_shallow)  # [B, 2]

        # 中层
        h_mid_res = self.mid_block(h_shallow)
        h_mid_skip = self.mid_skip(h_shallow)
        h_mid = h_mid_res + h_mid_skip
        mid_pred = self.mid_out(h_mid)  # [B, 2]

        # 深层
        h_deep_res = self.deep_block(h_mid)
        h_deep_skip = self.deep_skip(h_mid)
        h_deep = h_deep_res + h_deep_skip
        deep_pred = self.deep_out(h_deep)  # [B, 2]

        # 2. 注意力融合
        if self.use_attention:
            features = torch.cat([shallow_pred, mid_pred, deep_pred, X], dim=-1)
            attention_weights = self.attention_net(features).unsqueeze(-1)  # [B, 3, 1]

            all_preds = torch.stack([shallow_pred, mid_pred, deep_pred], dim=1)  # [B, 3, 2]

            final_pred = torch.sum(attention_weights * all_preds, dim=1)  # [B, 2]
        else:
            final_pred = (shallow_pred + mid_pred + deep_pred) / 3.0

        return final_pred


class SpectralEnergyConstraint(nn.Module):

    def __init__(self, n_modes=16, n_bands=4, operator_order=2):

        super().__init__()
        self.n_modes = n_modes
        self.n_bands = n_bands
        self.operator_order = operator_order

        # 初始化：预计算特征值 lambda_n 和 固定的谱变换矩阵
        self._init_physical_priors()

    def _init_physical_priors(self):
        # 1. 定义频率向量 (归一化频率 k)
        # 避免频率为0导致特征值为0（如果需要包含常数项，可单独处理，这里设一个极小值）
        k = torch.linspace(1, self.n_modes, self.n_modes).float()

        # 2. 计算特征值 lambda_n
        # 论文指出 lambda_n 对应微分算子特征值。
        # 对于二阶椭圆/抛物型方程 (Navier-Stokes/Diffusion)，lambda_n 正比于 k^2
        eigenvalues = k.pow(self.operator_order)
        self.register_buffer('eigenvalues', eigenvalues)

        # 3. 初始化固定正交基矩阵 (DCT-II 矩阵作为谱变换基的近似)
        # 论文 Eq. (5) 要求投影到特征基 Phi_n
        # 这里构建一个固定的 DCT 矩阵来代替原来的 nn.Linear
        # 形状: [n_modes, in_features] (注意：in_features 需要在 forward 中动态适配或预设)
        # 为了通用性，我们暂存一个生成函数，或者在第一次 forward 时生成并注册 buffer
        self.spectral_matrix = None

    def _get_spectral_matrix(self, in_features, device):
        if self.spectral_matrix is None or self.spectral_matrix.shape[1] != in_features:
            # 构建 DCT 矩阵 (Type II)
            # M[k, n] = cos(pi/N * (n + 0.5) * k)
            n_idx = torch.arange(in_features, device=device).float().unsqueeze(0)  # [1, L]
            k_idx = torch.arange(self.n_modes, device=device).float().unsqueeze(1)  # [K, 1]

            basis = torch.cos((math.pi / in_features) * (n_idx + 0.5) * k_idx)

            # 正交归一化
            # k=0 时系数为 1/sqrt(L), k>0 时为 sqrt(2/L)
            norm_factor = torch.ones(self.n_modes, 1, device=device) * math.sqrt(2 / in_features)
            norm_factor[0, 0] = math.sqrt(1 / in_features)

            self.spectral_matrix = basis * norm_factor

        return self.spectral_matrix

    def compute_ref_energy_from_data(self, y_train, x_train=None):
        """
        从训练数据计算参考能量分布 E_ref (Data-Driven)
        """
        device = y_train.device

        # 构造物理场表示 (与 forward 保持一致)
        if x_train is not None:
            combined = torch.cat([y_train, x_train], dim=1)
        else:
            combined = y_train

        # 1. 投影到谱空间
        in_features = combined.shape[1]
        basis = self._get_spectral_matrix(in_features, device)
        # [B, n_modes] = [B, in_feat] @ [n_modes, in_feat].T
        coeffs = F.linear(combined, basis)

        # 2. 计算变分能量 (包含 lambda_n)
        # Eq. (6): 1/2 * sum(lambda_n * c_n^2)
        energy_raw = self.eigenvalues * (coeffs ** 2)

        # 3. 平均化所有样本的能量分布
        mean_energy = torch.mean(energy_raw, dim=0)  # [n_modes]

        # 4. 分组到频带
        ref_energy_bands = self._group_into_bands(mean_energy.unsqueeze(0)).squeeze(0)

        # 归一化 (概率分布形式)
        ref_energy_bands = ref_energy_bands / (ref_energy_bands.sum() + 1e-8)

        # 注册为 buffer
        self.register_buffer('ref_energy_bands', ref_energy_bands)
        print("Ref energy initialized from data:", ref_energy_bands.cpu().numpy())

    def _group_into_bands(self, energy_spectrum):
        B = energy_spectrum.shape[0]
        band_size = self.n_modes // self.n_bands
        band_energies = []

        for i in range(self.n_bands):
            start_idx = i * band_size
            end_idx = (i + 1) * band_size if i < self.n_bands - 1 else self.n_modes
            # 在频带内求和 Eq. (7)
            band_sum = torch.sum(energy_spectrum[:, start_idx:end_idx], dim=1, keepdim=True)
            band_energies.append(band_sum)

        return torch.cat(band_energies, dim=1)  # [B, n_bands]

    def forward(self, predictions, inputs):
        # 1. 构造待分析的场向量
        combined = torch.cat([predictions, inputs], dim=1)

        # 2. 谱投影
        basis = self._get_spectral_matrix(combined.shape[1], combined.device)
        spectral_coeffs = F.linear(combined, basis)  # [B, N]

        # 3. 计算变分能量 (Eq. 6)
        # 关键修改：乘以特征值 lambda_n
        # 这使得高频分量受到更强的惩罚 (Derivative Stiffness mitigation)
        energy_spectrum = self.eigenvalues * (spectral_coeffs ** 2)

        # 4. 频带聚合 (Eq. 7)
        pred_energy_bands = self._group_into_bands(energy_spectrum)

        # 归一化 (为了与 ref_energy 分布对比)
        total_energy = torch.sum(pred_energy_bands, dim=1, keepdim=True) + 1e-8
        pred_energy_norm = pred_energy_bands / total_energy

        # 5. 计算损失 (Eq. 8)
        if not hasattr(self, 'ref_energy_bands'):
            # 如果未初始化，使用默认衰减 (不推荐，应调用 compute_ref_energy_from_data)
            raise RuntimeError("Please call compute_ref_energy_from_data() before training.")

        ref_energy = self.ref_energy_bands.view(1, -1).expand(pred_energy_norm.shape[0], -1)

        energy_loss = F.mse_loss(pred_energy_norm, ref_energy)

        return energy_loss

class MAML_Trainer:

    def __init__(self, model, inner_lr=0.01, outer_lr=0.001):
        self.model = model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.meta_optimizer = torch.optim.Adam(model.parameters(), lr=outer_lr)

    def meta_train_step(self, support_sets, query_sets, energy_constraint, data_loss_fn):
        """单步元训练"""
        total_meta_loss = 0

        for (x_support, y_support), (x_query, y_query) in zip(support_sets, query_sets):
            # 1. 内循环：任务适应
            fast_weights = {}
            original_params = {}

            for name, param in self.model.named_parameters():
                original_params[name] = param.data.clone()
                fast_weights[name] = param.data.clone()

            for name, param in self.model.named_parameters():
                param.data = fast_weights[name]

            pred_support = self.model(x_support)
            data_loss = data_loss_fn(pred_support, y_support)
            energy_loss = energy_constraint(pred_support, x_support)
            task_loss = data_loss + OMEGA_E * energy_loss

            grads = torch.autograd.grad(task_loss, self.model.parameters(), create_graph=True)

            for (name, param), grad in zip(self.model.named_parameters(), grads):
                fast_weights[name] = param.data - self.inner_lr * grad

            for name, param in self.model.named_parameters():
                param.data = fast_weights[name]

            pred_query = self.model(x_query)
            meta_data_loss = data_loss_fn(pred_query, y_query)
            meta_energy_loss = energy_constraint(pred_query, x_query)
            meta_loss = meta_data_loss + OMEGA_E * meta_energy_loss

            total_meta_loss += meta_loss

            for name, param in self.model.named_parameters():
                param.data = original_params[name]

        # 3. 更新元参数
        self.meta_optimizer.zero_grad()
        total_meta_loss.backward()
        self.meta_optimizer.step()

        return total_meta_loss.item()

def train_dm_pinns(model, x_train, y_train, x_test, y_test, num_epochs, lr, batch_size,
                   use_maml=True, n_tasks=4):

    energy_constraint = SpectralEnergyConstraint(n_modes=16, n_bands=4, operator_order=2)

    device = next(model.parameters()).device
    if x_train.device != device:
        x_train = x_train.to(device)
        y_train = y_train.to(device)
        x_test = x_test.to(device)
        y_test = y_test.to(device)
    energy_constraint.to(device)

    print("Computing reference spectral energy from training data...")
    energy_constraint.compute_ref_energy_from_data(y_train, x_train)

    # 3. 初始化工具
    data_loss_fn = nn.MSELoss()
    train_losses = []
    test_losses = []
    start_time = time.time()

    # Stage 1: MAML 预训练
    if use_maml and len(x_train) >= n_tasks * 4:
        print(f"\n=== Stage 1: MAML Pre-training ({n_tasks} tasks) ===")

        support_sets = []
        query_sets = []

        split_idx = len(x_train) // 2

        # --- 构造任务 1 & 2: 基于 y1 (Pressure Drop) ---
        # 排序
        idx_sort_y1 = torch.argsort(y_train[:, 0])
        x_y1, y_y1 = x_train[idx_sort_y1], y_train[idx_sort_y1]

        # Task 1: 低压降区域 (Low Pressure Drop)
        t1_x, t1_y = x_y1[:split_idx], y_y1[:split_idx]
        # 任务内部随机打乱划分 Support/Query
        idx1 = torch.randperm(len(t1_x))
        mid1 = len(idx1) // 2
        support_sets.append((t1_x[idx1[:mid1]], t1_y[idx1[:mid1]]))
        query_sets.append((t1_x[idx1[mid1:]], t1_y[idx1[mid1:]]))

        # Task 2: 高压降区域 (High Pressure Drop)
        t2_x, t2_y = x_y1[split_idx:], y_y1[split_idx:]
        idx2 = torch.randperm(len(t2_x))
        mid2 = len(idx2) // 2
        support_sets.append((t2_x[idx2[:mid2]], t2_y[idx2[:mid2]]))
        query_sets.append((t2_x[idx2[mid2:]], t2_y[idx2[mid2:]]))

        # --- 构造任务 3 & 4: 基于 y2 (Mass Transfer) ---
        # 排序
        idx_sort_y2 = torch.argsort(y_train[:, 1])
        x_y2, y_y2 = x_train[idx_sort_y2], y_train[idx_sort_y2]

        # Task 3: 低传质区域 (Low Mass Transfer)
        t3_x, t3_y = x_y2[:split_idx], y_y2[:split_idx]
        idx3 = torch.randperm(len(t3_x))
        mid3 = len(idx3) // 2
        support_sets.append((t3_x[idx3[:mid3]], t3_y[idx3[:mid3]]))
        query_sets.append((t3_x[idx3[mid3:]], t3_y[idx3[mid3:]]))

        # Task 4: 高传质区域 (High Mass Transfer)
        t4_x, t4_y = x_y2[split_idx:], y_y2[split_idx:]
        idx4 = torch.randperm(len(t4_x))
        mid4 = len(idx4) // 2
        support_sets.append((t4_x[idx4[:mid4]], t4_y[idx4[:mid4]]))
        query_sets.append((t4_x[idx4[mid4:]], t4_y[idx4[mid4:]]))

        # MAML 训练循环
        maml_epochs = min(500, num_epochs // 2)
        ft_epochs = num_epochs - maml_epochs
        maml_trainer = MAML_Trainer(model, inner_lr=lr, outer_lr=lr)

        for epoch in range(maml_epochs):
            meta_loss = maml_trainer.meta_train_step(support_sets, query_sets,
                                                     energy_constraint, data_loss_fn)
            train_losses.append(meta_loss)

            if (epoch + 1) % 50 == 0:
                model.eval()
                with torch.no_grad():
                    test_pred = model(x_test)
                    test_loss = data_loss_fn(test_pred, y_test)
                    test_losses.append(test_loss.item())
                print(
                    f'MAML Epoch {epoch + 1}/{maml_epochs}, Meta Loss: {meta_loss:.6f}, Test Loss: {test_loss.item():.6f}')

        print("=== MAML Pre-training Finished ===")
    else:
        print("Skipping MAML (not enough data or disabled)")
        ft_epochs = num_epochs

    # Stage 2: 标准微调 (Standard Fine-tuning)
    print(f"\n=== Stage 2: Standard Training ({ft_epochs} epochs) ===")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ft_epochs)

    for epoch in range(ft_epochs):
        model.train()
        epoch_loss = 0

        shuffle_idx = torch.randperm(len(x_train), device=device)
        x_shuffled = x_train[shuffle_idx]
        y_shuffled = y_train[shuffle_idx]

        num_batches = max(1, len(x_train) // batch_size)

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(x_train))

            x_batch = x_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]

            # 前向传播
            pred = model(x_batch)

            # 计算损失 (Data + Energy)
            data_loss = data_loss_fn(pred, y_batch)
            energy_loss = energy_constraint(pred, x_batch)  # 软约束

            # 加权求和
            total_loss = 1000 * data_loss + OMEGA_E * energy_loss

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()

        scheduler.step()

        # 记录与打印
        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)

        if (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                test_pred = model(x_test)
                test_loss = data_loss_fn(test_pred, y_test)
                test_losses.append(test_loss.item())

            # 这里的 epoch 是相对 ft_epochs 的，打印时最好加上累积
            current_total_epoch = (num_epochs - ft_epochs) + epoch + 1
            print(
                f'Epoch {current_total_epoch}/{num_epochs}, Train Loss: {avg_train_loss:.6f}, Test Loss: {test_loss.item():.6f}')

    end_time = time.time()
    print(f"\nTraining completed in {(end_time - start_time):.2f} seconds")

    return train_losses, test_losses

# ==================== 数据加载和预处理 ====================
print("Loading and preprocessing data...")

file_path = r"C:\Users\Admin\Desktop\Depth-Modulated Physics-Informed Networks for Efficient Sparse-Data Fluid Transport Modeling in Industrial Systems\data.csv"
try:
    if os.path.exists(file_path):
        data = np.loadtxt(file_path, delimiter=',', dtype='float')
        print(f"Loaded data from {file_path}. Shape: {data.shape}")
    else:
        raise FileNotFoundError
except FileNotFoundError:
    print(f"Warning: {file_path} not found.")


# 分离输入输出
X_data = data[:, :8]
Y_data = data[:, 8:10]

# 归一化
scaler_x = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_x.fit_transform(X_data)
Y_scaled = scaler_y.fit_transform(Y_data)

# 划分训练测试集
N_total = len(data)
N_train = min(800, N_total)  # 小样本训练

x_train_raw = X_scaled[:N_train]
y_train_raw = Y_scaled[:N_train]

x_test_raw = X_scaled[N_train:]
y_test_raw = Y_scaled[N_train:]

# 检查数据
if len(x_train_raw) == 0 or len(x_test_raw) == 0:
    print("Error: Empty training or testing set. Adjusting split...")
    N_test = max(10, N_total // 5)
    x_train_raw = X_scaled[N_test:]
    y_train_raw = Y_scaled[N_test:]
    x_test_raw = X_scaled[:N_test]
    y_test_raw = Y_scaled[:N_test]
    N_train = len(x_train_raw)

print(f"Training samples: {N_train}, Test samples: {len(x_test_raw)}")

# 转换为张量
x_train = torch.tensor(x_train_raw, dtype=torch.float32)
y_train = torch.tensor(y_train_raw, dtype=torch.float32)
x_test = torch.tensor(x_test_raw, dtype=torch.float32)
y_test = torch.tensor(y_test_raw, dtype=torch.float32)

# ==================== 训练配置 ====================
num_epochs = 2000
lr = 0.001
batch_size = N_train
USE_MAML = True

print("\nInitializing DM-PINNs model...")
model = DM_MLP(in_dim=8, hidden_dims=[32, 64, 32], out_dim=2, use_attention=True)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

print("\nStarting training...")
train_losses, test_losses = train_dm_pinns(
    model, x_train, y_train, x_test, y_test,
    num_epochs, lr, batch_size, use_maml=USE_MAML, n_tasks=4
)

plt.figure(figsize=(15, 5))

# 1. 训练进度
plt.subplot(131)
plt.plot(train_losses, 'b-', label='Train Loss', alpha=0.8)
plt.plot(test_losses, 'r-', label='Test Loss', alpha=0.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training Progress')
plt.grid(True, alpha=0.3)

# 2. 预测结果 (y1)
model.eval()
with torch.no_grad():
    test_pred = model(x_test)

    pred_y1 = test_pred[:, 0].numpy()
    true_y1 = y_test[:, 0].numpy()

    pred_y2 = test_pred[:, 1].numpy()
    true_y2 = y_test[:, 1].numpy()

# y1 预测对比
plt.subplot(132)
plt.scatter(true_y1, pred_y1, alpha=0.6, s=20)
min_val = min(true_y1.min(), pred_y1.min())
max_val = max(true_y1.max(), pred_y1.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xlabel('True y1 (Pressure Drop)')
plt.ylabel('Predicted y1')
plt.title(f'Prediction vs True (y1)\nR² = {r2_score(true_y1, pred_y1):.4f}')
plt.grid(True, alpha=0.3)

# y2 预测对比
plt.subplot(133)
plt.scatter(true_y2, pred_y2, alpha=0.6, s=20)
min_val = min(true_y2.min(), pred_y2.min())
max_val = max(true_y2.max(), pred_y2.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xlabel('True y2 (Mass Transfer Coeff.)')
plt.ylabel('Predicted y2')
plt.title(f'Prediction vs True (y2)\nR² = {r2_score(true_y2, pred_y2):.4f}')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 性能评估
r2_y1 = r2_score(true_y1, pred_y1)
r2_y2 = r2_score(true_y2, pred_y2)
mse_y1 = np.mean((true_y1 - pred_y1) ** 2)
mse_y2 = np.mean((true_y2 - pred_y2) ** 2)

print("\n" + "=" * 50)
print("FINAL PERFORMANCE METRICS")
print("=" * 50)
print(f"Test set R² (y1 - Pressure Drop): {r2_y1:.4f}")
print(f"Test set R² (y2 - Mass Transfer Coeff.): {r2_y2:.4f}")
print(f"Average R²: {(r2_y1 + r2_y2) / 2:.4f}")
print(f"\nMSE (y1): {mse_y1:.6f}")
print(f"MSE (y2): {mse_y2:.6f}")
print(f"Final training loss: {train_losses[-1]:.6f}")
print(f"Final test loss: {test_losses[-1]:.6f}")

if model.use_attention:
    print("\nAttention mechanism is enabled.")
