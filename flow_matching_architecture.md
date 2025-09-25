# Flow Matching 网络架构文档

## 概述

Flow Matching是robomimic中实现的连续标准化流算法，用于机器人控制任务。它学习从噪声到数据的连续流，比扩散模型提供更快的推理速度。

## 整体架构

```
输入: 观察序列(obs) + 噪声动作序列(x_t) + 时间步(t)
  ↓
观察编码器 → 速度预测网络 → 输出速度场(v_t)
  ↓
ODE求解器 → 最终动作序列
```

## 详细组件架构

### 1. 观察编码器 (Observation Encoder)

**架构**:
```
多模态观察 → 独立编码器 → 特征融合
├── RGB图像: ResNet18Conv + SpatialSoftmax → 视觉特征 
└── 低维状态: MLP → 状态特征
```

**代码位置**:
- **创建**: `robomimic/algo/flow_matching.py:91-96`
```python
obs_encoder = ObsNets.ObservationGroupEncoder(
    observation_group_shapes=observation_group_shapes,
    encoder_kwargs=encoder_kwargs,
)
```
- **配置**: `robomimic/exps/templates/flow_matching_transport.json:94-144`
- **实现**: `robomimic/models/obs_nets.py` (ObservationGroupEncoder类)

**处理流程**:
```
observation_horizon=2 时间步的观察:
obs[:, 0] → encoder → features_t0  
obs[:, 1] → encoder → features_t1
concat([features_t0, features_t1]) → obs_feats  # [B, obs_dim*2]
```

**代码位置**: `robomimic/algo/flow_matching.py:231-244`

### 2. 时间嵌入网络 (Time Embedding)

**架构**:
```
时间步 t ∈ [0,1] → 正弦位置编码 → MLP → 时间特征
```

**实现**:
```python
class TimeEmbedding(nn.Module):
    def __init__(self, embed_dim=256):
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
        )
```

**代码位置**: `robomimic/algo/flow_matching.py:19-41`

**处理过程**:
```
t ∈ [0,1] → sinusoidal_encoding(t) → mlp → time_emb  # [B, 256]
```

### 3. 速度预测网络 (Velocity Network)

**架构**:
```
输入维度计算:
- 动作序列: ac_dim × prediction_horizon (7 × 16 = 112)  
- 观察特征: obs_dim × observation_horizon (64 × 2 = 128)
- 时间嵌入: 256
- 总计: 112 + 128 + 256 = 496

网络结构: 496 → 512 → 512 → 512 → 112
```

**代码位置**:
- **创建**: `robomimic/algo/flow_matching.py:105-114`
```python
velocity_net = nn.Sequential(
    nn.Linear(input_dim, self.algo_config.actor_layer_dims[0]),  # 496→512
    nn.ReLU(),
    nn.Linear(512, 512), nn.ReLU(),
    nn.Linear(512, 512), nn.ReLU(), 
    nn.Linear(512, ac_dim * prediction_horizon)  # 512→112
)
```

**输入特征拼接**:
```python
features = torch.cat([actions_flat, obs_feats, time_emb], dim=-1)
```
**代码位置**: `robomimic/algo/flow_matching.py:255`

### 4. 网络整体结构

**ModuleDict组织**:
```python
self.nets = nn.ModuleDict({
    "policy": nn.ModuleDict({
        "obs_encoder": obs_encoder,      # 观察编码器
        "velocity_net": velocity_net,    # 速度预测网络  
        "time_embedding": time_embedding_net  # 时间嵌入
    })
})
```

**代码位置**: `robomimic/algo/flow_matching.py:120-126`

## 训练流程

### 1. 数据处理

**序列长度配置**:
```json
"seq_length": 16,           // DataLoader采样长度
"observation_horizon": 2,   // 观察历史长度  
"prediction_horizon": 16    // 动作预测长度
```

**代码位置**: `robomimic/exps/templates/flow_matching_transport.json:47,82-84`

**batch处理**:
```python
# 从16步序列中提取所需长度
input_batch["obs"] = {k: batch["obs"][k][:, :observation_horizon] for k in batch["obs"]}  # 前2步
input_batch["actions"] = batch["actions"][:, :prediction_horizon]  # 前16步
```

**代码位置**: `robomimic/algo/flow_matching.py:146,150`

### 2. Flow Matching损失计算

**数学原理**:
```
线性插值: x_t = (1-t) * noise + t * action  
目标速度: u_t = action - noise
损失函数: L = ||v_θ(x_t, t, obs) - u_t||²
```

**代码实现**:
```python
# 采样随机时间步和噪声
t = torch.rand(bz, device=self.device)  # [B]
noise = torch.randn_like(actions)       # [B, 16, 7]

# 线性插值  
t_expand = t.view(-1, 1, 1)
x_t = (1 - t_expand) * noise + t_expand * actions

# 目标速度
u_t = actions - noise

# 预测速度并计算损失
pred_velocity = self.nets["policy"]["velocity_net"](features)
flow_loss = F.mse_loss(pred_velocity, u_t)
```

**代码位置**: `robomimic/algo/flow_matching.py:210-264`

## 推理流程

### 1. 观察历史管理

**观察队列**:
```python
self.obs_queue = deque(maxlen=self.observation_horizon)  # 最大长度2

# 更新观察历史
self.obs_queue.append(current_obs)
```

**代码位置**: 
- **初始化**: `robomimic/algo/flow_matching.py:80`
- **更新**: `robomimic/algo/flow_matching.py:345`

### 2. ODE求解器

**Euler积分方法**:
```python
dt = 1.0 / num_inference_steps  # 步长

for step in range(num_inference_steps):
    t = step * dt
    velocity = velocity_net(x_t, obs_feats, time_emb(t))
    x_t = x_t + dt * velocity  # Euler步进
```

**代码位置**: `robomimic/algo/flow_matching.py:412-433`

### 3. 动作分块执行

**动作队列管理**:
```python
self.action_queue = deque(maxlen=self.action_horizon)  # 最大长度8

# 生成16步预测，取前8步执行  
action_chunk = self._solve_ode(obs_queue)  # [B, 16, 7]
for i in range(min(action_horizon, 16)):   # 取前8步
    self.action_queue.append(action_chunk[:, i])

# 每次返回队列中的下一个动作
return self.action_queue.popleft()  # [B, 7]
```

**代码位置**: `robomimic/algo/flow_matching.py:355-365`

## 配置参数

### 关键超参数

| 参数 | 值 | 说明 | 代码位置 |
|------|----|----|----------|
| `observation_horizon` | 2 | 观察历史长度 | `flow_matching_transport.json:82` |
| `action_horizon` | 8 | 动作执行窗口 | `flow_matching_transport.json:83` |
| `prediction_horizon` | 16 | 动作预测长度 | `flow_matching_transport.json:84` |
| `num_inference_steps` | 5 | ODE求解步数 | `flow_matching_transport.json:86` |
| `seq_length` | 16 | 数据采样长度 | `flow_matching_transport.json:47` |
| `batch_size` | 256 | 批次大小 | `flow_matching_transport.json:58` |

### 网络参数

| 组件 | 参数 | 代码位置 |
|------|------|----------|
| ResNet18 Backbone | `pretrained=false` | `flow_matching_transport.json:125` |
| SpatialSoftmax | `num_kp=32` | `flow_matching_transport.json:130` |
| 速度网络维度 | `[512, 512, 512]` | `flow_matching_transport.json:87-91` |
| 时间嵌入维度 | `256` | `flow_matching.py:117` |

## 数据增广

**当前配置**:
```json
"obs_randomizer_class": ["ColorRandomizer"],
"obs_randomizer_kwargs": [
    {
        "brightness_range": [0.8, 1.2],
        "contrast_range": [0.8, 1.2], 
        "saturation_range": [0.8, 1.2]
    }
]
```

**代码位置**: `robomimic/exps/templates/flow_matching_transport.json:136-143`

**实现位置**: `robomimic/models/obs_core.py` (ColorRandomizer类)

## 关键文件总览

| 文件 | 主要内容 | 
|------|----------|
| `robomimic/algo/flow_matching.py` | Flow Matching算法主实现 |
| `robomimic/exps/templates/flow_matching_transport.json` | 配置文件 |
| `robomimic/models/obs_nets.py` | 观察编码器实现 |
| `robomimic/models/obs_core.py` | 数据增广器实现 |
| `robomimic/utils/dataset.py` | 数据加载和序列处理 |

## 性能特点

- **训练**: 使用完整的16步预测进行监督学习
- **推理**: 5步ODE求解，比扩散模型(~100步)快20倍
- **动作平滑**: 8步动作分块减少重新预测频率
- **时间一致性**: 观察历史和动作队列确保平滑执行

这个架构在保持高质量动作生成的同时，实现了快速的实时推理性能。