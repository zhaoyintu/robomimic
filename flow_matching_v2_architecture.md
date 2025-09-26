# Flow Matching V2 网络架构文档 (RTC-Inspired)

## 概述

Flow Matching V2是基于RTC (Real-Time Chunking)架构改进的Flow Matching实现。相比原版，V2采用了更先进的网络架构，包括MLPMixer模块、AdaLN时间调制和改进的输入处理方式，在保持robomimic框架兼容性的同时提供更好的性能。

## 架构对比

### V1 vs V2 关键差异

| 特性 | Flow Matching V1 | Flow Matching V2 (RTC-Inspired) |
|------|------------------|----------------------------------|
| **输入处理** | 拼接所有特征 | 观察复制到每个时间步 |
| **核心网络** | 简单MLP | MLPMixer + AdaLN |
| **时间集成** | 浅层拼接 | 深层AdaLN调制 |
| **参数量** | ~1.2M | ~2-3M |

## 整体架构

```
输入: 观察序列(obs) + 噪声动作序列(x_t) + 时间步(t)
  ↓
观察编码器 → 观察特征复制 → 时间步级拼接
  ↓
输入投影 → MLPMixer堆栈(带AdaLN) → 输出投影
  ↓
ODE求解器 → 最终动作序列
```

## 详细组件架构

### 1. 观察编码器 (Observation Encoder)

**架构**:
```
多模态观察 → 独立编码器 → 特征融合
├── RGB图像: ResNet18Conv + SpatialSoftmax → 视觉特征 
└── 低维状态: Identity → 状态特征
```

**代码位置**:
- **创建**: `robomimic/algo/flow_matching_v2.py:217-222`
```python
obs_encoder = ObsNets.ObservationGroupEncoder(
    observation_group_shapes=observation_group_shapes,
    encoder_kwargs=encoder_kwargs,
)
obs_dim = obs_encoder.output_shape()[0]
```

**处理流程**:
```
observation_horizon=2 时间步的观察:
obs[:, 0] → encoder → features_t0  
obs[:, 1] → encoder → features_t1
concat([features_t0, features_t1]) → obs_feats  # [B, obs_dim*2]
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:415-425`

### 2. 时间嵌入网络 (Time Embedding)

**RTC风格的可配置频率时间嵌入**:

**架构**:
```
时间步 t ∈ [0,1] → 可配置频率正弦编码 → MLP → 时间特征
```

**实现**:
```python
class TimeEmbedding(nn.Module):
    def __init__(self, embed_dim=256, min_period=4e-3, max_period=4.0):
        # 可配置的频率范围
        fraction = torch.linspace(0.0, 1.0, embed_dim // 2)
        period = min_period * (max_period / min_period) ** fraction
        
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
        )
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:55-88`

**关键改进**:
- **V1**: 固定频率 `log(10000) / (half_dim - 1)`
- **V2**: 可配置频率范围 `[4e-3, 4.0]`，更灵活的时间建模

### 3. MLPMixer块 (核心创新)

**架构**:
```
输入: [B, T, C] (批次, 时间步, 通道)
  ↓
Token Mixing (跨时间): 
  LayerNorm → Linear(T→T_hidden) → GELU → Linear(T_hidden→T)
  ↓
Channel Mixing (跨特征):
  LayerNorm → Linear(C→C_hidden) → GELU → Linear(C_hidden→C)
  ↓
AdaLN调制: scale, shift, gate = split(time_emb)
输出: [B, T, C]
```

**实现**:
```python
class MLPMixerBlock(nn.Module):
    def __init__(self, token_dim=16, token_hidden_dim=64, 
                 channel_dim=256, channel_hidden_dim=512):
        # Token Mixing: 混合时间维度
        self.token_mixer = nn.Sequential(
            nn.Linear(token_dim, token_hidden_dim),
            nn.GELU(),
            nn.Linear(token_hidden_dim, token_dim)
        )
        
        # Channel Mixing: 混合特征维度  
        self.channel_mixer = nn.Sequential(
            nn.Linear(channel_dim, channel_hidden_dim),
            nn.GELU(),
            nn.Linear(channel_hidden_dim, channel_dim)
        )
        
        # AdaLN参数
        self.adaln_1 = nn.Linear(channel_dim, 3 * channel_dim)
        self.adaln_2 = nn.Linear(channel_dim, 3 * channel_dim)
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:91-162`

**处理过程**:
1. **Token Mixing**: 学习时间步之间的依赖关系
2. **Channel Mixing**: 学习特征之间的交互
3. **AdaLN调制**: 深度时间条件注入

### 4. RTC风格输入处理

**关键创新: 观察复制到每个时间步**

**V1处理方式**:
```python
# 所有特征拼接成一个向量
actions_flat = x_t.view(bz, -1)           # [B, 112]
obs_flat = obs_feats.view(bz, -1)         # [B, 128]
time_emb = time_embedding(t)              # [B, 256]
features = torch.cat([actions_flat, obs_flat, time_emb], dim=-1)  # [B, 496]
```

**V2处理方式**:
```python
# 观察复制到每个时间步，然后与动作拼接
obs_repeated = einops.repeat(obs, "b e -> b t e", t=prediction_horizon)  # [B, T, obs_dim]
x = torch.cat([x_t, obs_repeated], dim=-1)  # [B, T, action_dim + obs_dim]
x = self.input_proj(x)                      # [B, T, channel_dim]
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:291-297`

**优势**:
- 保持时间维度结构
- 更好的时序建模
- 允许跨时间步注意力

### 5. 速度预测网络 (Velocity Network)

**架构**:
```
输入维度计算:
- 每个时间步: action_dim + obs_dim*observation_horizon
- 动作维度: 7
- 观察维度: 64 * 2 = 128
- 每时间步输入: 7 + 128 = 135

网络结构: 
[B, T, 135] → input_proj → [B, T, 256]
  ↓
4 × MLPMixerBlock(带AdaLN时间调制)
  ↓
final_norm + final_adaln → [B, T, 256]
  ↓
output_proj → [B, T, 7]
```

**代码位置**:
- **创建**: `robomimic/algo/flow_matching_v2.py:224-270`
- **前向传播**: `robomimic/algo/flow_matching_v2.py:274-316`

### 6. 网络整体结构

**ModuleDict组织**:
```python
self.nets = nn.ModuleDict({
    "policy": nn.ModuleDict({
        "obs_encoder": obs_encoder,           # 观察编码器
        "input_proj": input_proj,             # 输入投影层
        "mixer_layers": mixer_layers,         # MLPMixer堆栈
        "time_embedding": time_embedding,     # 时间嵌入
        "final_norm": final_norm,             # 最终归一化
        "final_adaln": final_adaln,           # 最终AdaLN
        "output_proj": output_proj,           # 输出投影
    })
})
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:260-270`

## 训练流程

### 1. 数据处理

**配置参数** (与V1相同):
```json
"seq_length": 16,           // DataLoader采样长度
"observation_horizon": 2,   // 观察历史长度  
"prediction_horizon": 16    // 动作预测长度
```

### 2. Flow Matching损失计算

**数学原理** (与V1相同):
```
线性插值: x_t = (1-t) * noise + t * action  
目标速度: u_t = action - noise
损失函数: L = ||v_θ(x_t, t, obs) - u_t||²
```

**V2特有的前向传播**:
```python
# RTC风格处理
obs_repeated = einops.repeat(obs_feats, "b e -> b t e", t=prediction_horizon)
x = torch.cat([x_t, obs_repeated], dim=-1)
x = self.nets["policy"]["input_proj"](x)

# MLPMixer层处理
for mixer_layer in self.nets["policy"]["mixer_layers"]:
    x = mixer_layer(x, time_emb)

# 最终AdaLN和输出
scale, shift = self.nets["policy"]["final_adaln"](time_emb).chunk(2, dim=-1)
x = self.nets["policy"]["final_norm"](x) * (1 + scale[:, None]) + shift[:, None]
pred_velocity = self.nets["policy"]["output_proj"](x)
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:383-437`

## 推理流程

### ODE求解器 (与V1相同)

**Euler积分方法**:
```python
dt = 1.0 / num_inference_steps
for step in range(num_inference_steps):
    t = step * dt
    velocity = self._forward_policy(obs_feats, x_t, t_tensor)
    x_t = x_t + dt * velocity
```

**代码位置**: `robomimic/algo/flow_matching_v2.py:538-587`

## 配置参数

### V2特有参数

| 参数 | 默认值 | 说明 | 配置位置 |
|------|--------|------|----------|
| `channel_dim` | 256 | MLPMixer通道维度 | `flow_matching_v2_config.py:42` |
| `channel_hidden_dim` | 512 | 通道混合隐藏维度 | `flow_matching_v2_config.py:43` |
| `token_hidden_dim` | 64 | Token混合隐藏维度 | `flow_matching_v2_config.py:44` |
| `num_layers` | 4 | MLPMixer层数 | `flow_matching_v2_config.py:45` |
| `time_min_period` | 4e-3 | 时间嵌入最小周期 | `flow_matching_v2_config.py:48` |
| `time_max_period` | 4.0 | 时间嵌入最大周期 | `flow_matching_v2_config.py:49` |

### 共享参数 (与V1相同)

| 参数 | 值 | 说明 |
|------|----|----|
| `observation_horizon` | 2 | 观察历史长度 |
| `action_horizon` | 8 | 动作执行窗口 |
| `prediction_horizon` | 16 | 动作预测长度 |
| `num_inference_steps` | 10 | ODE求解步数 |

## 关键文件总览

| 文件 | 主要内容 | 
|------|----------|
| `robomimic/algo/flow_matching_v2.py` | Flow Matching V2算法主实现 |
| `robomimic/config/flow_matching_v2_config.py` | V2配置类 |
| `robomimic/exps/templates/flow_matching_v2_transport.json` | V2配置模板 |
| `robomimic/models/obs_nets.py` | 观察编码器(共享) |

## 性能特点与优势

### 架构优势

1. **MLPMixer架构**:
   - Token Mixing: 学习时间步之间的长程依赖
   - Channel Mixing: 学习特征之间的复杂交互
   - 比简单MLP有更强的表达能力

2. **AdaLN深度调制**:
   - 时间信息深度集成到每一层
   - 更精确的时间条件建模
   - 类似于Diffusion Transformer的成功设计

3. **RTC风格输入处理**:
   - 保持时序结构完整性
   - 每个时间步独立处理但共享信息
   - 更适合序列建模任务

4. **可配置时间嵌入**:
   - 灵活的频率范围设置
   - 适应不同的时间尺度需求
   - 更好的泛化能力

### 预期改进

- **更好的时序建模**: MLPMixer的跨时间注意力
- **更精确的条件生成**: AdaLN深度调制
- **更强的表达能力**: 2-3倍参数量，更深的网络
- **保持快速推理**: 仍然使用高效的ODE求解

## 使用示例

```bash
# 使用Flow Matching V2训练
python robomimic/scripts/train.py \
    --algo flow_matching_v2 \
    --dataset /path/to/dataset.hdf5 \
    --config robomimic/exps/templates/flow_matching_v2_transport.json

# 或直接使用配置文件
python robomimic/scripts/train.py \
    --config robomimic/exps/templates/flow_matching_v2_transport.json
```

## 总结

Flow Matching V2通过引入RTC的先进架构设计，在保持原有Flow Matching数学框架的基础上，显著提升了网络的表达能力和时序建模能力。主要创新包括MLPMixer架构、AdaLN深度时间调制和改进的输入处理方式，这些改进预期将带来更好的控制性能和泛化能力。