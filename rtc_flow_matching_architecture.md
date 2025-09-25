# Real-Time Chunking Flow Matching 架构文档

## 概述

Real-Time Chunking (RTC) Flow Matching 是一个基于 JAX/Flax NNX 的高性能实现，专为实时机器人控制设计。它不仅实现了标准 Flow Matching，还创新性地提出了多种实时推理方法来解决动作分块的时序一致性问题。

## 整体架构

```
输入: 观察(obs) + 动作块(action_chunk) + 时间步(t)
  ↓
输入投影 → MLPMixer块 → 时间调制 → 输出投影 → 速度场(v_t)
  ↓
多种推理方法: Naive | Real-time | BID | Hard Masking
```

## 核心创新：实时分块推理

RTC 的关键创新在于解决 **推理延迟** 和 **动作一致性** 问题：

```
传统方法: [------生成新chunk------] → 执行全部动作
RTC方法:  [--执行旧chunk--][生成新chunk] → 部分执行旧动作 + 部分执行新动作
```

## 详细组件架构

### 1. 网络结构 (FlowPolicy)

**架构**:
```python
# real-time-chunking-kinetix/src/model.py:102-153
class FlowPolicy(nnx.Module):
    # 输入投影: 连接动作和观察
    self.in_proj = nnx.Linear(action_dim + obs_dim, config.channel_dim)
    
    # MLPMixer 堆叠
    self.mlp_stack = [MLPMixerBlock(...) for _ in range(config.num_layers)]
    
    # 时间嵌入处理
    self.time_mlp = nnx.Sequential(
        nnx.Linear(channel_dim, channel_dim), nnx.swish,
        nnx.Linear(channel_dim, channel_dim), nnx.swish,
    )
    
    # 输出处理
    self.final_adaln = nnx.Linear(channel_dim, 2*channel_dim) # AdaLN调制
    self.out_proj = nnx.Linear(channel_dim, action_dim)
```

**输入处理流程**:
```python
# 观察复制到每个时间步
obs = einops.repeat(obs, "b e -> b c e", c=action_chunk_size)  # [B, 8, obs_dim]
# 连接动作和观察  
x = jnp.concatenate([x_t, obs], axis=-1)  # [B, 8, action_dim + obs_dim]
x = self.in_proj(x)  # [B, 8, 256]
```

### 2. 时间嵌入系统

**正弦余弦位置编码**:
```python
def posemb_sincos(pos, embedding_dim, min_period=4e-3, max_period=4.0):
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = pos[:, None] * (1.0 / period * 2 * jnp.pi)
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:20-33`

**AdaLN调制**:
```python
time_emb = self.time_mlp(posemb_sincos(time, self.channel_dim))
scale, shift = jnp.split(self.final_adaln(time_emb)[:, None], 2, axis=-1)
x = self.final_norm(x) * (1 + scale) + shift
```

### 3. MLPMixer 块架构

**Token 和 Channel 混合**:
```python
class MLPMixerBlock(nnx.Module):
    # Token mixing (跨时间步交互)
    self.token_mix_in = nnx.Linear(token_dim, token_hidden_dim)
    self.token_mix_out = nnx.Linear(token_hidden_dim, token_dim)
    
    # Channel mixing (特征维度交互) 
    self.channel_mix_in = nnx.Linear(channel_dim, channel_hidden_dim)
    self.channel_mix_out = nnx.Linear(channel_hidden_dim, channel_dim)
    
    # AdaLN 时间调制
    self.adaln_1 = nnx.Linear(channel_dim, 3 * channel_dim)  # scale, shift, gate
    self.adaln_2 = nnx.Linear(channel_dim, 3 * channel_dim)
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:65-99`

## 推理方法对比

### 1. Naive 方法 (标准Flow Matching)

```python
# 标准 ODE 求解
def action(self, rng, obs, num_steps):
    dt = 1 / num_steps
    noise = jax.random.normal(rng, shape=(batch, action_chunk_size, action_dim))
    
    for step in range(num_steps):
        time = step * dt
        v_t = self(obs, x_t, time)
        x_t = x_t + dt * v_t  # Euler 积分
    
    return x_t
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:155-166`

### 2. Real-time 方法 (核心创新)

**引导修正推理**:
```python
def realtime_action(self, rng, obs, num_steps, prev_action_chunk, 
                   inference_delay, prefix_attention_horizon, 
                   prefix_attention_schedule, max_guidance_weight):
    
    def pinv_corrected_velocity(obs, x_t, y, t):
        # 计算标准速度
        x_1, vjp_fun, v_t = jax.vjp(denoiser, x_t, has_aux=True)
        
        # 计算prefix权重和误差
        weights = get_prefix_weights(inference_delay, prefix_attention_horizon, 
                                   action_chunk_size, prefix_attention_schedule)
        error = (y - x_1) * weights[:, None]
        
        # 反向传播修正
        pinv_correction = vjp_fun(error)[0]
        
        # 计算引导权重
        guidance_weight = jnp.minimum(c * inv_r2, max_guidance_weight)
        
        return v_t + guidance_weight * pinv_correction
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:214-254`

**Prefix权重策略**:
```python
def get_prefix_weights(start, end, total, schedule):
    # "linear": 线性衰减
    # "exp": 指数衰减  
    # "ones": 全部权重为1
    # "zeros": 硬掩码
    if schedule == "exp":
        w = w * jnp.expm1(w) / (jnp.e - 1)  # 指数调制
    return jnp.where(jnp.arange(total) >= end, 0, w)
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:39-62`

### 3. BID 方法 (Best of Initial Distribution)

**采样和排序策略**:
```python
def bid_action(self, rng, obs, num_steps, prev_action_chunk,
               inference_delay, prefix_attention_horizon, n_samples,
               bid_weak_policy=None, bid_k=None):
    
    # 生成多个候选动作序列
    strong_actions = self.action(rng, obs_repeated, num_steps)  # [n_samples, B, H, D]
    
    # 计算后向损失 (与previous chunk的一致性)
    def backward_loss(action_chunks):
        error = jnp.linalg.norm(action_chunks - prev_action_chunk, axis=-1)
        return jnp.sum(error * weights[None, None, :], axis=-1)
    
    loss = backward_loss(strong_actions)
    
    # 可选：添加前向损失 (与弱策略的对比)
    if bid_weak_policy is not None:
        weak_actions = bid_weak_policy.action(rng, obs_repeated, num_steps)
        forward_loss = compute_forward_loss(strong_actions, weak_actions)
        loss += forward_loss / n_samples
    
    # 选择最佳动作序列
    best_idxs = jnp.argmin(loss, axis=0)
    return select_best_actions(strong_actions, best_idxs)
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:168-212`

## 训练流程

### 1. 数据处理

**数据分布式加载**:
```python
# 跨多个levels分布式训练
mesh = jax.make_mesh((jax.local_device_count(),), ("level",))
sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("level"))

# 数据重组: (levels, steps, envs) → (levels, envs*steps)
data = jax.tree.map(lambda *x: einops.rearrange(jnp.stack(x), "l s e ... -> l (e s) ..."), *data)
```

**代码位置**: `real-time-chunking-kinetix/src/train_flow.py:75-107`

### 2. 损失计算

**标准Flow Matching损失**:
```python
def loss(self, rng, obs, action):
    time = jax.random.uniform(rng, (obs.shape[0],))  # t ~ U(0,1)
    noise = jax.random.normal(rng, shape=action.shape)
    
    # 线性插值
    x_t = (1 - time[:, None, None]) * noise + time[:, None, None] * action
    u_t = action - noise  # 目标速度
    
    # 预测速度
    pred = self(obs, x_t, time)
    
    return jnp.mean(jnp.square(pred - u_t))
```

**代码位置**: `real-time-chunking-kinetix/src/model.py:256-266`

**动作截断处理**:
```python
# 在episode结束后将动作设为0
done_chunks = data.done[batch_idxs[:, None] + jnp.arange(action_chunk_size)[None, :]]
done_idxs = jnp.where(jnp.any(done_chunks, axis=-1), 
                      jnp.argmax(done_chunks, axis=-1), 
                      action_chunk_size)
action_chunks = jnp.where(
    jnp.arange(action_chunk_size)[None, :, None] >= done_idxs[:, None, None],
    0.0, action_chunks
)
```

**代码位置**: `real-time-chunking-kinetix/src/train_flow.py:152-163`

### 3. 优化设置

```python
optimizer = nnx.Optimizer(
    policy,
    optax.chain(
        optax.clip_by_global_norm(config.grad_norm_clip),  # 梯度裁剪
        optax.adamw(
            optax.warmup_constant_schedule(0, config.learning_rate, config.lr_warmup_steps),
            weight_decay=config.weight_decay,
        ),
    ),
)
```

**代码位置**: `real-time-chunking-kinetix/src/train_flow.py:127-135`

## 评估系统

### 多方法对比评估

**评估方法**:
```python
# 1. Naive: 标准Flow Matching
# 2. Realtime: 使用prefix attention和guidance
# 3. BID: Best of Initial Distribution
# 4. Hard Masking: prefix_attention_schedule="zeros"

for inference_delay in [0, 1, 2, 3, 4]:
    for execute_horizon in range(max(1, inference_delay), 8 - inference_delay + 1):
        # 测试所有方法组合
```

**代码位置**: `real-time-chunking-kinetix/src/eval_flow.py:250-302`

### 动作执行策略

**时间对齐执行**:
```python
# 执行策略: 部分旧动作 + 部分新动作
action_chunk_to_execute = jnp.concatenate([
    action_chunk[:, :inference_delay],  # 旧chunk的前inference_delay步
    next_action_chunk[:, inference_delay:execute_horizon],  # 新chunk的后续步骤
], axis=1)

# 为下次迭代对齐时间参考
next_action_chunk = jnp.concatenate([
    next_action_chunk[:, execute_horizon:],
    jnp.zeros((obs.shape[0], execute_horizon, policy.action_dim)),
], axis=1)
```

**代码位置**: `real-time-chunking-kinetix/src/eval_flow.py:120-136`

## 配置参数

### 关键超参数

| 参数 | 默认值 | 说明 | 代码位置 |
|------|--------|------|----------|
| `channel_dim` | 256 | 网络隐藏维度 | `model.py:13` |
| `action_chunk_size` | 8 | 动作块大小 | `model.py:17` |
| `num_layers` | 4 | MLPMixer层数 | `model.py:16` |
| `batch_size` | 512 | 训练批次大小 | `train_flow.py:48` |
| `num_epochs` | 32 | 训练轮数 | `train_flow.py:49` |
| `learning_rate` | 3e-4 | 学习率 | `train_flow.py:54` |
| `num_flow_steps` | 5 | ODE求解步数 | `eval_flow.py:46` |

### Real-time方法参数

| 参数 | 默认值 | 说明 | 代码位置 |
|------|--------|------|----------|
| `prefix_attention_schedule` | "exp" | 权重衰减策略 | `eval_flow.py:31` |
| `max_guidance_weight` | 5.0 | 最大引导权重 | `eval_flow.py:32` |
| `inference_delay` | 0-4 | 推理延迟步数 | `eval_flow.py:48` |
| `execute_horizon` | 1-8 | 执行horizon | `eval_flow.py:49` |

### BID方法参数

| 参数 | 默认值 | 说明 | 代码位置 |
|------|--------|------|----------|
| `n_samples` | 16 | 候选样本数量 | `eval_flow.py:37` |
| `bid_k` | None | Top-k选择数量 | `eval_flow.py:38` |

## 技术特点

### JAX/Flax优势
- **JIT编译**: 所有核心函数都使用 `@jax.jit` 加速
- **向量化**: 大量使用 `@jax.vmap` 进行批处理
- **分布式**: 使用 `shard_map` 进行多设备并行
- **函数式**: 纯函数式编程，易于优化和调试

### 内存效率
- **Donate Arguments**: 使用 `donate_argnums` 减少内存拷贝
- **设备间分片**: 智能的数据分布策略
- **梯度累积**: 支持大批次训练

### 实时性能
- **低延迟推理**: 通过prefix attention减少重新计算
- **并行采样**: BID方法并行生成多个候选
- **动态权重**: 自适应的引导权重计算

## 关键文件总览

| 文件 | 主要内容 |
|------|----------|
| `src/model.py` | FlowPolicy网络架构和多种推理方法 |
| `src/train_flow.py` | 分布式训练流程和优化设置 |
| `src/eval_flow.py` | 多方法评估框架和性能对比 |
| `src/generate_data.py` | 专家数据生成和预处理 |
| `src/train_expert.py` | PPO专家策略训练 |

## 创新总结

RTC Flow Matching 的核心创新：

1. **实时分块执行**: 解决推理延迟和动作一致性问题
2. **多种推理策略**: Naive、Real-time、BID、Hard Masking 四种方法
3. **Prefix Attention**: 智能的时序注意力权重计算  
4. **引导修正**: 使用梯度引导确保动作连续性
5. **高性能实现**: JAX生态系统带来的极致性能优化

这个实现不仅提供了理论上的创新，更重要的是为实时机器人控制提供了实际可用的高性能解决方案。