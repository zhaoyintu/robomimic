# Flow Matching 数据增广选项

我已经为Flow Matching添加了数据增广支持！robomimic支持**组合使用多种数据增广**。

## 组合使用多种数据增广 🔥

**方法**: 使用**列表形式**配置多个增广器：

```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer"],
"obs_randomizer_kwargs": [
    {
        "crop_height": 76,
        "crop_width": 76, 
        "num_crops": 1,
        "pos_enc": false
    },
    {
        "brightness_range": [0.8, 1.2],
        "contrast_range": [0.8, 1.2],
        "saturation_range": [0.8, 1.2],
        "hue_range": [-0.1, 0.1]
    }
]
```

## 单个增广选项

### 1. 图像裁剪增广 (CropRandomizer) - 已启用

**当前配置** (已添加到 `flow_matching_transport.json`):
```json
"obs_randomizer_class": "CropRandomizer",
"obs_randomizer_kwargs": {
    "crop_height": 76,
    "crop_width": 76,
    "num_crops": 1,
    "pos_enc": false
}
```

**效果**: 从原始640x480图像中随机裁剪76x76的区域
**好处**: 提高视觉泛化能力，减少过拟合

### 2. 颜色增广 (ColorRandomizer) 

```json
"obs_randomizer_class": "ColorRandomizer", 
"obs_randomizer_kwargs": {
    "brightness_range": [0.8, 1.2],
    "contrast_range": [0.8, 1.2],
    "saturation_range": [0.8, 1.2],
    "hue_range": [-0.1, 0.1]
}
```

### 3. 噪声增广 (GaussianNoiseRandomizer)

```json
"obs_randomizer_class": "GaussianNoiseRandomizer",
"obs_randomizer_kwargs": {
    "noise_mean": 0.0,
    "noise_std": 0.01
}
```

## 数据增广组合原理

robomimic按以下顺序应用多个增广器：

1. **输入处理**: 依次调用每个randomizer的`forward_in()`方法
2. **网络编码**: 通过观察编码器网络
3. **输出处理**: 反向调用每个randomizer的`forward_out()`方法

**处理流程**:
```
原始图像 → CropRandomizer → ColorRandomizer → CNN编码 → ColorRandomizer输出 → CropRandomizer输出 → 特征
```

## 如何使用

### 方法1: 单个增广 (当前配置)
当前配置文件已经启用了CropRandomizer。

### 方法2: 组合增广 (推荐)
修改配置文件为列表形式，组合使用多种增广：

```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer"],
"obs_randomizer_kwargs": [
    {"crop_height": 76, "crop_width": 76, "num_crops": 1, "pos_enc": false},
    {"brightness_range": [0.9, 1.1], "contrast_range": [0.9, 1.1]}
]
```

### 方法3: 三重组合增广 (最强)
```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer", "GaussianNoiseRandomizer"],
"obs_randomizer_kwargs": [
    {"crop_height": 64, "crop_width": 64, "num_crops": 1},
    {"brightness_range": [0.8, 1.2]},
    {"noise_std": 0.01}
]
```

### 调试: 可视化增广效果

训练时可以在代码中设置：
```python
# 在 robomimic/models/obs_core.py 中设置
VISUALIZE_RANDOMIZER = True  # 可视化增广效果
```

这会显示原始图像和每个增广步骤的结果，帮助调试增广参数。

## 增广原理

robomimic的数据增广工作原理：

1. **训练时**: `randomizer.forward_in()` 对原始观察进行随机变换
2. **推理时**: `randomizer._forward_in_eval()` 使用确定性变换（如center crop）
3. **网络输出**: `randomizer.forward_out()` 处理编码器输出（如多crop平均）

## 建议设置

### **保守增广** (适合初次尝试)
```json
"obs_randomizer_class": "CropRandomizer",
"obs_randomizer_kwargs": {"crop_height": 76, "crop_width": 76, "num_crops": 1}
```

### **中等增广** (平衡性能和泛化) - 推荐
```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer"],
"obs_randomizer_kwargs": [
    {"crop_height": 64, "crop_width": 64, "num_crops": 1},
    {"brightness_range": [0.9, 1.1], "contrast_range": [0.9, 1.1]}
]
```

### **强增广** (最大泛化)
```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer", "GaussianNoiseRandomizer"],  
"obs_randomizer_kwargs": [
    {"crop_height": 64, "crop_width": 64, "num_crops": 2},
    {"brightness_range": [0.8, 1.2], "contrast_range": [0.8, 1.2], "saturation_range": [0.8, 1.2]},
    {"noise_std": 0.005}
]
```

## 快速启用组合增广

要将当前的单个CropRandomizer升级为组合增广，只需修改配置文件：

**当前** (单个增广):
```json
"obs_randomizer_class": "CropRandomizer"
"obs_randomizer_kwargs": {...}
```

**升级后** (组合增广):
```json
"obs_randomizer_class": ["CropRandomizer", "ColorRandomizer"]
"obs_randomizer_kwargs": [{...}, {...}]
```

数据增广现在已经集成到Flow Matching中，支持强大的组合增广能力！