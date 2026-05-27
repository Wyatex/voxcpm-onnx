# VoxCPM 项目结构分析

> VoxCPM: Tokenizer-Free TTS for Context-Aware Speech Generation and True-to-Life Voice Cloning
> 开源地址: https://github.com/OpenBMB/VoxCPM

---

## 1. 项目概览

VoxCPM 是一个**无分词器（Tokenizer-Free）**的端到端语音合成（TTS）系统，由 OpenBMB 团队开发。它基于扩散 Transformer（DiT）架构，支持零样本语音合成、声音克隆、音色设计等多种语音生成模式。

当前主版本为 **VoxCPM2**，在架构上引入残差声学语言模型、参考音频隔离前缀等增强设计。

---

## 2. 顶层目录结构

```
VoxCPM/
├── src/voxcpm/          # 核心源码包
├── conf/                # 微调配置文件 (YAML)
├── scripts/             # 训练/推理脚本
├── tests/               # 单元测试
├── assets/              # 静态资源（图片）
├── examples/            # 示例数据
├── app.py               # Gradio Web Demo
├── app_old.py           # 旧版 Web Demo
├── lora_ft_webui.py     # LoRA 微调 WebUI
├── pyproject.toml       # 项目元数据与依赖
├── uv.lock              # 依赖锁定文件
└── README*.md           # 文档
```

---

## 3. 核心包 `src/voxcpm/` 详细结构

```
src/voxcpm/
├── __init__.py              # 导出 VoxCPM 类
├── core.py                  # 核心 API 封装类 VoxCPM
├── cli.py                   # 命令行入口 (argparse)
│
├── model/                   # 模型定义层
│   ├── __init__.py          # 导出 VoxCPMModel, VoxCPM2Model
│   ├── voxcpm.py            # VoxCPM v1 完整模型 (1005行)
│   ├── voxcpm2.py           # VoxCPM2 完整模型 (1256行)
│   └── utils.py             # 工具函数：设备选择、dtype、分词器包装
│
├── modules/                 # 神经网络模块层
│   ├── __init__.py
│   ├── audiovae/            # 音频 VAE（编解码器）
│   │   ├── audio_vae.py     # VoxCPM v1 AudioVAE
│   │   └── audio_vae_v2.py  # VoxCPM2 AudioVAE V2（支持流式解码）
│   ├── locdit/              # 局部扩散 Transformer
│   │   ├── local_dit.py     # VoxCPM v1 DiT
│   │   ├── local_dit_v2.py  # VoxCPM2 DiT v2
│   │   └── unified_cfm.py   # 条件流匹配 (Conditional Flow Matching) 框架
│   ├── locenc/              # 局部编码器
│   │   └── local_encoder.py # VoxCPMLocEnc
│   ├── minicpm4/            # MiniCPM4 语言模型核心
│   │   ├── config.py        # MiniCPM4 配置 (Pydantic)
│   │   ├── model.py         # MiniCPM4 Transformer: Attention, MLP, DecoderLayer, Model
│   │   └── cache.py         # StaticKVCache 静态 KV 缓存
│   └── layers/              # 通用层
│       ├── lora.py          # LoRA 线性层实现
│       └── scalar_quantization_layer.py  # 标量量化层 (FSQ)
│
├── training/                # 训练工具集
│   ├── __init__.py
│   ├── accelerator.py       # 分布式训练加速器
│   ├── config.py            # YAML/argbind 配置加载
│   ├── data.py              # 数据集加载与批处理
│   ├── packers.py           # 音频特征打包器
│   ├── state.py             # 训练状态容器
│   ├── tracker.py           # 训练跟踪器 (日志/TensorBoard)
│   └── validate.py          # 训练数据校验
│
├── utils/
│   └── text_normalize.py    # 文本正则化（中英文）
│
└── zipenhancer.py           # 音频降噪增强器 (ModelScope)
```

---

## 4. 模块详细分析

### 4.1 核心 API: `core.py` — `VoxCPM` 类

`VoxCPM` 是面向用户的统一入口：

- **初始化**：加载模型权重文件目录，自动识别架构（`voxcpm` / `voxcpm2`）, 可选加载 ZipEnhancer 降噪器
- **`from_pretrained()`**：从 HuggingFace Hub 或本地路径下载/加载模型
- **`generate()`**：文本转语音，返回 numpy 音频数组
- **`generate_streaming()`**：流式生成音频
- **`_generate()`**：核心生成逻辑——构建 prompt cache → 降噪 → 调用 `_generate_with_prompt_cache()`
- **LoRA 支持**：`load_lora()`, `unload_lora()`, `set_lora_enabled()`, `get_lora_state_dict()`

### 4.2 模型定义: `model/`

#### `voxcpm.py` — VoxCPM v1 (VoxCPMModel)

```
VoxCPMModel
├── Configs: VoxCPMEncoderConfig, VoxCPMDitConfig, VoxCPMConfig, LoRAConfig
├── __init__(): LM(MiniCPM4) + Encoder(VoxCPMLocEnc) + DiT(VoxCPMLocDiT+UnifiedCFM) + AudioVAE
├── forward(): 训练前向传播
├── _generate() / _generate_with_prompt_cache(): 推理生成
├── build_prompt_cache(): 构建音频 prompt 缓存
├── _inference(): 流式/非流式推理解码
├── from_local(): 从本地目录加载
└── LoRA 相关: load_lora_weights, set_lora_enabled, reset_lora_weights
```

#### `voxcpm2.py` — VoxCPM2 (VoxCPM2Model)

v2 核心增强：

```
VoxCPM2Model
├── __init__():
│   ├── base_lm: MiniCPM4 (文本语义语言模型)
│   ├── residual_lm: MiniCPM4 (残差声学语言模型) — **v2 新增**
│   ├── feat_encoder: VoxCPMLocEnc (局部编码器)
│   ├── feat_decoder: UnifiedCFM + VoxCPMLocDiTV2 (流匹配解码器)
│   ├── fsq_layer: ScalarQuantizationLayer (标量量化投影) — **v2 新增**
│   ├── 投影层: enc_to_lm_proj, lm_to_dit_proj, res_to_dit_proj, fusion_concat_proj
│   ├── 停止预测器: stop_proj + stop_head + stop_loss
│   └── audio_vae: AudioVAE V2
│
├── forward(): 训练前向传播
├── _encode_wav(): 音频波形编码
├── _make_ref_prefix(): 构建参考音频前缀 — **v2 新增 (声音克隆关键)**
├── _generate() / _generate_with_prompt_cache(): 推理 (支持 4 种模式)
├── build_prompt_cache(): 构建 prompt 缓存 (支持 ref_continuation 模式)
├── from_local(): 从本地目录加载
└── LoRA 相关
```

**VoxCPM2 的 4 种推理模式**：
1. **Zero-shot**：纯文本 → 语音
2. **Continuation**：prompt 音频 + 文本 → 延续生成
3. **Reference**：参考音频 → 声音克隆
4. **Ref + Continuation**：参考音频 + prompt 音频 + 文本 → 带控制的极致克隆

#### `model/utils.py`

- `mask_multichar_chinese_tokens()`: 中文分词器包装（将多字 token 拆分为单字）
- `pick_runtime_dtype()`: 运行时精度选择（MPS 上强制 float32）
- `auto_select_device()`: 自动设备选择 (CUDA > MPS > CPU)
- `resolve_runtime_device()`: 设备解析
- `next_and_close()`: 安全关闭 generator

### 4.3 模块组件: `modules/`

#### `audiovae/` — 音频 VAE

- **`audio_vae.py`** (V1):
  - `CausalConv1d` / `CausalTransposeConv1d`: 因果卷积
  - `CausalEncoder` / `CausalDecoder`: 编码器/解码器
  - `AudioVAE`: 核心 VAE，`encode()` 和 `decode()` 方法
  
- **`audio_vae_v2.py`** (V2 增强):
  - `SampleRateConditionLayer`: 采样率条件层（支持多采样率）
  - `CausalDecoder` 新增 `sr_cond` 参数
  - `StreamingVAEDecoder`: 流式解码器（patch 因果卷积和转置卷积，支持逐块解码）
  - `AudioVAE`: 增强版，支持 `streaming_decode()`

#### `locdit/` — 局部扩散 Transformer

- **`local_dit.py`** (V1):
  - `SinusoidalPosEmb`: 正弦位置编码
  - `TimestepEmbedding`: 时间步嵌入
  - `VoxCPMLocDiT`: 以 MiniCPM4 为 backbone 的扩散 Transformer

- **`local_dit_v2.py`** (V2):
  - 与 V1 结构类似，但条件传入方式略有不同（mu 支持多 patch 维度）

- **`unified_cfm.py`**:
  - `CfmConfig`: 配置（sigma_min, solver, CFG 参数）
  - `UnifiedCFM`: 条件流匹配框架
    - 推理: `forward()` → `solve_euler()` (Euler 求解 CFM ODE)
    - CFG: `optimized_scale()` (Zero-Star CFG 优化)
    - 训练: `compute_loss()` → `sample_r_t()` → 条件流匹配损失
    - `mean_mode`: v2 增加的均值模式，使用 `jvp` (Jacobian 向量积)

#### `locenc/` — 局部编码器

- `VoxCPMLocEnc`: 基于 MiniCPM4 的局部编码器
  - 输入 `[B, T, P, D]` (批次, 时间步, patch 大小, 特征维度)
  - 添加特殊 token → `rearrange` → MiniCPM4 encoder → 取 CLS token

#### `minicpm4/` — MiniCPM4 语言模型

- **`config.py`**: `MiniCPM4Config` (Pydantic) — 包含所有 Transformer 配置参数
- **`model.py`**:
  - `MiniCPMRMSNorm`: RMS 归一化
  - `MiniCPMLongRoPE`: 长距离 RoPE 位置编码
  - `MiniCPMAttention`: 多头注意力 (GQA)，支持因果/非因果 mask
  - `MiniCPMMLP`: SiLU 门控 MLP
  - `MiniCPMDecoderLayer`: 解码器层（Attention + MLP + residual）
  - `MiniCPMModel`: 完整模型，支持 `forward()`（批量）和 `forward_step()`（单步）
- **`cache.py`**: `StaticKVCache` — 预分配 KV 缓存，支持 `step()`, `fill_caches()`

#### `layers/` — 通用层

- **`lora.py`**:
  - `LoRALinear`: LoRA 线性层（持有 weight/bias，支持 `set_enabled()` 兼容 `torch.compile`）
  - `apply_lora_to_named_linear_modules()`: 遍历模块树替换指定 Linear 层为 LoRALinear

- **`scalar_quantization_layer.py`**:
  - `ScalarQuantizationLayer`: FSQ（Finite Scalar Quantization）层
  - 训练时使用 STE (Straight-Through Estimator) 近似量化

### 4.4 训练系统: `training/`

- **`accelerator.py`**: 简化版 Accelerator——DDP 初始化、AMP 梯度缩放、seed 设置
- **`config.py`**: YAML + argbind 配置加载
- **`data.py`**: HuggingFace datasets 加载、`HFVoxCPMDataset`、`BatchProcessor`
- **`packers.py`**: `AudioFeatureProcessingPacker`——音频 VAE 编码、文本/音频 padding、特殊 token 插入
- **`state.py`**: `TrainingState` 数据类
- **`tracker.py`**: 训练日志/TensorBoard 跟踪
- **`validate.py`**: 训练数据 manifest 校验

### 4.5 辅助模块

- **`cli.py`**: 命令行接口——`design`(音色设计)、`clone`(声音克隆)、`validate`(数据校验)、`batch`(批量处理)
- **`zipenhancer.py`**: 基于 ModelScope 的 ZipEnhancer 音频降噪
- **`text_normalize.py`**: 中英文文本正则化（数字转写、标点清理、Markdown 清理）

---

## 5. 数据流与推理流程

### VoxCPM2 推理流程

```
┌─────────────┐
│  输入文本    │
└──────┬──────┘
       ▼
┌─────────────┐     ┌───────────────────┐
│ text        │     │ reference_audio   │
│ tokenizer   │     │ (可选，声音克隆)   │
└──────┬──────┘     └────────┬──────────┘
       ▼                     ▼
┌──────────────────────────────────────┐
│ build_prompt_cache()                 │
│ · 编码参考音频 → _encode_wav()       │
│ · 编码 prompt 音频 → _encode_wav()   │
│ · 构建 ref_tokens/feats (103/104)    │
│ · 构建 text_mask/audio_mask          │
└──────────────────┬───────────────────┘
                   ▼
┌──────────────────────────────────────┐
│ _generate_with_prompt_cache()        │
│                                      │
│  ┌─────────────────────────────────┐ │
│  │ 自回归采样循环                   │ │
│  │ for step in range(max_len):     │ │
│  │  → base_lm forward(text+feat)   │ │
│  │  → fsq 量化 hidden states       │ │
│  │  → residual_lm → fusion         │ │
│  │  → lm_to_dit_proj 投影           │ │
│  │  → feat_decoder (UnifiedCFM)    │ │
│  │  → 停止预测器                    │ │
│  │  → 检测 badcase / 触发重试       │ │
│  └─────────────────────────────────┘ │
│                                      │
│  ↓ 收集所有生成的 audio_feat         │
│  → audio_vae.decode() → 最终波形     │
└──────────────────────────────────────┘
```

### 关键创新点

1. **Tokenizer-Free**：不同于传统 TTS（如 CosyVoice 使用 HuBERT 离散 token），VoxCPM 直接在连续潜在空间中操作
2. **扩散 + 流匹配**：使用 Conditional Flow Matching 替代传统自回归音频生成
3. **MiniCPM4 作为 Backbone**：复用 MiniCPM4 的 RoPE、GQA 注意力、RMSNorm 等设计
4. **LoRA 微调**：支持参数高效微调，冻结基座模型仅训练 LoRA 参数
5. **Zero-Star CFG**：优化的分类器自由引导策略，提高采样质量

---

## 6. 依赖关系总览

```
VoxCPM (core.py)
├── VoxCPMModel / VoxCPM2Model (model/)
│   ├── MiniCPMModel (modules/minicpm4/)
│   │   └── MiniCPMAttention → F.scaled_dot_product_attention
│   │   └── MiniCPMLongRoPE
│   │   └── StaticKVCache
│   ├── VoxCPMLocEnc (modules/locenc/)
│   │   └── MiniCPMModel (无 vocab 的 encoder)
│   ├── UnifiedCFM (modules/locdit/)
│   │   └── VoxCPMLocDiT / VoxCPMLocDiTV2
│   │       └── MiniCPMModel
│   ├── AudioVAE / AudioVAE V2 (modules/audiovae/)
│   │   └── CausalConv1d, CausalEncoder, CausalDecoder
│   ├── ScalarQuantizationLayer (modules/layers/)
│   └── LoRALinear (modules/layers/lora.py) (可选)
│
├── ZipEnhancer (zipenhancer.py) → modelscope pipeline (可选)
├── TextNormalizer (utils/text_normalize.py) → wetext, inflect (可选)
└── CLI (cli.py) → argparse
```

---

## 7. 测试结构

```
tests/
├── test_cli.py                    # CLI 参数解析测试 (monkeypatch 模拟)
├── test_lora_checkpoint_loading.py # LoRA 权重加载安全测试
├── test_model_utils.py            # 设备选择等工具函数测试
└── test_validate.py               # 数据校验逻辑测试
```

测试采用 `pytest` + `monkeypatch` 模式，通过包桩（stub）避免 GPU 依赖。

---

## 8. 版本与演进

| 版本 | 文件名 | 核心差异 |
|------|--------|----------|
| VoxCPM v1 | `voxcpm.py`, `audio_vae.py`, `local_dit.py` | 基础 MiniCPM4 + VAE + DiT 架构 |
| VoxCPM v2 | `voxcpm2.py`, `audio_vae_v2.py`, `local_dit_v2.py` | 新增残差 LM、FSQ、参考音频前缀、流式解码、采样率条件 |

当前默认推荐使用 VoxCPM2 (`openbmb/VoxCPM2`)。