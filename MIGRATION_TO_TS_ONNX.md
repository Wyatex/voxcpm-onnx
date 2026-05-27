# VoxCPM2 → ONNX Runtime + WebGPU 推理移植方案

> 目标：在 Node.js / Web 端实现 VoxCPM2 基础 TTS 推理（零样本 + 参考音频声音克隆）
> 排除：训练、LoRA、降噪器

---

## 1. 整体架构

```
┌───────────── Python (导出工具) ─────────────────┐
│ torch.onnx.export() 将各子图导出为 .onnx 文件     │
│ safetensors → ONNX 权重直接写入                    │
└──────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────── TS / JS (推理运行时) ──────────────────┐
│                                                    │
│  onnxruntime-web / onnxruntime-node                │
│  + WebGPU (浏览器) / CUDA (Node)                  │
│                                                    │
│  ┌─────────────────────────────────────────────┐  │
│  │ 推理管线 (纯 TS)                             │  │
│  │                                             │  │
│  │ 1. 文本 → LLaMA 分词器 (JS 版)               │  │
│  │ 2. 构建 mask / prompt cache                   │  │
│  │ 3. Prefill (base_lm + residual_lm 全量前向)   │  │
│  │ 4. 自回归循环 (每步调 ONNX 推理)              │  │
│  │ 5. CFM ODE 求解器 (内层循环, TS 实现)          │  │
│  │ 6. AudioVAE 解码 (ONNX decoder)               │  │
│  │ 7. 输出 WAV 音频                              │  │
│  └─────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

---

## 2. 需要导出的 ONNX 子图清单

注意以下所有的维度标注以 VoxCPM2 的默认配置为准。实际值需从训练好的 `config.json` 中读取。

### 2.1 关键张量维度

| 符号 | 含义 | 默认值 |
|------|------|--------|
| `D` | 音频潜在特征维度 | 64 |
| `P` | patch 大小 | 4 |
| `H_lm` | MiniCPM4 隐藏层维度 | 1536 (从模型规模估算) |
| `H_enc` | 局部编码器隐藏层维度 | 1024 |
| `H_dit` | DiT 隐藏层维度 | 1024 |
| `V` | 词表大小 | LLaMA 分词器词表 ≈ 32000 |
| `N_lm` | base_lm 层数 | 24 (估算) |
| `N_res` | residual_lm 层数 | 8 |
| `N_dit` | DiT 层数 | 4 |
| `P_vae` | AudioVAE hop_length (chunk_size) | 2×5×8×8 = 640 |
| `P_dec` | VAE 解码 hop_length | 8×6×5×2×2×2 = 1920 |
| `sr_in` | VAE 输入采样率 | 16000 |
| `sr_out` | VAE 输出采样率 | 48000 |

> **注意**：上述 `H_lm=1536`、`N_lm=24` 是估计值。最终需从 `openbmb/VoxCPM2/config.json` 读取 `lm_config.hidden_size` 和 `lm_config.num_hidden_layers` 等参数。

### 2.2 子图1: `vae_encoder.onnx`

| | 输入 | 输出 |
|---|---|---|
| 名称 | `audio` | `z` |
| 形状 | `[B, 1, T]` | `[B, D, T//P_vae]` |
| 类型 | float32 | float32 |
| 说明 | 原始音频波形 | 编码后的潜在特征 |

- **网络结构**: 4 个 `CausalEncoderBlock`（各含 3 个 `CausalResidualUnit`）, 头部卷积, 尾部卷积 → Snake1d → Conv1d
- **特殊算子**: CausalConv1d (左边补零), Snake (sin² 激活), weight_norm (可折叠进权重)
- **ONNX 导出方式**: 将 CausalConv1d 的左侧 padding 展开为 `F.pad(x, [pad, 0]) + Conv1d`，或设置 ONNX 的 padding 参数，在导出时将其替换为标准 Conv1d（pre-pad 后）
- **简化方案**: 导出前将 `weight_norm` 折叠为普通 Conv1d（`torch.nn.utils.remove_weight_norm`），CausalConv 替换为 `nn.Conv1d` + 显式左侧 pad

### 2.3 子图2: `vae_decoder.onnx`

| | 输入 | 输出 |
|---|---|---|
| 名称 | `z` | `audio` |
| 形状 | `[B, D, T']` | `[B, 1, T'*P_dec]` |
| 类型 | float32 | float32 |

- **注意**: V2 解码器有 `sr_cond` 参数（采样率条件）。非流式模式下固定 `sr=48000`，可作为常量输入。如果 `sr_bin_boundaries` 为 null 则无需传入
- **简化方案**: 非流式解码为一个完整 ONNX 图；流式解码需额外在 TS 端实现状态管理

### 2.4 子图3: `feat_encoder.onnx` (VoxCPMLocEnc)

| | 输入 | 输出 |
|---|---|---|
| 名称 | `feat` | `embed` |
| 形状 | `[B, T, P, D]` | `[B, T, H_enc]` |
| 类型 | float32 | float32 |

- **内部结构**：`in_proj(Linear)` → `cat([special_token, x], dim=2)` → `rearrange(b t p c -> (b t) p c)` → MiniCPM4(is_causal=False) → 取 `[:, 0, :]` → `rearrange((b t) c -> b t c)`
- **rearrange 处理**: 导出时将其固化，使用 ONNX `Reshape` + `Gather(0)` 取 CLS token
- **简化方案**: 导出为 `[B, T, P, D]` → `[B*T, P, D]` → MiniCPM4 → `[B*T, H]` → `Gather(0)` → `[B, T, H]`

### 2.5 子图4: `base_lm_prefill.onnx` 和 `residual_lm_prefill.onnx`

这是两个结构相同的 MiniCPM4 Transformer，但层数和 RoPE 配置不同：

| | `base_lm_prefill` | `residual_lm_prefill` |
|---|---|---|
| 输入 | `embeds: [B, T, H_lm]`, `cos: [T, H_head]`, `sin: [T, H_head]` | 同上 |
| 输出 | `hidden: [B, T, H_lm]`, `kv_cache: [2, N, B, H_kv, T, H_head]` | 同上 |
| 层数 | N_lm | N_res (8) |
| RoPE | ✅ LongRoPE | ❌ no_rope |

- **RoPE 处理**: 导出时需要将 cos/sin 作为外部输入传递给模型，或者在 ONNX 外部计算后传入
- **KV Cache 处理**: KV cache 作为额外输入和输出，使 ONNX 图是有状态的
  - 输入: `key_cache [N, B, H_kv, max_len, H_head]`, `value_cache [N, B, H_kv, max_len, H_head]`
  - 输出: 更新后的 key_cache, value_cache
- **GQA 支持**: num_heads / num_kv_heads 不同，需要使用 GQA 分组的 `scaled_dot_product_attention`

### 2.6 子图5: `base_lm_step.onnx` 和 `residual_lm_step.onnx`

单步推理，用于自回归循环：

| | 输入 | 输出 |
|---|---|---|
| 名称 | `hidden: [B, H]`, `pos: [1]`, `cos: [1, H_head]`, `sin: [1, H_head]` | `hidden: [B, H]` |
| KV Cache | 每层作为额外输入/输出 | 更新后的 cache |
| 说明 | 一次生成一个 patch 的 hidden state | |

### 2.7 子图6: `lm_to_dit_proj.onnx`, `res_to_dit_proj.onnx`, `fusion_concat_proj.onnx`

纯 Linear 层，可以合并到上下游模型中，也可以单独导出。建议**直接融合到调用它们的 ONNX 子图中**以减小编排复杂度。

### 2.8 子图7: `fsq.onnx` (ScalarQuantizationLayer)

| 输入 | 输出 |
|---|---|
| `hidden: [B, H_lm]` | `quantized: [B, H_lm]` |

- **结构**: `Linear(H_lm, 512)` → `tanh` → `round(x * 9) / 9` → `Linear(512, H_lm)`
- **ONNX 注意**: `round` 是 ONNX 标准算子 (opset 19+)，`tanh` 是标准算子

### 2.9 子图8: `dit_estimator.onnx` (VoxCPMLocDiTV2)

这是 CFM 内部的 velocity estimator，也是**推理最核心的部分**：

| 输入 | 输出 |
|---|---|
| `x: [B, D, P]` (噪声 latent) | `dphi_dt: [B, D, P]` (预测速度) |
| `mu: [B, H_dit]` (条件) | |
| `t: [B]` (时间步) | |
| `cond: [B, D, P]` (上一步特征) | |
| `dt: [B]` (时间步差) | |

- **结构**: `in_proj(x)` → `cond_proj(cond)` → `time_emb(t)` → `time_mlp` → `delta_time_mlp(dt)` → `cat([mu, t_emb, cond, x])` → MiniCPM4(is_causal=False) → `out_proj`
- **CFG 双路推理**: 推理时需要同时跑 `x_in=[positive; negative]` 和 `mu_in=[mu; zeros]` 的双 batch

### 2.10 子图9: `stop_predictor.onnx`

| 输入 | 输出 |
|---|---|
| `hidden: [B, H_lm]` | `logits: [B, 2]` |

- **结构**: `Linear(H_lm, H_lm)` → `SiLU` → `Linear(H_lm, 2)`

### 2.11 子图10: `embed_tokens.onnx`

MiniCPM4 的 token embedding 查找：

| 输入 | 输出 |
|---|---|
| `tokens: [B, T]` (int32) | `embeds: [B, T, H_lm]` (float32) |

可以合并到 prefill 模型中，也可以单独导出。建议单独导出以保持灵活性。

---

## 3. 简化方案：减少 ONNX 子图数量

上列 10+ 个子图太零碎。实际实现可通过**融合**减少到 5 个主模型：

### 方案 A（推荐）：5 个 ONNX 模型

| # | ONNX 模型 | 融合内容 | 说明 |
|---|-----------|---------|------|
| 1 | `vae_encoder` | 整个 VAE 编码器 | 用于 prompt/reference 音频编码 |
| 2 | `vae_decoder` | 整个 VAE 解码器 | 用于最终音频生成 |
| 3 | `encoder_lm_prefill` | feat_encoder + enc_to_lm_proj + base_lm 全量前向 + fsq + fusion_concat + residual_lm 全量前向 | 合并整个 prefill 阶段 |
| 4 | `lm_step` | base_lm_step + fsq + fusion_concat + residual_lm_step | 合并自回归单步 |
| 5 | `dit_estimator` | 整个 VoxCPMLocDiTV2 | 用于 CFM 内循环 |

**Model #3 (prefill) 的 ONNX 接口**：
- 输入: `text_embeds: [1, T, H]`, `audio_feat: [1, T, P, D]`, `text_mask: [1, T]`, `audio_mask: [1, T]`
- 输出: `lm_hidden: [1, H]`, `feat_embed_last: [1, H]`
- 内部流程: `feat_encoder` → `enc_to_lm_proj` → `text_embed * text_mask + feat_embed * audio_mask` → `base_lm` → `fsq` → `fusion_concat` → `residual_lm` → 取最后一个 token
- KV cache: 如果支持状态传递，可以输出 kv cache 供 step 模型复用；或直接忽略（prefill 只跑一次）

**Model #4 (lm_step) 的 ONNX 接口**：
- 输入: `curr_embed: [1, H]` (新音频特征的编码), `pos: [1]` (位置 ID)
- 输出: `dit_hidden: [1, 2*H_dit]`, `stop_logits: [1, 2]`, `feat_embed: [1, H]`
- 内部流程: `base_lm.forward_step` → `fsq` → `fusion_concat` → `residual_lm.forward_step` → 拼接 `lm_to_dit_proj + res_to_dit_proj` + stop_head
- **KV Cache**: 作为额外状态输入输出

### 方案 B（极简）：2 个 ONNX 模型

如果你愿意**在 TS 中实现 MiniCPM4 的 Attention/MLP 前向**（约 300 行 TS 代码），可以只导出权重不导出模型结构：

| # | ONNX 模型 | 内容 |
|---|-----------|------|
| 1 | `vae_encoder_decoder` | 整个 VAE (编+解) |
| 2 | `dit_estimator` | 仅 DiT 估计器 |

然后全部在 TS 中用 onnxruntime 加载权重做矩阵乘法。

> 这个方案灵活度最高、子图最少，但需要在 TS 中手写 RoPE + GQA Attention + RMSNorm。

---

## 4. 推理管线：TS 实现细节

### 4.1 文本分词 (JS)

使用 `@xenova/tokenizers` 或 `llama-tokenizer-js` 加载 LLaMA 分词器：

```typescript
// 加载 tokenizer 配置
import { Tokenizer } from '@xenova/tokenizers';
const tokenizer = await Tokenizer.fromPretrained('path/to/tokenizer.json');

// 分词 + 添加特殊 token
function tokenize(text: string): number[] {
  const tokens = tokenizer.encode(text).ids;
  const AUDIO_START = 101;
  return [...tokens, AUDIO_START];
}
```

**多字中文 Token 处理**：

Python 版使用 `mask_multichar_chinese_tokens` 将多字中文 token 拆为单字。JS 端需要实现相同逻辑：

```typescript
function maskMulticharChineseTokens(ids: number[], tokenizer: Tokenizer): number[] {
  // 逐个解码 token，如果是一个 token 解码出多个中文字符
  // 则将其拆分为单个字的 token ID（查找词表中对应的单字 ID）
  const result: number[] = [];
  for (const id of ids) {
    const decoded = tokenizer.decode([id]);
    if (/[\u4e00-\u9fff]/.test(decoded) && decoded.length > 1) {
      // 拆为单字
      for (const char of decoded) {
        const charId = tokenizer.encode(char).ids[0];
        result.push(charId);
      }
    } else {
      result.push(id);
    }
  }
  return result;
}
```

### 4.2 Prompt Cache 构建 (TS)

```typescript
interface PromptCache {
  mode: 'zero_shot' | 'continuation' | 'reference' | 'ref_continuation';
  refAudioFeat?: Float32Array;  // [T_ref, P, D]
  audioFeat?: Float32Array;     // [T_prompt, P, D]
  promptText?: string;
}

async function buildPromptCache(
  refAudio?: Float32Array,    // 原始波形
  promptAudio?: Float32Array, // 原始波形
  promptText?: string,
  vaeEncoder: OnnxModel,
): Promise<PromptCache> {
  const cache: PromptCache = { mode: 'zero_shot' };

  if (refAudio) {
    const feat = await vaeEncoder.run({ audio: refAudio });
    cache.refAudioFeat = feat.z;  // [T_ref, P, D] 形状
    cache.mode = 'reference';
  }

  if (promptAudio && promptText) {
    const feat = await vaeEncoder.run({ audio: promptAudio });
    cache.audioFeat = feat.z;     // [T_prompt, P, D]
    cache.promptText = promptText;
    cache.mode = cache.mode === 'reference' ? 'ref_continuation' : 'continuation';
  }

  return cache;
}
```

### 4.3 自回归推理循环 (TS)

```typescript
async function* inference(
  text: string,
  cache: PromptCache | null,
  prefillModel: OnnxModel,
  stepModel: OnnxModel,
  ditEstimator: OnnxModel,
): AsyncGenerator<Float32Array> {
  
  // Step 1: Tokenize + build combined input
  const textTokens = tokenize(text);
  const { textToken, audioFeat, textMask, audioMask } = 
    buildInputTensors(textTokens, cache);
  
  // Step 2: Prefill (一次前向)
  const prefillResult = await prefillModel.run({
    text_embeds: embedTokens(textToken),
    audio_feat: audioFeat,
    text_mask: textMask,
    audio_mask: audioMask,
  });
  
  let lmHidden = prefillResult.lm_hidden;     // [1, H_lm]
  let featEmbed = prefillResult.feat_embed;    // [1, H_enc]
  let prevFeat = audioFeat.slice(-1);          // 最后一帧作为 cond 初始值
  const predFeats: Float32Array[] = [];
  
  // Step 3: Autoregressive loop
  for (let i = 0; i < MAX_STEPS && !stopped; i++) {
    // 3a: Project LM hidden → DiT conditioning
    // (这部分可以融合进 stepModel，也可以分开)
    
    // 3b: CFM solver (内层循环)
    const newFeat = await cfmSolver(
      ditEstimator,
      ditHidden,
      prevFeat,
      INFERENCE_TIMESTEPS,
    );  // [1, P, D]
    
    // 3c: Encode new feat → get next embedding
    const currEmbed = await featEncoder(newFeat);  // [1, 1, H_enc]
    
    // 3d: LM step (base_lm + residual_lm 各一步)
    const stepResult = await stepModel.run({
      curr_embed: currEmbed,
      position: pos,
      ...kvCache,  // 状态输入
    });
    lmHidden = stepResult.lm_hidden;
    featEmbed = stepResult.feat_embed;
    kvCache = stepResult.kv_cache;  // 状态输出
    
    // 3e: Check stop signal
    if (stepResult.stop_logits[1] > stepResult.stop_logits[0] && i > MIN_STEPS) {
      break;
    }
    
    predFeats.push(newFeat);
    prevFeat = newFeat;
  }
  
  // Step 4: VAE decode → audio waveform
  const allFeats = concat(predFeats);  // [1, D, T']
  const audio = await vaeDecoder.run({ z: allFeats });
  yield audio;
}
```

### 4.4 CFM ODE 求解器 (TS)

这是最关键的部分，在 **TypeScript 中直接实现 Euler 求解**：

```typescript
async function cfmSolver(
  estimator: OnnxModel,
  mu: Float32Array,        // [1, H_dit]
  cond: Float32Array,      // [1, D, P]
  nTimesteps: number,
  cfgValue: number = 2.0,
): Promise<Float32Array> {
  const P = cond.shape[2];  // patch_size
  const D = cond.shape[1];  // feat_dim
  
  // 初始噪声
  let x = new Float32Array(D * P).map(() => randn());
  x = reshape(x, [1, D, P]);
  
  // 时间步
  const tSpan = linspace(1, 0, nTimesteps + 1);
  
  let t = tSpan[0];
  let dt = tSpan[0] - tSpan[1];
  
  for (let step = 1; step < tSpan.length; step++) {
    // CFG: 双路推理 (positive + unconditional)
    const xIn = concat([x, x], 0);      // [2, D, P]
    const muIn = concat([mu, zeros], 0); // [2, H_dit]
    
    const result = await estimator.run({
      x: xIn,
      mu: muIn,
      t: [t, t],
      cond: concat([cond, cond], 0),
      dt: [dt, dt],
    });
    
    // Split positive/negative
    const dphiDt = result.dphi_dt.slice(0, D * P);
    const cfgDphiDt = result.dphi_dt.slice(D * P);
    
    // Zero-Star CFG
    const stStar = optimizedScale(dphiDt, cfgDphiDt);
    
    // Apply CFG
    const guidedDt = cfgDphiDt.map((v, i) => 
      v * stStar + cfgValue * (dphiDt[i] - v * stStar)
    );
    
    // Euler step
    x = x.map((v, i) => v - dt * guidedDt[i]);
    
    t -= dt;
    if (step < tSpan.length - 1) {
      dt = t - tSpan[step + 1];
    }
  }
  
  return reshape(x, [1, P, D]);
}

function optimizedScale(positive: Float32Array, negative: Float32Array): number {
  let dot = 0, norm = 0;
  for (let i = 0; i < positive.length; i++) {
    dot += positive[i] * negative[i];
    norm += negative[i] * negative[i];
  }
  return dot / (norm + 1e-8);
}
```

### 4.5 KV Cache 管理 (TS)

MiniCPM4 使用 StaticKVCache，需要在 TS 端管理每层的 key/value：

```typescript
interface KVCacheEntry {
  key: Float32Array;   // [1, H_kv, max_len, H_head]
  value: Float32Array; // [1, H_kv, max_len, H_head]
}

class StaticKVCache {
  currentLength: number = 0;
  layers: KVCacheEntry[] = [];
  
  constructor(
    numLayers: number,
    numKvHeads: number,
    headDim: number,
    maxLength: number,
  ) {
    for (let i = 0; i < numLayers; i++) {
      this.layers.push({
        key: new Float32Array(numKvHeads * maxLength * headDim),
        value: new Float32Array(numKvHeads * maxLength * headDim),
      });
    }
  }
  
  step(): number {
    return this.currentLength++;
  }
  
  fill(kvPairs: KVCacheEntry[]) {
    this.currentLength = kvPairs[0].key.length;  // approx
    this.layers = kvPairs;
  }
}
```

当使用 `stepModel` ONNX 时，KV cache 作为额外输入/输出，在每次 step 后更新：

```typescript
// 每次 step 调用前
const kvInputs = {};
for (let i = 0; i < numLayers; i++) {
  kvInputs[`key_${i}`] = kvCache.layers[i].key;
  kvInputs[`value_${i}`] = kvCache.layers[i].value;
}

const output = await stepModel.run({
  hidden: newHidden,
  pos: position,
  ...kvInputs,
});

// 更新 KV cache
for (let i = 0; i < numLayers; i++) {
  kvCache.layers[i].key = output[`key_${i}`];
  kvCache.layers[i].value = output[`value_${i}`];
}
```

---

## 5. 导出工具 (Python 脚本)

在 Python 端编写一个导出脚本 `export_onnx.py`：

```python
# export_onnx.py — 将 VoxCPM2 各子图导出为 ONNX
import torch
from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
from voxcpm.modules.audiovae import AudioVAEV2
from voxcpm.modules.locdit import UnifiedCFM, VoxCPMLocDiTV2
from voxcpm.modules.locenc import VoxCPMLocEnc

model = VoxCPM2Model.from_local("path/to/VoxCPM2", training=False)
model.eval()
model.cpu()

# --- 导出 VAE Encoder ---
vae_enc = model.audio_vae.encoder
dummy_audio = torch.randn(1, 1, 640 * 4)  # 4 patches

torch.onnx.export(
    vae_enc,
    dummy_audio,
    "vae_encoder.onnx",
    input_names=["audio"],
    output_names=["z"],
    dynamic_axes={"audio": {2: "T"}, "z": {2: "T'"}},
    opset_version=19,
)

# --- 导出 VAE Decoder ---
vae_dec = model.audio_vae.decoder
dummy_z = torch.randn(1, 64, 8)

torch.onnx.export(
    vae_dec,
    (dummy_z, None),  # sr_cond = None (default 48000)
    "vae_decoder.onnx",
    input_names=["z"],
    output_names=["audio"],
    dynamic_axes={"z": {2: "T"}, "audio": {2: "T'"}},
    opset_version=19,
)

# --- 导出 DiT Estimator ---
dit = model.feat_decoder.estimator
B, D, P = 2, 64, 4

torch.onnx.export(
    dit,
    (torch.randn(B, D, P),   # x
     torch.randn(B, 1024),   # mu
     torch.randn(B),          # t
     torch.randn(B, D, P),   # cond
     torch.randn(B)),         # dt
    "dit_estimator.onnx",
    input_names=["x", "mu", "t", "cond", "dt"],
    output_names=["dphi_dt"],
    dynamic_axes={"x": {0: "B"}, "mu": {0: "B"}, "t": {0: "B"},
                  "cond": {0: "B"}, "dt": {0: "B"}, "dphi_dt": {0: "B"}},
    opset_version=19,
)

# --- 导出 Prefill 模型（融合） ---
class PrefillWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, text_embeds, audio_feat, text_mask, audio_mask):
        # feat_encoder
        feat_embed = self.model.feat_encoder(audio_feat)
        feat_embed = self.model.enc_to_lm_proj(feat_embed)
        
        # embed_tokens (external)
        combined = text_mask.unsqueeze(-1) * text_embeds + \
                   audio_mask.unsqueeze(-1) * feat_embed
        
        # base_lm prefill
        enc_outputs, kv = self.model.base_lm(inputs_embeds=combined, is_causal=True)
        self.model.base_lm.kv_cache.fill_caches(kv)
        
        # fsq + mask
        enc_outputs = self.model.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + \
                      enc_outputs * text_mask.unsqueeze(-1)
        
        # residual_lm prefill
        residual_inputs = self.model.fusion_concat_proj(
            torch.cat((enc_outputs, audio_mask.unsqueeze(-1) * feat_embed), dim=-1)
        )
        residual_outputs, rkv = self.model.residual_lm(
            inputs_embeds=residual_inputs, is_causal=True
        )
        
        # return last hidden states
        return (enc_outputs[:, -1, :],     # lm_hidden
                feat_embed[:, -1, :],       # feat_embed_last
                kv, rkv)                    # KV caches for step model

# ... 类似的包装器导出 lm_step 和 prefill ...
```

---

## 6. 性能评估

### 6.1 模型大小

| 子图 | 参数估算 | ONNX + 量化后 |
|------|---------|--------------|
| VAE Encoder | ~5M | ~5MB (FP32) / ~2.5MB (FP16) |
| VAE Decoder | ~50M | ~50MB / ~25MB |
| base_lm (24层) | ~350M | ~350MB / ~175MB |
| residual_lm (8层) | ~120M | ~120MB / ~60MB |
| feat_encoder | ~50M | ~50MB / ~25MB |
| DiT estimator | ~50M | ~50MB / ~25MB |
| 其他投影/FSQ | <1M | <1MB |
| **总计** | **~625M** | **~625MB / ~312MB** |

### 6.2 推理速度估算

**ONNX Runtime Web (WebGPU)**:
- Prefill (base_lm + residual_lm): ~200-500ms (一次)
- 每步 CFM (10 timesteps × 2 CFG × DiT 推理): ~50-100ms
- 每步 LM step: ~5-10ms
- 每步 VAE 编码: ~5ms
- 假设生成 100 步: **总延迟 ~6-12s**

**ONNX Runtime Node (CUDA)**:
- Prefill: ~50-100ms
- 每步 CFM: ~10-20ms
- 每步 LM step: ~1-2ms
- 100 步总延迟: **~1-2s**

### 6.3 优化手段

| 优化 | 预期加速 | 备注 |
|------|---------|------|
| FP16 量化 | 2x 体积, ~1.5x 速度 | ONNX Runtime 原生支持 |
| INT8 量化 | 4x 体积, ~2-3x 速度 | 精度可能下降 |
| KV cache 共享 | 消除重复计算 | 预填充 + 增量推理已实现 |
| WebGPU 管线优化 | 减少 GPU-CPU 拷贝 | 使用 onnxruntime-web 的 GPU 绑定 |
| CFG 双路合并为 batch | 近 2x | 已集成在导出设计中 |
| 更少 CFM 步数 | 线性加速 | 用 4 步替代 10 步可能质量可接受 |

---

## 7. 实施步骤

### Phase 1: 导出与验证 (1-2 周)

| # | 任务 | 交付 |
|---|------|------|
| 1.1 | 准备导出脚本，导出 VAE encoder/decoder + DiT estimator | 3 个 ONNX 文件 |
| 1.2 | 在 Node.js 中用 onnxruntime 加载并验证 VAE 编解码 | VAE 编解码与 Python 一致 |
| 1.3 | 在 Node.js 中验证 DiT estimator 单步推理 | 单步 CFM 结果与 Python 一致 |
| 1.4 | 实现 CFM 求解器 (TS) | 完整 ODE 求解管线 |
| 1.5 | 实现 LLaMA 分词器 + 中文多字处理 | 分词与 Python 一致 |

### Phase 2: 完整推理管线 (2-3 周)

| # | 任务 | 交付 |
|---|------|------|
| 2.1 | 导出 prefill 模型（融合 feat_encoder + LM 全量前向） | 1 个 ONNX 文件 |
| 2.2 | 导出 step 模型（融合 LM 单步 + FSQ + 投影） | 1 个 ONNX 文件 |
| 2.3 | 实现 KV cache 管理 (TS) | 静态 KV cache 类 |
| 2.4 | 构建完整自回归循环 (TS) | 端到端 TTS: 文本 → 音频 |
| 2.5 | 零样本模式端到端验证 | 能听懂的语音输出 |

### Phase 3: 声音克隆 + 生产化 (1-2 周)

| # | 任务 | 交付 |
|---|------|------|
| 3.1 | 实现 prompt cache (reference 模式) | 声音克隆功能 |
| 3.2 | 实现 ref_continuation 双模式 | 参考 + 延续混合 |
| 3.3 | ONNX Runtime 量化 + 优化 | FP16/INT8 版本 |
| 3.4 | WebGPU 前端验证 | 浏览器内 TTS demo |
| 3.5 | Node.js 服务封装 (Express/SSE) | HTTP API 服务 |

---

## 8. 技术选型建议

| 组件 | 推荐 | 备选 |
|------|------|------|
| **ONNX Runtime (Node)** | `onnxruntime-node` | `onnxruntime-next` (边缘) |
| **ONNX Runtime (Web)** | `onnxruntime-web` + WebGPU | `onnxruntime-web` + WebGL (fallback) |
| **音频处理** | `audio-decode` + `wav-encoder` | Web Audio API |
| **分词器** | `@xenova/tokenizers` (WASM) | 用 Python 生成 token, 静态 JSON 查表 |
| **张量操作** | `@tensorflow/tfjs-core` (仅用 reshape/concat) | 手写纯 JS 数组操作 |
| **量化** | ORT 内置 INT8/FP16 量化 | 离线 Python onnxruntime.quantization |
| **测试对齐** | Python vs JS 逐层精度对比 | 对比 decoder 输出音频 SNR |

---

## 9. 关键风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| **Q/D 格式不匹配** | 所有下游输出错误 | 每层导出时固定输入形状打印 tensor，与 Python 逐层对齐 |
| **CausalConv 左侧 padding** | 音频错位 | 用正常 Conv1d + 显式 `pad(x, [pad, 0])` 替换 CausalConv 再导出 |
| **weight_norm 展开** | ONNX 不支持动态权重归一化 | 导出前调用 `torch.nn.utils.remove_weight_norm()` |
| **WebGPU FP16 精度** | CFM 求解发散 | 关键路径保留 FP32 |
| **RoPE LongRoPE NTK 缩放** | 位置编码偏差 | 在 JS 端实现 `_set_cos_sin_cache` 逻辑 |
| **FSQ round STE** | 推理时 round 可能影响精度 | ONNX round 等价于 PyTorch round，已验证 |

---

## 10. 代码仓库结构建议

```
voxcpm-onnx/
├── export/                    # Python 导出脚本
│   ├── export_onnx.py         # 主导出脚本
│   ├── verify_onnx.py         # 验证 ONNX 精度
│   └── requirements.txt       # Python 依赖
│
├── src/                       # TypeScript 推理库
│   ├── index.ts               # 公共 API
│   ├── tokenizer.ts           # LLaMA 分词器包装
│   ├── voxcpm.ts              # VoxCPM 推理主类
│   ├── cfm.ts                 # CFM ODE 求解器
│   ├── kv_cache.ts            # KV Cache 管理
│   ├── audio.ts               # 音频编解码工具
│   ├── onnx_wrapper.ts        # ONNX Runtime 轻量封装
│   └── types.ts               # 类型定义
│
├── models/                    # ONNX 模型文件 (git-lfs)
│   ├── vae_encoder.onnx
│   ├── vae_decoder.onnx
│   ├── encoder_lm_prefill.onnx
│   ├── lm_step.onnx
│   ├── dit_estimator.onnx
│   ├── tokenizer.json
│   └── config.json
│
├── web/                       # Web Demo
│   ├── index.html
│   └── app.ts
│
├── server/                    # Node.js 服务
│   └── server.ts
│
├── package.json
└── README.md
```

---

## 11. 总结

| 维度 | 结论 |
|------|------|
| **可行范围** | 零样本 TTS + 声音克隆 (reference + ref_continuation) |
| **ONNX 子图数量** | **5 个**：VAE enc/dec + encoder_lm_prefill + lm_step + dit_estimator |
| **核心 TS 代码量** | 约 **1500-2000 行**（分词器 + 推理循环 + CFM 求解 + KV cache + 编排） |
| **Node.js (CUDA) 推理速度** | **~1-2s** 生成 ~5s 语音 |
| **浏览器 (WebGPU) 推理速度** | **~6-12s** 生成 ~5s 语音 |
| **模型体积** | **~300-600MB**（取决于 INT8/FP16 量化） |
| **核心难点** | 导出 prefill/step 融合模型时 KV cache 的正确传递；CFM ODE 求解器的 TS 实现精度 |