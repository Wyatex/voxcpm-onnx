# VoxCPM Python → TypeScript ONNX Runtime 移植方案

## 背景

将 VoxCPM2 TTS 推理管线从 Python/PyTorch 移植到 TypeScript/ONNX Runtime。目标是构建一个同时支持浏览器（onnxruntime-web + WebGPU）和 Node.js（onnxruntime-node + DirectML）的推理库。训练、LoRA 和降噪器不在移植范围内。

## 架构设计

### 双运行时策略

三个入口点：
- **`voxcpm-onnx`**（默认）— 运行时自动检测环境，动态加载对应的 ORT 后端
- **`voxcpm-onnx/web`** — 显式 Web 入口，使用 `onnxruntime-web` + WebGPU（回退 wasm）
- **`voxcpm-onnx/node`** — 显式 Node 入口，使用 `onnxruntime-node` + DirectML（回退 cpu）

核心管线代码通过抽象的 `OnnxBackend` 接口实现运行时无关。每个入口点提供自己的实现并重新导出相同的 `VoxCPM2` 类。

### ONNX 模型集（5 个融合模型，对应迁移文档 §3 方案A）

| # | 模型文件 | 内容 |
|---|---------|------|
| 1 | `vae_encoder.onnx` | 音频 → 潜在特征 |
| 2 | `vae_decoder.onnx` | 潜在特征 → 音频波形 |
| 3 | `encoder_lm_prefill.onnx` | feat_encoder + enc_to_lm_proj + base_lm 全量前向 + fsq + fusion_concat + residual_lm 全量前向 |
| 4 | `lm_step.onnx` | base_lm 单步 + fsq + fusion_concat + residual_lm 单步 + stop_head |
| 5 | `dit_estimator.onnx` | VoxCPMLocDiTV2 速度估计器（CFM 用） |

### 文件结构

```
src/
  index.ts                    — 默认入口：自动检测环境，从 web/node 重新导出
  web.ts                      — Web 入口：onnxruntime-web + WebGPU 后端 + VoxCPM2
  node.ts                     — Node 入口：onnxruntime-node + DirectML 后端 + VoxCPM2
  voxcpm.ts                   — VoxCPM2 推理主类（运行时无关的编排器）
  types.ts                    — 所有 TypeScript 接口/类型定义
  tokenizer.ts                — LLaMA 分词器封装（@xenova/tokenizers）
  cfm.ts                      — CFM ODE 求解器（Euler 方法）
  kv-cache.ts                 — StaticKVCache 实现
  audio.ts                    — 音频编解码工具（WAV I/O）
  onnx/
    types.ts                  — ORT 无关的 session/backend 接口
    web-backend.ts            — onnxruntime-web 实现（WebGPU → wasm 回退）
    node-backend.ts           — onnxruntime-node 实现（DirectML → cpu 回退）
```

## 实现细节

### 1. `src/types.ts` — 类型定义

将 Python Pydantic 模型映射为 TS 接口：
- `VoxCPMConfig`、`MiniCPM4Config`、`CfmConfig`、`AudioVAEConfig`
- `PromptCache`、`InferenceOptions`、`GenerateOptions`
- 张量形状类型别名

### 2. `src/onnx/types.ts` — ORT 抽象层

```typescript
interface OnnxSession {
  run(inputs: Record<string, Tensor>): Promise<Record<string, Tensor>>;
}
interface OnnxBackend {
  createSession(modelPath: string): Promise<OnnxSession>;
}
```

### 3. `src/onnx/web-backend.ts` — Web 后端

- 导入 `onnxruntime-web`
- 设置 `env.wasm.numThreads` 和 `env.wasm.proxy` 以优化性能
- 使用 `executionProviders: ['webgpu', 'wasm']` 创建 session
- 使用 ORT Web 端 Tensor 类型处理张量创建

### 4. `src/onnx/node-backend.ts` — Node 后端

- 导入 `onnxruntime-node`
- 使用 `executionProviders: ['directml', 'cpu']` 创建 session
- 处理模型文件路径解析

### 5. `src/tokenizer.ts` — 分词器

- 使用 `@xenova/tokenizers` 加载 `tokenizer.json`
- 实现 `tokenize(text): number[]`，附加特殊 token
- 实现 `maskMulticharChineseTokens()`（移植自 `model/utils.py`）

### 6. `src/kv-cache.ts` — KV 缓存

移植 `modules/minicpm4/cache.py` 中的 `StaticKVCache`：
- 预分配每层 key/value 的张量缓冲区
- `getLayerCache(idx)` → `[key, value]`
- `step()` → 返回当前位置，然后递增
- `fillCaches(kv)` → 从 prefill 输出批量填充

### 7. `src/cfm.ts` — CFM ODE 求解器

移植 `modules/locdit/unified_cfm.py` 中的 `UnifiedCFM.solve_euler()`：
- 可配置时间步数的 Euler 方法
- 带 Zero-Star 优化的 CFG（Classifier-Free Guidance）
- `optimizedScale()` 辅助函数
- Sway 采样时间调度

### 8. `src/audio.ts` — 音频工具

- WAV 文件编码/解码
- Float32Array ↔ Int16Array 转换
- 音频重采样（如需要）

### 9. `src/voxcpm.ts` — 主编排器

移植 `model/voxcpm2.py` 中的 `VoxCPM2Model._inference()` 和 `_generate_with_prompt_cache()`：

```typescript
class VoxCPM2 {
  constructor(config, backend)

  async loadModels(modelDir: string): Promise<void>
    // 通过 backend.createSession() 加载全部 5 个 ONNX 模型

  async generate(options: GenerateOptions): AsyncGenerator<Float32Array>
    // 完整管线：分词 → prefill → 自回归循环 → VAE 解码

  private async prefill(textTokens, audioFeat, textMask, audioMask): PrefillResult
    // 运行 encoder_lm_prefill 模型

  private async step(currEmbed, position): StepResult
    // 运行 lm_step 模型（带 KV 缓存）

  private async cfmSolve(mu, cond, nTimesteps, cfgValue): Float32Array
    // Euler ODE 求解循环，调用 dit_estimator

  async buildPromptCache(opts): PromptCache
    // 通过 vae_encoder 编码参考/提示音频
}
```

### 10. `src/index.ts` — 公共 API

导出 `VoxCPM2`、类型和后端工厂函数。

## 需要添加的依赖

```json
{
  "dependencies": {
    "@xenova/tokenizers": "^0.14.0"
  },
  "optionalDependencies": {
    "onnxruntime-node": "^1.21.0",
    "onnxruntime-web": "^1.21.0"
  },
  "peerDependencies": {
    "onnxruntime-node": "^1.21.0",
    "onnxruntime-web": "^1.21.0"
  }
}
```

## package.json 导出映射

```json
{
  "exports": {
    ".": {
      "types": "./dist/index.d.mts",
      "default": "./dist/index.mjs"
    },
    "./web": {
      "types": "./dist/web.d.mts",
      "default": "./dist/web.mjs"
    },
    "./node": {
      "types": "./dist/node.d.mts",
      "default": "./dist/node.mjs"
    },
    "./package.json": "./package.json"
  }
}
```

## 关键移植决策

1. **不依赖 tfjs** — 使用纯 Float32Array 操作进行 reshape/concat/slice（保持包体积小）
2. **动态导入 ORT** — 避免打包时的环境冲突
3. **基于 Generator 的 `generate()`** — 逐块 yield 音频数据，支持流式输出
4. **配置从 JSON 加载** — 模型随附 `config.json`，运行时读取

## 实现顺序

1. `types.ts` — 基础类型
2. `onnx/types.ts`、`onnx/web-backend.ts`、`onnx/node-backend.ts` — ORT 抽象层
3. `kv-cache.ts` — KV 缓存（独立，无依赖）
4. `tokenizer.ts` — 分词器封装
5. `audio.ts` — WAV 编解码
6. `cfm.ts` — CFM 求解器（依赖 onnx 类型）
7. `voxcpm.ts` — 主编排器（依赖以上所有模块）
8. `index.ts`、`web.ts`、`node.ts` — 公共导出
9. `package.json` — 添加依赖和导出映射

## 验证步骤

1. `pnpm install` — 依赖安装成功
2. `pnpm typecheck` — 无 TypeScript 错误
3. `pnpm build` — 成功生成 dist/
4. 使用 ONNX 模型手动测试（需要迁移文档 Phase 1 导出的模型）
