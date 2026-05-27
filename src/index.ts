/**
 * voxcpm-onnx — Default entry point.
 *
 * Auto-detects the runtime environment and loads the appropriate ORT backend.
 * - In Node.js → onnxruntime-node + DirectML
 * - In Browser → onnxruntime-web + WebGPU
 */

export { VoxCPM2 } from './voxcpm.js'
export type { VoxCPM2Options } from './voxcpm.js'
export type {
  VoxCPMConfig,
  MiniCPM4Config,
  CfmConfig,
  AudioVAEConfig,
  PromptCache,
  PromptCacheMode,
  GenerateOptions,
  ShapedArray,
} from './types.js'
export type { OnnxBackend, OnnxSession, OnnxTensor } from './onnx/types.js'
export { float32Tensor, int32Tensor, int64Tensor } from './onnx/types.js'
export { VoxCPMTokenizer } from './tokenizer.js'
export { encodeWav, decodeWav } from './audio.js'

import type { OnnxBackend } from './onnx/types.js'

/**
 * Create the best available ONNX backend for the current environment.
 *
 * - Node.js: uses onnxruntime-node with DirectML → CPU fallback
 * - Browser: uses onnxruntime-web with WebGPU → WASM fallback
 */
export async function createDefaultBackend(): Promise<OnnxBackend> {
  const isNode = typeof globalThis.process !== 'undefined'
    && typeof globalThis.process.versions?.node === 'string'

  if (isNode) {
    const { createNodeBackend } = await import('./onnx/node-backend.js')
    return createNodeBackend()
  } else {
    const { createWebBackend } = await import('./onnx/web-backend.js')
    return createWebBackend()
  }
}
