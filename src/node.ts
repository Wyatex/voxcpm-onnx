/**
 * voxcpm-onnx/node — Explicit Node.js entry point.
 *
 * Uses onnxruntime-node with DirectML primary, CPU fallback.
 * Import this directly when you want to ensure the node backend is used
 * regardless of environment detection.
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

export { createNodeBackend } from './onnx/node-backend.js'
