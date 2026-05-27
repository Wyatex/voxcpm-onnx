/**
 * Runtime-agnostic ONNX abstraction layer.
 *
 * Both onnxruntime-web and onnxruntime-node implement the same logical
 * session interface.  This module defines the minimal surface the rest of
 * the library depends on so the core code never imports ORT directly.
 */

// ---------------------------------------------------------------------------
// Tensor (minimal subset shared by both ORT backends)
// ---------------------------------------------------------------------------

/** Supported element types for ONNX tensors */
export type TensorType = 'float32' | 'float64' | 'int32' | 'int64' | 'uint8' | 'bool'

export interface OnnxTensor {
  readonly data: Float32Array | Int32Array | BigInt64Array | Uint8Array
  readonly dims: readonly number[]
  readonly type: TensorType
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

export interface OnnxSession {
  /**
   * Run inference on the session.
   *
   * @param feeds  Input tensors keyed by input name.
   * @returns      Output tensors keyed by output name.
   */
  run(feeds: Record<string, OnnxTensor>): Promise<Record<string, OnnxTensor>>

  /** Release native resources held by the session. */
  dispose(): void
}

// ---------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------

export interface OnnxBackendOptions {
  /** Execution providers in priority order, e.g. ['webgpu', 'wasm'] */
  executionProviders: string[]
}

export interface OnnxBackend {
  /**
   * Create an inference session from an ONNX model file.
   *
   * @param modelPath  Path (Node) or URL/ArrayBuffer (Web) to the .onnx file.
   * @param options    Backend-specific options.
   */
  createSession(
    modelPath: string | ArrayBuffer,
    options?: OnnxBackendOptions,
  ): Promise<OnnxSession>
}

// ---------------------------------------------------------------------------
// Helpers to build tensors from plain JS data
// ---------------------------------------------------------------------------

export function float32Tensor(data: Float32Array | number[], dims: readonly number[]): OnnxTensor {
  return {
    data: data instanceof Float32Array ? data : new Float32Array(data),
    dims,
    type: 'float32',
  }
}

export function int32Tensor(data: Int32Array | number[], dims: readonly number[]): OnnxTensor {
  return {
    data: data instanceof Int32Array ? data : new Int32Array(data),
    dims,
    type: 'int32',
  }
}

export function int64Tensor(data: BigInt64Array | number[], dims: readonly number[]): OnnxTensor {
  if (data instanceof BigInt64Array) {
    return { data, dims, type: 'int64' }
  }
  const buf = new BigInt64Array(data.length)
  for (let i = 0; i < data.length; i++) buf[i] = BigInt(data[i])
  return { data: buf, dims, type: 'int64' }
}
