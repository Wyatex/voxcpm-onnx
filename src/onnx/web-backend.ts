/**
 * onnxruntime-web backend with WebGPU primary, WASM fallback.
 *
 * This module dynamically imports `onnxruntime-web` so it is never bundled
 * into Node.js builds.  Call `createWebBackend()` to obtain an `OnnxBackend`.
 */

import type { OnnxBackend, OnnxBackendOptions, OnnxSession, OnnxTensor, TensorType } from './types.js'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let ortWeb: any

async function getOrt() {
  if (!ortWeb) {
    ortWeb = await import('onnxruntime-web')
    // Enable proxy worker for better perf in browsers that support it
    if (typeof ortWeb.env.wasm !== 'undefined') {
      ortWeb.env.wasm.proxy = true
    }
  }
  return ortWeb
}

// ---------------------------------------------------------------------------
// Tensor conversion
// ---------------------------------------------------------------------------

function toOrtTensor(t: OnnxTensor): any {
  const ort = ortWeb!
  return new ort.Tensor(t.type as any, t.data as any, [...t.dims])
}

function fromOrtTensor(t: any): OnnxTensor {
  return {
    data: t.data as Float32Array,
    dims: t.dims as number[],
    type: t.type as TensorType,
  }
}

// ---------------------------------------------------------------------------
// WebSession
// ---------------------------------------------------------------------------

class WebSession implements OnnxSession {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  constructor(private session: any) {}

  async run(feeds: Record<string, OnnxTensor>): Promise<Record<string, OnnxTensor>> {
    const ortFeeds: Record<string, any> = {}
    for (const [k, v] of Object.entries(feeds)) {
      ortFeeds[k] = toOrtTensor(v)
    }
    const results = await this.session.run(ortFeeds)
    const out: Record<string, OnnxTensor> = {}
    for (const [k, v] of Object.entries(results)) {
      out[k] = fromOrtTensor(v)
    }
    return out
  }

  dispose() {
    this.session.release()
  }
}

// ---------------------------------------------------------------------------
// WebBackend
// ---------------------------------------------------------------------------

class WebBackend implements OnnxBackend {
  async createSession(
    modelPath: string | ArrayBuffer,
    options?: OnnxBackendOptions,
  ): Promise<OnnxSession> {
    const ort = await getOrt()
    const providers = options?.executionProviders ?? ['webgpu', 'wasm']
    const session = await ort.InferenceSession.create(modelPath, {
      executionProviders: providers,
    })
    return new WebSession(session)
  }
}

/**
 * Create the onnxruntime-web backend.
 *
 * @example
 * ```ts
 * const backend = await createWebBackend()
 * const session = await backend.createSession('/models/vae_encoder.onnx')
 * ```
 */
export async function createWebBackend(): Promise<OnnxBackend> {
  await getOrt()
  return new WebBackend()
}
