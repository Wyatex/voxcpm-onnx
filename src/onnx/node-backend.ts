/**
 * onnxruntime-node backend with DirectML primary, CPU fallback.
 *
 * This module dynamically imports `onnxruntime-node` so it is never bundled
 * into browser builds.  Call `createNodeBackend()` to obtain an `OnnxBackend`.
 */

import type { OnnxBackend, OnnxBackendOptions, OnnxSession, OnnxTensor, TensorType } from './types.js'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let ortNode: any

async function getOrt() {
  if (!ortNode) {
    ortNode = await import('onnxruntime-node')
  }
  return ortNode
}

// ---------------------------------------------------------------------------
// Tensor conversion
// ---------------------------------------------------------------------------

function toOrtTensor(t: OnnxTensor): any {
  const ort = ortNode!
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
// NodeSession
// ---------------------------------------------------------------------------

class NodeSession implements OnnxSession {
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
// NodeBackend
// ---------------------------------------------------------------------------

class NodeBackend implements OnnxBackend {
  async createSession(
    modelPath: string | ArrayBuffer,
    options?: OnnxBackendOptions,
  ): Promise<OnnxSession> {
    const ort = await getOrt()
    const providers = options?.executionProviders ?? ['directml', 'cpu']
    const session = await ort.InferenceSession.create(modelPath, {
      executionProviders: providers,
    })
    return new NodeSession(session)
  }
}

/**
 * Create the onnxruntime-node backend.
 *
 * @example
 * ```ts
 * const backend = await createNodeBackend()
 * const session = await backend.createSession('./models/vae_encoder.onnx')
 * ```
 */
export async function createNodeBackend(): Promise<OnnxBackend> {
  await getOrt()
  return new NodeBackend()
}
