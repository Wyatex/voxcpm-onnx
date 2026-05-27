/**
 * Ambient type declarations for optional peer dependencies.
 *
 * These packages are dynamically imported at runtime and may not be
 * installed in all environments.  The actual types are more complex
 * but we only need minimal surface for our usage.
 */

declare module 'onnxruntime-web' {
  export const env: {
    wasm: {
      proxy: boolean
      numThreads: number
    }
  }
  export class InferenceSession {
    static create(
      path: string | ArrayBuffer,
      options?: Record<string, unknown>,
    ): Promise<InferenceSession>
    run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>
    release(): void
  }
  export class Tensor {
    constructor(type: string, data: unknown, dims: number[])
    data: unknown
    dims: number[]
    type: string
  }
}

declare module 'onnxruntime-node' {
  export class InferenceSession {
    static create(
      path: string,
      options?: Record<string, unknown>,
    ): Promise<InferenceSession>
    run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>
    release(): void
  }
  export class Tensor {
    constructor(type: string, data: unknown, dims: number[])
    data: unknown
    dims: number[]
    type: string
  }
}

declare module '@xenova/tokenizers' {
  export class Tokenizer {
    static fromPretrained(path: string): Promise<Tokenizer>
    encode(text: string): { ids: number[] }
    decode(ids: number[]): string
    vocab: Record<string, number>
  }
}
