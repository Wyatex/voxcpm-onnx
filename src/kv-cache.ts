/**
 * Static KV Cache for autoregressive transformer inference.
 *
 * Ported from Python `modules/minicpm4/cache.py`.
 *
 * Pre-allocates fixed-size key/value buffers per layer so the ONNX step
 * model can read/write cache slots without reallocation.
 */

export interface KVCacheLayer {
  key: Float32Array
  value: Float32Array
}

export interface KVCacheOptions {
  numLayers: number
  numKvHeads: number
  headDim: number
  maxLength: number
  batchSize?: number
}

export class StaticKVCache {
  readonly numLayers: number
  readonly numKvHeads: number
  readonly headDim: number
  readonly maxLength: number
  readonly batchSize: number

  /** Per-layer key/value buffers — shape [B, H_kv, maxLen, headDim] flattened */
  layers: KVCacheLayer[]

  /** Current write position in the cache */
  currentLength: number = 0

  constructor(options: KVCacheOptions) {
    this.numLayers = options.numLayers
    this.numKvHeads = options.numKvHeads
    this.headDim = options.headDim
    this.maxLength = options.maxLength
    this.batchSize = options.batchSize ?? 1

    const layerSize = this.batchSize * this.numKvHeads * this.maxLength * this.headDim
    this.layers = []
    for (let i = 0; i < this.numLayers; i++) {
      this.layers.push({
        key: new Float32Array(layerSize),
        value: new Float32Array(layerSize),
      })
    }
  }

  /**
   * Return the current write position and advance the pointer.
   * Use this as the position ID for `forward_step`.
   */
  step(): number {
    return this.currentLength++
  }

  /**
   * Get the key and value cache for a specific layer.
   * Returns shaped arrays with dims [B, H_kv, maxLen, headDim].
   */
  getLayerCache(layerIdx: number): { key: Float32Array; value: Float32Array; shape: readonly number[] } {
    const layer = this.layers[layerIdx]
    return {
      key: layer.key,
      value: layer.value,
      shape: [this.batchSize, this.numKvHeads, this.maxLength, this.headDim],
    }
  }

  /**
   * Bulk-fill the cache from prefill output.
   *
   * The prefill ONNX model returns concatenated KV tensors for all layers.
   * This method distributes them into per-layer buffers.
   *
   * @param kvPairs  Array of {key, value} per layer from prefill output.
   */
  fillCaches(kvPairs: Array<{ key: Float32Array; value: Float32Array }>) {
    for (let i = 0; i < Math.min(kvPairs.length, this.numLayers); i++) {
      this.layers[i].key.set(kvPairs[i].key)
      this.layers[i].value.set(kvPairs[i].value)
    }
    // Set current length from the sequence dimension of the key cache
    if (kvPairs.length > 0 && kvPairs[0].key.length > 0) {
      const layerSize = this.batchSize * this.numKvHeads * this.headDim
      this.currentLength = Math.floor(kvPairs[0].key.length / layerSize)
    }
  }

  /**
   * Reset the cache to empty state (all zeros, position at 0).
   */
  reset() {
    for (const layer of this.layers) {
      layer.key.fill(0)
      layer.value.fill(0)
    }
    this.currentLength = 0
  }
}

/**
 * Build input tensors for the step model from the current KV cache state.
 *
 * Returns a flat record of named tensors ready to feed into ONNX:
 *   { "key_cache_0": ..., "value_cache_0": ..., "key_cache_1": ..., ... }
 */
export function buildKVCacheInputs(
  cache: StaticKVCache,
): Record<string, { data: Float32Array; shape: readonly number[] }> {
  const inputs: Record<string, { data: Float32Array; shape: readonly number[] }> = {}
  for (let i = 0; i < cache.numLayers; i++) {
    const lc = cache.getLayerCache(i)
    inputs[`key_cache_${i}`] = { data: lc.key, shape: lc.shape }
    inputs[`value_cache_${i}`] = { data: lc.value, shape: lc.shape }
  }
  return inputs
}

/**
 * Update the KV cache from step model outputs.
 */
export function updateKVCacheFromOutputs(
  cache: StaticKVCache,
  outputs: Record<string, Float32Array>,
) {
  for (let i = 0; i < cache.numLayers; i++) {
    const k = outputs[`key_cache_${i}`]
    const v = outputs[`value_cache_${i}`]
    if (k) cache.layers[i].key.set(k)
    if (v) cache.layers[i].value.set(v)
  }
}
