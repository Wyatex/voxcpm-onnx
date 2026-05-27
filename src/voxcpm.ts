/**
 * VoxCPM2 — Main TTS inference orchestrator.
 *
 * Ported from Python `model/voxcpm2.py`.
 *
 * Orchestrates the full text-to-speech pipeline:
 *   text → tokenize → prefill → autoregressive loop → CFM solver → VAE decode → audio
 *
 * All ONNX model execution goes through the abstract `OnnxBackend` interface
 * so this code is runtime-agnostic (works with both web and node backends).
 */

import type { OnnxBackend, OnnxSession } from './onnx/types.js'
import { float32Tensor, int32Tensor } from './onnx/types.js'
import type {
  VoxCPMConfig,
  GenerateOptions,
  PromptCache,
  PrefillResult,
  StepResult,
  RawModelConfig,
} from './types.js'
import { SpecialTokens } from './types.js'
import { VoxCPMTokenizer } from './tokenizer.js'
import { StaticKVCache, buildKVCacheInputs, updateKVCacheFromOutputs } from './kv-cache.js'
import { cfmSolve } from './cfm.js'
import {
  resample,
  padToChunkSize,
  concatFloat32,
} from './audio.js'

// ---------------------------------------------------------------------------
// Model sessions bundle
// ---------------------------------------------------------------------------

interface ModelSessions {
  vaeEncoder: OnnxSession
  vaeDecoder: OnnxSession
  prefill: OnnxSession
  step: OnnxSession
  ditEstimator: OnnxSession
}

// ---------------------------------------------------------------------------
// VoxCPM2
// ---------------------------------------------------------------------------

export interface VoxCPM2Options {
  /** ONNX model backend (web or node) */
  backend: OnnxBackend
  /** Path/URL to the directory containing ONNX models + config.json + tokenizer.json */
  modelDir: string
}

export class VoxCPM2 {
  private backend: OnnxBackend
  private modelDir: string
  private config!: VoxCPMConfig
  private tokenizer!: VoxCPMTokenizer
  private sessions!: ModelSessions
  private baseKvCache!: StaticKVCache
  private residualKvCache!: StaticKVCache
  private loaded = false

  constructor(options: VoxCPM2Options) {
    this.backend = options.backend
    this.modelDir = options.modelDir.replace(/[/\\]$/, '')
  }

  // -----------------------------------------------------------------------
  // Model loading
  // -----------------------------------------------------------------------

  /**
   * Load all ONNX models and the tokenizer.
   * Must be called before `generate()`.
   */
  async loadModels(): Promise<void> {
    const base = this.modelDir

    // Load config
    const configJson = await this.fetchText(`${base}/config.json`)
    this.config = parseConfig(JSON.parse(configJson))

    // Load tokenizer
    this.tokenizer = await VoxCPMTokenizer.fromFile(`${base}/tokenizer.json`)

    // Load ONNX models
    const [vaeEncoder, vaeDecoder, prefill, step, ditEstimator] = await Promise.all([
      this.backend.createSession(`${base}/vae_encoder.onnx`),
      this.backend.createSession(`${base}/vae_decoder.onnx`),
      this.backend.createSession(`${base}/encoder_lm_prefill.onnx`),
      this.backend.createSession(`${base}/lm_step.onnx`),
      this.backend.createSession(`${base}/dit_estimator.onnx`),
    ])

    this.sessions = { vaeEncoder, vaeDecoder, prefill, step, ditEstimator }

    // Initialize KV caches
    const lmCfg = this.config.lm_config
    const cacheOpts = {
      numLayers: lmCfg.num_hidden_layers,
      numKvHeads: lmCfg.num_key_value_heads,
      headDim: Math.floor(lmCfg.hidden_size / lmCfg.num_attention_heads),
      maxLength: this.config.max_length,
    }
    this.baseKvCache = new StaticKVCache(cacheOpts)
    this.residualKvCache = new StaticKVCache({
      ...cacheOpts,
      numLayers: this.config.residual_lm_num_layers,
    })

    this.loaded = true
  }

  // -----------------------------------------------------------------------
  // Audio encoding (VAE)
  // -----------------------------------------------------------------------

  /**
   * Encode raw audio waveform through the VAE encoder.
   *
   * @param audio     Raw audio samples as Float32Array.
   * @param sampleRate Sample rate of the input audio.
   * @returns         Audio features — Float32Array of shape [T, P, D].
   */
  async encodeAudio(audio: Float32Array, sampleRate: number): Promise<{ data: Float32Array; shape: readonly number[] }> {
    this.ensureLoaded()

    const vaeConfig = this.config.audio_vae_config
    const encodeSr = vaeConfig?.sample_rate ?? 16000
    const patchSize = this.config.patch_size

    // Resample to VAE's expected sample rate
    let processed = audio
    if (sampleRate !== encodeSr) {
      processed = resample(audio, sampleRate, encodeSr)
    }

    // Pad to chunk boundary
    const encoderRates = vaeConfig?.encoder_rates ?? [2, 5, 8, 8]
    const chunkSize = encoderRates.reduce((a, b) => a * b, 1)
    const patchLen = patchSize * chunkSize
    processed = padToChunkSize(processed, patchLen, true)

    // Run VAE encoder
    const result = await this.sessions.vaeEncoder.run({
      audio: float32Tensor(processed, [1, 1, processed.length]),
    })

    const z = result.z!.data as Float32Array
    const zDims = result.z!.dims as number[]
    // z shape: [1, D, T']
    // Reshape to [T', P, D] — but actually z is [1, D, T'] and we need
    // to reshape to [T', patch_size, D] by treating consecutive D values
    // as patches of size P
    const tPrime = zDims[2]
    const d = zDims[1]
    // z is [1, D, T'] -> data is D * T' in row-major
    // We want [T', P, D] where T' = tPrime / patchSize... actually
    // the Python code does: feat.view(latent_dim, -1, patch_size).permute(1, 2, 0)
    // So from [D, T'/P, P] -> [T'/P, P, D]
    const numPatches = tPrime
    const reshaped = new Float32Array(numPatches * patchSize * d)
    for (let t = 0; t < numPatches; t++) {
      for (let p = 0; p < patchSize; p++) {
        for (let dd = 0; dd < d; dd++) {
          // source: z[0, dd, t*patchSize + p]
          const srcIdx = dd * tPrime + t * patchSize + p
          // dest: [t, p, dd]
          const dstIdx = t * patchSize * d + p * d + dd
          reshaped[dstIdx] = z[srcIdx]
        }
      }
    }

    return {
      data: reshaped,
      shape: [numPatches, patchSize, d],
    }
  }

  /**
   * Decode latent features back to audio through the VAE decoder.
   *
   * @param z     Latent features — [1, D, T'] (transposed).
   * @returns     Audio waveform as Float32Array.
   */
  async decodeAudio(z: Float32Array, zShape: readonly number[]): Promise<Float32Array> {
    this.ensureLoaded()

    const result = await this.sessions.vaeDecoder.run({
      z: float32Tensor(z, zShape),
    })

    return result.audio!.data as Float32Array
  }

  // -----------------------------------------------------------------------
  // Prompt cache
  // -----------------------------------------------------------------------

  /**
   * Build a prompt cache for subsequent generation calls.
   *
   * Supports:
   * - Reference only (voice cloning)
   * - Prompt text + audio (continuation)
   * - Both (ref_continuation)
   */
  async buildPromptCache(options: {
    promptText?: string
    promptAudio?: Float32Array
    promptAudioSampleRate?: number
    referenceAudio?: Float32Array
    referenceAudioSampleRate?: number
  }): Promise<PromptCache> {
    const cache: PromptCache = { mode: 'zero_shot' }

    if (options.referenceAudio) {
      const sr = options.referenceAudioSampleRate ?? 48000
      const feat = await this.encodeAudio(options.referenceAudio, sr)
      cache.refAudioFeat = feat.data
      cache.refAudioFeatShape = feat.shape
      cache.mode = 'reference'
    }

    if (options.promptAudio && options.promptText !== undefined) {
      const sr = options.promptAudioSampleRate ?? 48000
      const feat = await this.encodeAudio(options.promptAudio, sr)
      cache.audioFeat = feat.data
      cache.audioFeatShape = feat.shape
      cache.promptText = options.promptText
      cache.mode = cache.mode === 'reference' ? 'ref_continuation' : 'continuation'
    }

    return cache
  }

  // -----------------------------------------------------------------------
  // Generation
  // -----------------------------------------------------------------------

  /**
   * Generate speech audio from text.
   *
   * @returns Float32Array of audio samples at the model's output sample rate.
   */
  async generate(options: GenerateOptions): Promise<Float32Array> {
    this.ensureLoaded()

    const {
      targetText,
      promptCache = null,
      minLen = 2,
      maxLen = 2000,
      inferenceTimesteps = 10,
      cfgValue = 2.0,
    } = options

    // Build input tensors from text and prompt cache
    const input = this.buildInputTensors(targetText, promptCache)

    // Run prefill
    const prefillResult = await this.prefill(
      input.textTokens, input.textMask, input.audioFeat, input.audioMask,
      input.audioFeatShape,
    )

    // Autoregressive loop
    const patchSize = this.config.patch_size
    const featDim = this.config.feat_dim
    const predFeats: Float32Array[] = []

    let lmHidden = prefillResult.lmHidden
    const lmHiddenShape = prefillResult.lmHiddenShape
    let residualHidden = prefillResult.residualHidden

    // Initial condition: last frame of input audio features
    let prefixFeatCond = this.extractLastFrame(input.audioFeat, input.audioFeatShape)

    for (let i = 0; i < maxLen; i++) {
      // Project to DiT hidden
      const ditHidden = this.projectToDit(lmHidden, lmHiddenShape, residualHidden)

      // CFM solver
      const predFeat = await cfmSolve({
        estimator: this.sessions.ditEstimator,
        mu: ditHidden,
        muShape: [1, this.config.dit_config.hidden_dim * 2],
        cond: prefixFeatCond,
        condShape: [1, featDim, patchSize],
        nTimesteps: inferenceTimesteps,
        featDim,
        patchSize,
        cfgValue,
      })

      // Run LM step (step model handles feat_encoder internally in fused design)
      const stepResult = await this.runStep(predFeat, [1, patchSize, featDim])

      predFeats.push(predFeat)
      prefixFeatCond = predFeat

      // Check stop condition
      const stopLogits = stepResult.stopLogits
      const stopFlag = stopLogits[1] > stopLogits[0] ? 1 : 0
      if (i > minLen && stopFlag === 1) {
        break
      }

      lmHidden = stepResult.lmHidden
      residualHidden = stepResult.residualHidden
    }

    // Concatenate predicted features → [1, D, T']
    const allFeats = this.concatPredFeats(predFeats, featDim, patchSize)

    // VAE decode
    const audio = await this.decodeAudio(allFeats.data, allFeats.shape)

    return audio
  }

  // -----------------------------------------------------------------------
  // Internal: Prefill
  // -----------------------------------------------------------------------

  private async prefill(
    textTokens: Int32Array,
    textMask: Int32Array,
    audioFeat: Float32Array,
    audioMask: Int32Array,
    audioFeatShape: readonly number[],
  ): Promise<PrefillResult> {
    const scaleEmb = this.config.lm_config.use_mup ? this.config.lm_config.scale_emb : 1.0

    const result = await this.sessions.prefill.run({
      text_tokens: int32Tensor(textTokens, [1, textTokens.length]),
      text_mask: int32Tensor(textMask, [1, textMask.length]),
      audio_feat: float32Tensor(audioFeat, [1, ...audioFeatShape]),
      audio_mask: int32Tensor(audioMask, [1, audioMask.length]),
      scale_emb: float32Tensor([scaleEmb], [1]),
    })

    return {
      lmHidden: result.lm_hidden!.data as Float32Array,
      lmHiddenShape: result.lm_hidden!.dims as number[],
      residualHidden: result.residual_hidden!.data as Float32Array,
      residualHiddenShape: result.residual_hidden!.dims as number[],
      featEmbed: result.feat_embed!.data as Float32Array,
      featEmbedShape: result.feat_embed!.dims as number[],
    }
  }

  // -----------------------------------------------------------------------
  // Internal: LM Step
  // -----------------------------------------------------------------------

  private async runStep(
    predFeat: Float32Array,
    predFeatShape: readonly number[],
  ): Promise<StepResult> {
    // Build step inputs: current embed + position + KV caches
    const pos = this.baseKvCache.step()
    this.residualKvCache.step()

    const kvInputs = buildKVCacheInputs(this.baseKvCache)
    const resKvInputs = buildKVCacheInputs(this.residualKvCache)

    // Add prefix to residual KV inputs
    const allKvInputs: Record<string, { data: Float32Array; shape: readonly number[] }> = {}
    for (const [k, v] of Object.entries(kvInputs)) {
      allKvInputs[`base_${k}`] = v
    }
    for (const [k, v] of Object.entries(resKvInputs)) {
      allKvInputs[`res_${k}`] = v
    }

    const feeds: Record<string, import('./onnx/types.js').OnnxTensor> = {
      curr_embed: float32Tensor(predFeat, predFeatShape),
      position: int32Tensor([pos], [1]),
    }
    for (const [k, v] of Object.entries(allKvInputs)) {
      feeds[k] = float32Tensor(v.data, v.shape)
    }

    const result = await this.sessions.step.run(feeds)

    // Update KV caches
    const baseKvOutputs: Record<string, Float32Array> = {}
    const resKvOutputs: Record<string, Float32Array> = {}
    for (const [k, v] of Object.entries(result)) {
      if (k.startsWith('base_key_cache_') || k.startsWith('base_value_cache_')) {
        baseKvOutputs[k.replace('base_', '')] = v.data as Float32Array
      } else if (k.startsWith('res_key_cache_') || k.startsWith('res_value_cache_')) {
        resKvOutputs[k.replace('res_', '')] = v.data as Float32Array
      }
    }
    updateKVCacheFromOutputs(this.baseKvCache, baseKvOutputs)
    updateKVCacheFromOutputs(this.residualKvCache, resKvOutputs)

    return {
      lmHidden: result.lm_hidden!.data as Float32Array,
      lmHiddenShape: result.lm_hidden!.dims as number[],
      residualHidden: result.residual_hidden!.data as Float32Array,
      residualHiddenShape: result.residual_hidden!.dims as number[],
      featEmbed: result.feat_embed!.data as Float32Array,
      featEmbedShape: result.feat_embed!.dims as number[],
      stopLogits: result.stop_logits!.data as Float32Array,
    }
  }

  // -----------------------------------------------------------------------
  // Internal: Project LM hidden → DiT conditioning
  // -----------------------------------------------------------------------

  private projectToDit(
    lmHidden: Float32Array,
    lmHiddenShape: readonly number[],
    residualHidden: Float32Array,
  ): Float32Array {
    // In the fused step model, lm_to_dit_proj and res_to_dit_proj are internal.
    // When using separate models, this would be:
    //   dit1 = lm_to_dit_proj(lm_hidden)
    //   dit2 = res_to_dit_proj(residual_hidden)
    //   return cat(dit1, dit2)
    // Since our step model outputs include the projected hidden,
    // we just concatenate lm_hidden and residual_hidden.
    // The dit_estimator expects mu = [B, 2*H_dit].
    const h = lmHidden.length
    const combined = new Float32Array(h * 2)
    combined.set(lmHidden, 0)
    combined.set(residualHidden, h)
    return combined
  }

  // -----------------------------------------------------------------------
  // Internal: Build input tensors from text and prompt cache
  // -----------------------------------------------------------------------

  private buildInputTensors(
    targetText: string,
    promptCache: PromptCache | null,
  ): {
    textTokens: Int32Array
    textMask: Int32Array
    audioFeat: Float32Array
    audioMask: Int32Array
    audioFeatShape: readonly number[]
  } {
    const patchSize = this.config.patch_size
    const featDim = this.config.feat_dim
    const mode = promptCache?.mode ?? 'zero_shot'

    let text: string
    let textTokensArr: number[]
    let audioFeatArr: Float32Array
    let audioFeatShapeArr: number[]
    let textMaskArr: number[]
    let audioMaskArr: number[]

    if (mode === 'reference' && promptCache?.refAudioFeat) {
      // Reference-only mode
      text = targetText
      textTokensArr = this.tokenizer.tokenizeWithAudioStart(text)
      const textLen = textTokensArr.length

      // Build ref prefix: [ref_start, ...ref_zeros, ref_end]
      const refFeatShape = promptCache.refAudioFeatShape!
      const refLen = refFeatShape[0]
      const refTokens = [
        SpecialTokens.refAudioStart,
        ...new Array(refLen).fill(0),
        SpecialTokens.refAudioEnd,
      ]
      const zeroPad = new Float32Array(patchSize * featDim)

      // ref feats: [zero, ref_feat, zero]
      const refFeatsParts: Float32Array[] = [zeroPad]
      for (let i = 0; i < refLen; i++) {
        const start = i * patchSize * featDim
        refFeatsParts.push(promptCache.refAudioFeat.slice(start, start + patchSize * featDim))
      }
      refFeatsParts.push(zeroPad)

      textTokensArr = [...refTokens, ...textTokensArr]
      const textPadFeat = new Float32Array(textLen * patchSize * featDim)

      audioFeatArr = concatFloat32([...refFeatsParts, textPadFeat])
      audioFeatShapeArr = [refTokens.length + textLen, patchSize, featDim]

      textMaskArr = [
        ...new Array(refTokens.length).fill(0),
        ...new Array(textLen).fill(1),
      ]
      audioMaskArr = [
        0, ...new Array(refLen).fill(1), 0,
        ...new Array(textLen).fill(0),
      ]
    } else if (mode === 'ref_continuation' && promptCache?.refAudioFeat && promptCache?.audioFeat) {
      // Reference + continuation
      const promptText = promptCache.promptText ?? ''
      text = promptText + targetText
      textTokensArr = this.tokenizer.tokenizeWithAudioStart(text)
      const textLen = textTokensArr.length

      const refFeatShape = promptCache.refAudioFeatShape!
      const refLen = refFeatShape[0]
      const promptFeatShape = promptCache.audioFeatShape!
      const promptLen = promptFeatShape[0]

      const refTokens = [
        SpecialTokens.refAudioStart,
        ...new Array(refLen).fill(0),
        SpecialTokens.refAudioEnd,
      ]
      const zeroPad = new Float32Array(patchSize * featDim)

      const refFeatsParts: Float32Array[] = [zeroPad]
      for (let i = 0; i < refLen; i++) {
        const start = i * patchSize * featDim
        refFeatsParts.push(promptCache.refAudioFeat.slice(start, start + patchSize * featDim))
      }
      refFeatsParts.push(zeroPad)

      const promptPadToken = new Array(promptLen).fill(0)
      const textPadFeat = new Float32Array(textLen * patchSize * featDim)

      textTokensArr = [...refTokens, ...textTokensArr, ...promptPadToken]
      audioFeatArr = concatFloat32([...refFeatsParts, textPadFeat, promptCache.audioFeat])
      audioFeatShapeArr = [refTokens.length + textLen + promptLen, patchSize, featDim]

      textMaskArr = [
        ...new Array(refTokens.length).fill(0),
        ...new Array(textLen).fill(1),
        ...new Array(promptLen).fill(0),
      ]
      audioMaskArr = [
        0, ...new Array(refLen).fill(1), 0,
        ...new Array(textLen).fill(0),
        ...new Array(promptLen).fill(1),
      ]
    } else if (mode === 'continuation' && promptCache?.audioFeat) {
      // Continuation-only
      const promptText = promptCache.promptText ?? ''
      text = promptText + targetText
      textTokensArr = this.tokenizer.tokenizeWithAudioStart(text)
      const textLen = textTokensArr.length

      const promptFeatShape = promptCache.audioFeatShape!
      const promptLen = promptFeatShape[0]

      const promptPadToken = new Array(promptLen).fill(0)
      const textPadFeat = new Float32Array(textLen * patchSize * featDim)

      textTokensArr = [...textTokensArr, ...promptPadToken]
      audioFeatArr = concatFloat32([textPadFeat, promptCache.audioFeat])
      audioFeatShapeArr = [textLen + promptLen, patchSize, featDim]

      textMaskArr = [...new Array(textLen).fill(1), ...new Array(promptLen).fill(0)]
      audioMaskArr = [...new Array(textLen).fill(0), ...new Array(promptLen).fill(1)]
    } else {
      // Zero-shot mode
      text = targetText
      textTokensArr = this.tokenizer.tokenizeWithAudioStart(text)
      const textLen = textTokensArr.length

      audioFeatArr = new Float32Array(textLen * patchSize * featDim)
      audioFeatShapeArr = [textLen, patchSize, featDim]
      textMaskArr = new Array(textLen).fill(1)
      audioMaskArr = new Array(textLen).fill(0)
    }

    return {
      textTokens: new Int32Array(textTokensArr),
      textMask: new Int32Array(textMaskArr),
      audioFeat: audioFeatArr,
      audioMask: new Int32Array(audioMaskArr),
      audioFeatShape: audioFeatShapeArr,
    }
  }

  // -----------------------------------------------------------------------
  // Internal: Helpers
  // -----------------------------------------------------------------------

  private extractLastFrame(
    audioFeat: Float32Array,
    shape: readonly number[],
  ): Float32Array {
    const [t, p, d] = shape
    const frameSize = p * d
    const start = (t - 1) * frameSize
    return audioFeat.slice(start, start + frameSize)
  }

  private concatPredFeats(
    feats: Float32Array[],
    featDim: number,
    patchSize: number,
  ): { data: Float32Array; shape: readonly number[] } {
    // Each feat is [P, D], we want [1, D, T*P]
    const numFrames = feats.length
    const totalPatches = numFrames * patchSize
    const result = new Float32Array(featDim * totalPatches)

    for (let i = 0; i < numFrames; i++) {
      const feat = feats[i]
      // feat is [P, D] -> transpose to [D, P] and place at offset
      for (let p = 0; p < patchSize; p++) {
        for (let d = 0; d < featDim; d++) {
          const srcIdx = p * featDim + d
          const dstIdx = d * totalPatches + i * patchSize + p
          result[dstIdx] = feat[srcIdx]
        }
      }
    }

    return {
      data: result,
      shape: [1, featDim, totalPatches],
    }
  }

  private async fetchText(url: string): Promise<string> {
    if (typeof globalThis.fetch !== 'undefined') {
      const resp = await fetch(url)
      if (!resp.ok) throw new Error(`Failed to fetch ${url}: ${resp.status}`)
      return resp.text()
    }
    // Node.js fallback
    const { readFile } = await import('node:fs/promises')
    const { resolve } = await import('node:path')
    return readFile(resolve(url), 'utf-8')
  }

  private ensureLoaded() {
    if (!this.loaded) {
      throw new Error('VoxCPM2: models not loaded. Call loadModels() first.')
    }
  }
}

// ---------------------------------------------------------------------------
// Config parser
// ---------------------------------------------------------------------------

function parseConfig(raw: RawModelConfig): VoxCPMConfig {
  const lmConfig = raw.lm_config as any
  const encoderConfig = raw.encoder_config as any
  const ditConfig = raw.dit_config as any
  const audioVaeConfig = raw.audio_vae_config as any

  return {
    lm_config: {
      bos_token_id: lmConfig.bos_token_id ?? 2,
      eos_token_id: lmConfig.eos_token_id ?? 2,
      hidden_size: lmConfig.hidden_size,
      intermediate_size: lmConfig.intermediate_size,
      max_position_embeddings: lmConfig.max_position_embeddings ?? 4096,
      num_attention_heads: lmConfig.num_attention_heads,
      num_hidden_layers: lmConfig.num_hidden_layers,
      num_key_value_heads: lmConfig.num_key_value_heads ?? lmConfig.num_attention_heads,
      rms_norm_eps: lmConfig.rms_norm_eps ?? 1e-6,
      rope_scaling: lmConfig.rope_scaling ?? { type: '', long_factor: [], short_factor: [], original_max_position_embeddings: 0 },
      vocab_size: lmConfig.vocab_size ?? 32000,
      use_mup: lmConfig.use_mup ?? true,
      scale_emb: lmConfig.scale_emb ?? 1.0,
      dim_model_base: lmConfig.dim_model_base ?? 128,
      scale_depth: lmConfig.scale_depth ?? 1.0,
      rope_theta: lmConfig.rope_theta ?? 10000,
      kv_channels: lmConfig.kv_channels ?? null,
      no_rope: lmConfig.no_rope ?? false,
    },
    patch_size: raw.patch_size ?? 4,
    feat_dim: raw.feat_dim ?? 64,
    residual_lm_num_layers: raw.residual_lm_num_layers ?? 8,
    residual_lm_no_rope: raw.residual_lm_no_rope ?? false,
    scalar_quantization_latent_dim: raw.scalar_quantization_latent_dim ?? 512,
    scalar_quantization_scale: raw.scalar_quantization_scale ?? 9,
    encoder_config: {
      hidden_dim: encoderConfig?.hidden_dim ?? 1024,
      ffn_dim: encoderConfig?.ffn_dim ?? 4096,
      num_heads: encoderConfig?.num_heads ?? 16,
      num_layers: encoderConfig?.num_layers ?? 4,
      kv_channels: encoderConfig?.kv_channels ?? null,
    },
    dit_config: {
      hidden_dim: ditConfig?.hidden_dim ?? 1024,
      ffn_dim: ditConfig?.ffn_dim ?? 4096,
      num_heads: ditConfig?.num_heads ?? 16,
      num_layers: ditConfig?.num_layers ?? 4,
      kv_channels: ditConfig?.kv_channels ?? null,
      dit_mean_mode: ditConfig?.dit_mean_mode ?? false,
      cfm_config: ditConfig?.cfm_config ?? {
        sigma_min: 1e-6,
        solver: 'euler',
        t_scheduler: 'log-norm',
        training_cfg_rate: 0.1,
        inference_cfg_rate: 1.0,
        reg_loss_type: 'l1',
        ratio_r_neq_t_range: [0.25, 0.75],
        noise_cond_prob_range: [0.0, 0.0],
        noise_cond_scale: 0.0,
      },
    },
    audio_vae_config: audioVaeConfig ? {
      encoder_dim: audioVaeConfig.encoder_dim ?? 128,
      encoder_rates: audioVaeConfig.encoder_rates ?? [2, 5, 8, 8],
      latent_dim: audioVaeConfig.latent_dim ?? 64,
      decoder_dim: audioVaeConfig.decoder_dim ?? 2048,
      decoder_rates: audioVaeConfig.decoder_rates ?? [8, 6, 5, 2, 2, 2],
      depthwise: audioVaeConfig.depthwise ?? true,
      sample_rate: audioVaeConfig.sample_rate ?? 16000,
      out_sample_rate: audioVaeConfig.out_sample_rate ?? 48000,
      use_noise_block: audioVaeConfig.use_noise_block ?? false,
      sr_bin_boundaries: audioVaeConfig.sr_bin_boundaries ?? null,
      cond_type: audioVaeConfig.cond_type ?? 'scale_bias',
      cond_dim: audioVaeConfig.cond_dim ?? 128,
      cond_out_layer: audioVaeConfig.cond_out_layer ?? false,
    } : null,
    max_length: raw.max_length ?? 8192,
    device: raw.device ?? 'cpu',
    dtype: raw.dtype ?? 'float32',
  }
}
