// ---------------------------------------------------------------------------
// RopeScalingConfig
// ---------------------------------------------------------------------------

export interface RopeScalingConfig {
  type: string
  long_factor: number[]
  short_factor: number[]
  original_max_position_embeddings: number
}

// ---------------------------------------------------------------------------
// MiniCPM4Config
// ---------------------------------------------------------------------------

export interface MiniCPM4Config {
  bos_token_id: number
  eos_token_id: number
  hidden_size: number
  intermediate_size: number
  max_position_embeddings: number
  num_attention_heads: number
  num_hidden_layers: number
  num_key_value_heads: number
  rms_norm_eps: number
  rope_scaling: RopeScalingConfig
  vocab_size: number
  use_mup: boolean
  scale_emb: number
  dim_model_base: number
  scale_depth: number
  rope_theta: number
  kv_channels: number | null
  no_rope: boolean
}

// ---------------------------------------------------------------------------
// CfmConfig
// ---------------------------------------------------------------------------

export interface CfmConfig {
  sigma_min: number
  solver: string
  t_scheduler: string
  training_cfg_rate: number
  inference_cfg_rate: number
  reg_loss_type: string
  ratio_r_neq_t_range: [number, number]
  noise_cond_prob_range: [number, number]
  noise_cond_scale: number
}

// ---------------------------------------------------------------------------
// AudioVAEConfig (v2)
// ---------------------------------------------------------------------------

export interface AudioVAEConfig {
  encoder_dim: number
  encoder_rates: number[]
  latent_dim: number
  decoder_dim: number
  decoder_rates: number[]
  depthwise: boolean
  sample_rate: number
  out_sample_rate: number
  use_noise_block: boolean
  sr_bin_boundaries: number[] | null
  cond_type: string
  cond_dim: number
  cond_out_layer: boolean
}

// ---------------------------------------------------------------------------
// VoxCPM sub-configs
// ---------------------------------------------------------------------------

export interface VoxCPMEncoderConfig {
  hidden_dim: number
  ffn_dim: number
  num_heads: number
  num_layers: number
  kv_channels: number | null
}

export interface VoxCPMDitConfig {
  hidden_dim: number
  ffn_dim: number
  num_heads: number
  num_layers: number
  kv_channels: number | null
  dit_mean_mode: boolean
  cfm_config: CfmConfig
}

// ---------------------------------------------------------------------------
// VoxCPMConfig (v2)
// ---------------------------------------------------------------------------

export interface VoxCPMConfig {
  lm_config: MiniCPM4Config
  patch_size: number
  feat_dim: number
  residual_lm_num_layers: number
  residual_lm_no_rope: boolean
  scalar_quantization_latent_dim: number
  scalar_quantization_scale: number
  encoder_config: VoxCPMEncoderConfig
  dit_config: VoxCPMDitConfig
  audio_vae_config: AudioVAEConfig | null
  max_length: number
  device: string
  dtype: string
}

// ---------------------------------------------------------------------------
// Special tokens
// ---------------------------------------------------------------------------

export const SpecialTokens = {
  audioStart: 101,
  audioEnd: 102,
  refAudioStart: 103,
  refAudioEnd: 104,
} as const

// ---------------------------------------------------------------------------
// Prompt cache
// ---------------------------------------------------------------------------

export type PromptCacheMode = 'zero_shot' | 'reference' | 'continuation' | 'ref_continuation'

export interface PromptCache {
  mode: PromptCacheMode
  /** Audio features from reference audio — [T_ref, P, D] */
  refAudioFeat?: Float32Array
  refAudioFeatShape?: readonly number[]
  /** Audio features from prompt audio — [T_prompt, P, D] */
  audioFeat?: Float32Array
  audioFeatShape?: readonly number[]
  /** Prompt text for continuation modes */
  promptText?: string
}

// ---------------------------------------------------------------------------
// Generation / inference options
// ---------------------------------------------------------------------------

export interface GenerateOptions {
  /** Text to synthesize */
  targetText: string
  /** Pre-built prompt cache (from buildPromptCache) */
  promptCache?: PromptCache | null
  /** Minimum autoregressive steps before allowing stop */
  minLen?: number
  /** Maximum autoregressive steps */
  maxLen?: number
  /** Number of diffusion (CFM) timesteps */
  inferenceTimesteps?: number
  /** Classifier-free guidance scale */
  cfgValue?: number
}

// ---------------------------------------------------------------------------
// Tensor helper types
// ---------------------------------------------------------------------------

/** A flat Float32Array with shape metadata */
export interface ShapedArray {
  data: Float32Array
  shape: readonly number[]
}

// ---------------------------------------------------------------------------
// Internal inference results
// ---------------------------------------------------------------------------

export interface PrefillResult {
  /** Last LM hidden state — [1, H_lm] */
  lmHidden: Float32Array
  lmHiddenShape: readonly number[]
  /** Last residual hidden state — [1, H_lm] */
  residualHidden: Float32Array
  residualHiddenShape: readonly number[]
  /** Last feature embed — [1, H_enc] */
  featEmbed: Float32Array
  featEmbedShape: readonly number[]
}

export interface StepResult {
  /** Updated LM hidden — [1, H_lm] */
  lmHidden: Float32Array
  lmHiddenShape: readonly number[]
  /** Updated residual hidden — [1, H_lm] */
  residualHidden: Float32Array
  residualHiddenShape: readonly number[]
  /** Feature embed for this step — [1, H_enc] */
  featEmbed: Float32Array
  featEmbedShape: readonly number[]
  /** Stop logits — [1, 2] */
  stopLogits: Float32Array
}

// ---------------------------------------------------------------------------
// Config loading
// ---------------------------------------------------------------------------

/** Raw config.json shape as stored on disk */
export interface RawModelConfig {
  architecture?: string
  lm_config: Record<string, unknown>
  patch_size?: number
  feat_dim?: number
  residual_lm_num_layers?: number
  residual_lm_no_rope?: boolean
  scalar_quantization_latent_dim?: number
  scalar_quantization_scale?: number
  encoder_config?: Record<string, unknown>
  dit_config?: Record<string, unknown>
  audio_vae_config?: Record<string, unknown>
  max_length?: number
  device?: string
  dtype?: string
}
