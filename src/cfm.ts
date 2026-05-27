/**
 * Conditional Flow Matching (CFM) ODE Solver.
 *
 * Ported from Python `modules/locdit/unified_cfm.py`.
 *
 * Implements the Euler method with Classifier-Free Guidance (CFG) and
 * the Zero-Star optimization for efficient diffusion sampling.
 *
 * The solver calls the `dit_estimator` ONNX model at each timestep
 * to predict the velocity field.
 */

import type { OnnxSession } from './onnx/types.js'
import { float32Tensor } from './onnx/types.js'

// ---------------------------------------------------------------------------
// CFM solver options
// ---------------------------------------------------------------------------

export interface CfmSolverOptions {
  /** DiT estimator ONNX session */
  estimator: OnnxSession
  /** Conditioning vector mu — [B, H_dit*2] */
  mu: Float32Array
  muShape: readonly number[]
  /** Previous audio feature condition — [B, D, P] (transposed) */
  cond: Float32Array
  condShape: readonly number[]
  /** Number of diffusion timesteps */
  nTimesteps: number
  /** Feature dimension D */
  featDim: number
  /** Patch size P */
  patchSize: number
  /** CFG scale (default 2.0) */
  cfgValue?: number
  /** Sway sampling coefficient (default 1.0) */
  swaySamplingCoef?: number
  /** Enable CFG Zero-Star optimization (default true) */
  useCfgZeroStar?: boolean
  /** Temperature for initial noise (default 1.0) */
  temperature?: number
}

// ---------------------------------------------------------------------------
// Core solver
// ---------------------------------------------------------------------------

/**
 * Run the CFM Euler ODE solver to generate audio features from noise.
 *
 * @returns Predicted audio feature — [B, P, D]
 */
export async function cfmSolve(options: CfmSolverOptions): Promise<Float32Array> {
  const {
    estimator,
    mu,
    muShape,
    cond,
    condShape,
    nTimesteps,
    featDim,
    patchSize,
    cfgValue = 2.0,
    swaySamplingCoef = 1.0,
    useCfgZeroStar = true,
    temperature = 1.0,
  } = options

  const batchSize = muShape[0]
  const condLen = condShape[2] // P

  // Initial noise z ~ N(0, temperature)
  const z = randn(batchSize * featDim * patchSize).map(v => v * temperature)

  // Time span: linspace(1, 0, nTimesteps + 1) with sway sampling
  const tSpan = linspace(1, 0, nTimesteps + 1)
  applySwaySampling(tSpan, swaySamplingCoef)

  // Euler solver loop
  let x = z
  let t = tSpan[0]
  let dt = tSpan[0] - tSpan[1]

  const zeroInitSteps = Math.max(1, Math.floor(tSpan.length * 0.04))

  for (let step = 1; step < tSpan.length; step++) {
    let dphiDt: Float32Array

    if (useCfgZeroStar && step <= zeroInitSteps) {
      // Zero-init for the first few steps
      dphiDt = new Float32Array(x.length)
    } else {
      // CFG: run both conditional and unconditional paths as a batch
      const b = batchSize
      const xLen = featDim * patchSize
      const muLen = muShape[1]

      // Build doubled inputs: [positive; unconditional]
      const xIn = new Float32Array(2 * b * xLen)
      xIn.set(x, 0)
      xIn.set(x, b * xLen)

      const muIn = new Float32Array(2 * b * muLen)
      muIn.set(mu, 0)
      // unconditional: zeros for mu

      const tIn = new Float32Array(2 * b)
      tIn.fill(t)

      const dtIn = new Float32Array(2 * b)
      // mean_mode: dtIn stays zero (as in Python when not mean_mode)

      const condIn = new Float32Array(2 * b * featDim * condLen)
      condIn.set(cond, 0)
      condIn.set(cond, b * featDim * condLen)

      // Run estimator
      const result = await estimator.run({
        x: float32Tensor(xIn, [2 * b, featDim, patchSize]),
        mu: float32Tensor(muIn, [2 * b, muLen]),
        t: float32Tensor(tIn, [2 * b]),
        cond: float32Tensor(condIn, [2 * b, featDim, condLen]),
        dt: float32Tensor(dtIn, [2 * b]),
      })

      const rawOutput = result.dphi_dt!.data as Float32Array
      const halfLen = b * xLen

      // Split positive / negative predictions
      const positive = rawOutput.slice(0, halfLen)
      const negative = rawOutput.slice(halfLen, 2 * halfLen)

      if (useCfgZeroStar) {
        // Zero-Star: compute optimized scale
        const stStar = optimizedScale(positive, negative)
        // Apply: dphi_dt = negative * st_star + cfg * (positive - negative * st_star)
        dphiDt = new Float32Array(halfLen)
        for (let i = 0; i < halfLen; i++) {
          const scaledNeg = negative[i] * stStar
          dphiDt[i] = scaledNeg + cfgValue * (positive[i] - scaledNeg)
        }
      } else {
        // Standard CFG
        dphiDt = new Float32Array(halfLen)
        for (let i = 0; i < halfLen; i++) {
          dphiDt[i] = negative[i] + cfgValue * (positive[i] - negative[i])
        }
      }
    }

    // Euler step: x = x - dt * dphi_dt
    for (let i = 0; i < x.length; i++) {
      x[i] -= dt * dphiDt[i]
    }

    t -= dt
    if (step < tSpan.length - 1) {
      dt = t - tSpan[step + 1]
    }
  }

  // Reshape result from [B, D, P] to [B, P, D] (transpose last two dims)
  return transposeLastTwoDims(x, batchSize, featDim, patchSize)
}

// ---------------------------------------------------------------------------
// CFG Zero-Star: optimized scale computation
// ---------------------------------------------------------------------------

/**
 * Compute the optimized scale factor for CFG Zero-Star.
 *
 * st* = dot(positive, negative) / (||negative||^2 + eps)
 */
function optimizedScale(positive: Float32Array, negative: Float32Array): number {
  let dot = 0
  let norm = 0
  for (let i = 0; i < positive.length; i++) {
    dot += positive[i] * negative[i]
    norm += negative[i] * negative[i]
  }
  return dot / (norm + 1e-8)
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

/** Generate n standard normal random samples using Box-Muller transform. */
function randn(n: number): Float32Array {
  const result = new Float32Array(n)
  for (let i = 0; i < n; i += 2) {
    const u1 = Math.random() || 1e-10 // avoid log(0)
    const u2 = Math.random()
    const r = Math.sqrt(-2 * Math.log(u1))
    result[i] = r * Math.cos(2 * Math.PI * u2)
    if (i + 1 < n) result[i + 1] = r * Math.sin(2 * Math.PI * u2)
  }
  return result
}

/** Create a linspace array from start to stop (inclusive) with n points. */
function linspace(start: number, stop: number, n: number): number[] {
  const arr: number[] = []
  for (let i = 0; i < n; i++) {
    arr.push(start + (stop - start) * (i / (n - 1)))
  }
  return arr
}

/**
 * Apply sway sampling to time span:
 *   t = t + coef * (cos(pi/2 * t) - 1 + t)
 */
function applySwaySampling(tSpan: number[], coef: number) {
  for (let i = 0; i < tSpan.length; i++) {
    const t = tSpan[i]
    tSpan[i] = t + coef * (Math.cos(Math.PI / 2 * t) - 1 + t)
  }
}

/**
 * Transpose the last two dimensions of a [B, D, P] array to [B, P, D].
 */
function transposeLastTwoDims(
  data: Float32Array,
  batch: number,
  d: number,
  p: number,
): Float32Array {
  const out = new Float32Array(data.length)
  for (let b = 0; b < batch; b++) {
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < p; j++) {
        out[b * p * d + j * d + i] = data[b * d * p + i * p + j]
      }
    }
  }
  return out
}
