/**
 * Audio encoding/decoding utilities.
 *
 * Provides WAV file creation from Float32Array waveform data and
 * raw audio manipulation helpers used throughout the pipeline.
 */

// ---------------------------------------------------------------------------
// WAV encoding
// ---------------------------------------------------------------------------

/**
 * Encode a Float32Array waveform into a WAV file (Uint8Array).
 *
 * @param samples    Audio samples in [-1, 1] range.
 * @param sampleRate Sample rate, e.g. 48000.
 * @param numChannels Number of audio channels (default 1 = mono).
 */
export function encodeWav(
  samples: Float32Array,
  sampleRate: number,
  numChannels = 1,
): Uint8Array {
  const numSamples = samples.length / numChannels
  const bytesPerSample = 2 // 16-bit PCM
  const blockAlign = numChannels * bytesPerSample
  const byteRate = sampleRate * blockAlign
  const dataSize = numSamples * blockAlign
  const headerSize = 44
  const buffer = new ArrayBuffer(headerSize + dataSize)
  const view = new DataView(buffer)

  // RIFF header
  writeString(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeString(view, 8, 'WAVE')

  // fmt sub-chunk
  writeString(view, 12, 'fmt ')
  view.setUint32(16, 16, true) // sub-chunk size
  view.setUint16(20, 1, true) // PCM format
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, bytesPerSample * 8, true) // bits per sample

  // data sub-chunk
  writeString(view, 36, 'data')
  view.setUint32(40, dataSize, true)

  // PCM samples
  let offset = headerSize
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    offset += 2
  }

  return new Uint8Array(buffer)
}

// ---------------------------------------------------------------------------
// WAV decoding (minimal, for reading reference/prompt audio files)
// ---------------------------------------------------------------------------

export interface WavData {
  samples: Float32Array
  sampleRate: number
  numChannels: number
}

/**
 * Decode a WAV file from raw bytes.
 * Supports 16-bit and 32-bit PCM formats.
 */
export function decodeWav(buffer: ArrayBuffer): WavData {
  const view = new DataView(buffer)

  // Validate RIFF header
  const riff = readString(view, 0, 4)
  if (riff !== 'RIFF') throw new Error('Not a valid WAV file (missing RIFF header)')

  const wave = readString(view, 8, 4)
  if (wave !== 'WAVE') throw new Error('Not a valid WAV file (missing WAVE marker)')

  let offset = 12
  let numChannels = 1
  let sampleRate = 16000
  let bitsPerSample = 16
  let dataOffset = -1
  let dataSize = 0

  // Parse chunks
  while (offset < buffer.byteLength - 8) {
    const chunkId = readString(view, offset, 4)
    const chunkSize = view.getUint32(offset + 4, true)

    if (chunkId === 'fmt ') {
      numChannels = view.getUint16(offset + 10, true)
      sampleRate = view.getUint32(offset + 12, true)
      bitsPerSample = view.getUint16(offset + 22, true)
    } else if (chunkId === 'data') {
      dataOffset = offset + 8
      dataSize = chunkSize
      break
    }

    offset += 8 + chunkSize
  }

  if (dataOffset < 0) throw new Error('WAV file missing data chunk')

  const bytesPerSample = bitsPerSample / 8
  const numSamples = dataSize / (bytesPerSample * numChannels)
  const samples = new Float32Array(numSamples * numChannels)

  for (let i = 0; i < samples.length; i++) {
    const pos = dataOffset + i * bytesPerSample
    if (bitsPerSample === 16) {
      const val = view.getInt16(pos, true)
      samples[i] = val / 32768
    } else if (bitsPerSample === 32) {
      const val = view.getInt32(pos, true)
      samples[i] = val / 2147483648
    } else {
      throw new Error(`Unsupported bits per sample: ${bitsPerSample}`)
    }
  }

  return { samples, sampleRate, numChannels }
}

// ---------------------------------------------------------------------------
// Audio manipulation helpers
// ---------------------------------------------------------------------------

/**
 * Convert Float32Array waveform to mono by averaging channels.
 */
export function toMono(samples: Float32Array, numChannels: number): Float32Array {
  if (numChannels === 1) return samples
  const numFrames = samples.length / numChannels
  const mono = new Float32Array(numFrames)
  for (let i = 0; i < numFrames; i++) {
    let sum = 0
    for (let ch = 0; ch < numChannels; ch++) {
      sum += samples[i * numChannels + ch]
    }
    mono[i] = sum / numChannels
  }
  return mono
}

/**
 * Simple linear resampling (good enough for reference audio preprocessing).
 * For production use, consider a proper resampling library.
 */
export function resample(
  samples: Float32Array,
  fromRate: number,
  toRate: number,
): Float32Array {
  if (fromRate === toRate) return samples
  const ratio = fromRate / toRate
  const newLength = Math.round(samples.length / ratio)
  const resampled = new Float32Array(newLength)
  for (let i = 0; i < newLength; i++) {
    const srcIdx = i * ratio
    const lo = Math.floor(srcIdx)
    const hi = Math.min(lo + 1, samples.length - 1)
    const frac = srcIdx - lo
    resampled[i] = samples[lo] * (1 - frac) + samples[hi] * frac
  }
  return resampled
}

/**
 * Pad audio to a multiple of `chunkSize` with zeros on the left.
 */
export function padToChunkSize(
  samples: Float32Array,
  chunkSize: number,
  padLeft = true,
): Float32Array {
  const remainder = samples.length % chunkSize
  if (remainder === 0) return samples
  const padLen = chunkSize - remainder
  const padded = new Float32Array(samples.length + padLen)
  if (padLeft) {
    padded.set(samples, padLen)
  } else {
    padded.set(samples)
  }
  return padded
}

/**
 * Concatenate multiple Float32Arrays.
 */
export function concatFloat32(arrays: Float32Array[]): Float32Array {
  let totalLen = 0
  for (const a of arrays) totalLen += a.length
  const result = new Float32Array(totalLen)
  let offset = 0
  for (const a of arrays) {
    result.set(a, offset)
    offset += a.length
  }
  return result
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

function writeString(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i))
  }
}

function readString(view: DataView, offset: number, length: number): string {
  let str = ''
  for (let i = 0; i < length; i++) {
    str += String.fromCharCode(view.getUint8(offset + i))
  }
  return str
}
