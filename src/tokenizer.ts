/**
 * LLaMA tokenizer wrapper with multi-character Chinese token handling.
 *
 * Ported from Python `model/utils.py :: mask_multichar_chinese_tokens`.
 *
 * Uses `@xenova/tokenizers` (WASM-based HuggingFace tokenizers) to load
 * the same `tokenizer.json` used by the Python pipeline.
 */

import { SpecialTokens } from './types.js'

// Minimal interface for the tokenizer instance
interface XenovaTokenizer {
  encode(text: string): { ids: number[] }
  decode(ids: number[]): string
  vocab: Record<string, number>
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let TokenizerClass: any

async function loadTokenizerClass() {
  if (!TokenizerClass) {
    // @xenova/tokenizers uses dynamic import pattern
    const mod = await import('@xenova/tokenizers')
    TokenizerClass = (mod as any).Tokenizer ?? (mod as any).default?.Tokenizer ?? mod
  }
  return TokenizerClass
}

// ---------------------------------------------------------------------------
// Multi-character Chinese token splitting
// ---------------------------------------------------------------------------

const CHINESE_RANGE = /[一-鿿]/

/**
 * Pre-compute the set of vocabulary tokens that are multi-character
 * pure-Chinese strings (e.g. "你好", "世界").  These need to be split
 * into individual characters during tokenization.
 */
function buildMulticharSet(vocab: Record<string, number>): Set<string> {
  const multichar = new Set<string>()
  for (const token of Object.keys(vocab)) {
    // Remove possible sentencepiece prefix
    const clean = token.replace(/^▁/, '')
    if (clean.length >= 2 && [...clean].every(c => CHINESE_RANGE.test(c))) {
      multichar.add(clean)
    }
  }
  return multichar
}

// ---------------------------------------------------------------------------
// VoxCPMTokenizer
// ---------------------------------------------------------------------------

export class VoxCPMTokenizer {
  private tokenizer: XenovaTokenizer
  private multicharTokens: Set<string>
  private reverseVocab: Map<number, string>

  private constructor(tokenizer: XenovaTokenizer, multicharTokens: Set<string>) {
    this.tokenizer = tokenizer
    this.multicharTokens = multicharTokens
    // Build reverse vocab for fast single-token decode
    this.reverseVocab = new Map()
    for (const [token, id] of Object.entries(tokenizer.vocab)) {
      this.reverseVocab.set(id, token)
    }
  }

  /**
   * Load a tokenizer from a tokenizer.json file path.
   */
  static async fromFile(tokenizerPath: string): Promise<VoxCPMTokenizer> {
    const TC = await loadTokenizerClass()
    const tokenizer = await TC.fromPretrained(tokenizerPath)
    const multicharTokens = buildMulticharSet(tokenizer.vocab)
    return new VoxCPMTokenizer(tokenizer, multicharTokens)
  }

  /**
   * Create a tokenizer from an already-loaded instance (for testing).
   */
  static fromInstance(tokenizer: XenovaTokenizer): VoxCPMTokenizer {
    const multicharTokens = buildMulticharSet(tokenizer.vocab)
    return new VoxCPMTokenizer(tokenizer, multicharTokens)
  }

  /**
   * Tokenize text and return token IDs with multi-character Chinese
   * tokens split into single characters.
   *
   * Mirrors the Python `CharTokenizerWrapper.__call__` behavior.
   */
  tokenize(text: string): number[] {
    const encoded = this.tokenizer.encode(text)
    const ids = encoded.ids
    const result: number[] = []

    for (const id of ids) {
      const token = this.reverseVocab.get(id) ?? ''
      const clean = token.replace(/^▁/, '')

      if (this.multicharTokens.has(clean)) {
        // Split multi-character Chinese token into individual characters
        for (const char of clean) {
          const charId = this.tokenizer.encode(char).ids[0]
          if (charId !== undefined) {
            result.push(charId)
          }
        }
      } else {
        result.push(id)
      }
    }

    return result
  }

  /**
   * Tokenize text and append the audio_start special token.
   * This is the standard pre-inference tokenization.
   */
  tokenizeWithAudioStart(text: string): number[] {
    const ids = this.tokenize(text)
    ids.push(SpecialTokens.audioStart)
    return ids
  }
}
