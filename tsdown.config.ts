import { defineConfig } from 'tsdown'

export default defineConfig({
  entry: ['src/index.ts', 'src/web.ts', 'src/node.ts'],
  dts: {
    tsgo: true,
  },
  exports: true,
  deps: {
    neverBundle: ['onnxruntime-web', 'onnxruntime-node', '@xenova/tokenizers'],
  },
})
