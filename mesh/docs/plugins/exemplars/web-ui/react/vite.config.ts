import { defineConfig } from 'vite'

export default defineConfig({
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    target: 'es2022',
    lib: {
      entry: 'register-mesh-plugin-ui.tsx',
      formats: ['es'],
      fileName: () => 'register-mesh-plugin-ui.js'
    }
  }
})
