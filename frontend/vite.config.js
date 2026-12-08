import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// El backend de FastAPI se sirve por defecto en el puerto 8000. VITE_API_TARGET
// permite redirigir el proxy a otro puerto cuando el 8000 está ocupado por otro
// servicio: $env:VITE_API_TARGET='http://127.0.0.1:8010'; npm run dev
const apiTarget = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: true,
      },
    },
  },
});

