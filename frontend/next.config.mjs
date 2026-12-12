const backendUrl = process.env.BACKEND_URL ?? 'http://127.0.0.1:8000';

/** @type {import('next').NextConfig} */
const nextConfig = {
  devIndicators: false,
  async rewrites() {
    return [
      {
        source: '/api/document',
        destination: new URL('/document', backendUrl).href,
      },
    ];
  },
};

export default nextConfig;
