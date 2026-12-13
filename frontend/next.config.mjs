const backendUrl = process.env.BACKEND_URL ?? 'http://127.0.0.1:8000';

/** @type {import('next').NextConfig} */
const nextConfig = {
  ...(process.env.MAINTIDOC_STANDALONE === '1' ? { output: 'standalone' } : {}),
  devIndicators: false,
  logging: { incomingRequests: false },
  experimental: { proxyClientMaxBodySize: '51mb' },
  async rewrites() {
    return [
      {
        source: '/api/healthz',
        destination: new URL('/healthz', backendUrl).href,
      },
      {
        source: '/api/auth/:action(login|session|logout)',
        destination: new URL('/auth/:action', backendUrl).href,
      },
      {
        source: '/api/maintenance/equipment/:id',
        destination: new URL('/maintenance/equipment/:id', backendUrl).href,
      },
      {
        source: '/api/maintenance/equipment/:id/ticket-drafts',
        destination: new URL('/maintenance/equipment/:id/ticket-drafts', backendUrl).href,
      },
      {
        source: '/api/maintenance/ticket-drafts/:id/approve',
        destination: new URL('/maintenance/ticket-drafts/:id/approve', backendUrl).href,
      },
      {
        source: '/api/document',
        destination: new URL('/document', backendUrl).href,
      },
      {
        source: '/api/document/pages/:page',
        destination: new URL('/document/pages/:page', backendUrl).href,
      },
      {
        source: '/api/document/search',
        destination: new URL('/document/search', backendUrl).href,
      },
      {
        source: '/api/documents',
        destination: new URL('/documents', backendUrl).href,
      },
      {
        source: '/api/documents/:id',
        destination: new URL('/documents/:id', backendUrl).href,
      },
      {
        source: '/api/documents/:id/pages/:page',
        destination: new URL('/documents/:id/pages/:page', backendUrl).href,
      },
      {
        source: '/api/documents/:id/search',
        destination: new URL('/documents/:id/search', backendUrl).href,
      },
    ];
  },
};

export default nextConfig;
