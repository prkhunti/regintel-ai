/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  experimental: {
    // Local models can legitimately take longer than Next.js's 30-second
    // rewrite-proxy default. Keep this above the API's 120-second LLM timeout.
    proxyTimeout: 180_000,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        // API_URL is a server-side-only variable set in the Dockerfile (Docker)
        // or .env.local (local dev). Never use NEXT_PUBLIC_ here — that prefix
        // bakes the value at build time, so the runtime env is ignored.
        destination: `${process.env.API_URL || "http://localhost:8000"}/api/:path*`,
      },
    ];
  },
};

module.exports = nextConfig;
