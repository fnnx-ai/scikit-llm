/** @type {import('next').NextConfig} */
const nextConfig = {
  output: 'export',
  // Export each page as <slug>/index.html so any static host serves /docs/<slug>.
  trailingSlash: true,
  images: { unoptimized: true },
}

export default nextConfig
