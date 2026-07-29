import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  images: {
    // Garment thumbnails and try-on results are served by the FastAPI
    // backend's /media mount (see backend/app/main.py), not from this
    // app's own /public — next/image needs the host allow-listed.
    remotePatterns: [
      {
        protocol: "http",
        hostname: "localhost",
        port: "8000",
        pathname: "/media/**",
      },
    ],
  },
};

export default nextConfig;
