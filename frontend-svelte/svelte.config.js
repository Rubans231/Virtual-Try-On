import adapter from '@sveltejs/adapter-static';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';

/** @type {import('@sveltejs/kit').Config} */
const config = {
  preprocess: vitePreprocess(),

  kit: {
    // adapter-static in SPA fallback mode: this app has no SvelteKit
    // server `load` functions today — every request (garments, try-on,
    // stylist chat) goes straight from the browser to the FastAPI backend
    // at localhost:8000, same as the plain-Vite version did. That means
    // there's nothing for server-side rendering to do yet, so a static
    // build + client-side routing is the right fit and needs no Node
    // server to host.
    //
    // If you add real multi-page routes with their own data needs later
    // (e.g. a `/looks/[id]` page that loads outfit history server-side),
    // switch to `@sveltejs/adapter-node` and add `+page.server.ts` load
    // functions — the routing structure here doesn't need to change for
    // that, just the adapter and where data fetching happens.
    adapter: adapter({
      fallback: 'index.html',
    }),
  },
};

export default config;
