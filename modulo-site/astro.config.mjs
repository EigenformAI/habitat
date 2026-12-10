import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";

export default defineConfig({
  integrations: [mdx()],
  vite: {
    server: {
      proxy: { "/api": "http://127.0.0.1:4322" },
    },
  },
});
