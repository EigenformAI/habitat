FROM node:24-alpine AS api
WORKDIR /app
COPY commons-server.mjs commons-store.mjs commons-admin.mjs ./
USER 1000:1000
CMD ["node", "commons-server.mjs"]

FROM node:24-alpine AS build
ENV ASTRO_TELEMETRY_DISABLED=1
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci
COPY astro.config.mjs tsconfig.json ./
COPY src ./src
COPY public ./public
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.28-alpine AS site
COPY deploy/site.conf /etc/nginx/conf.d/default.conf
COPY --from=build /build/dist /usr/share/nginx/html
