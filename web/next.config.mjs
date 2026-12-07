/** A static export: `codeatlas serve` serves the built files next to the API, so a demo is one
 * process and the page needs no server of its own.
 * @type {import('next').NextConfig} */
const config = {
  output: "export",
  reactStrictMode: true,
};

export default config;
