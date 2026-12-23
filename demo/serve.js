import { serve } from "../bench/browser.js";

const { url } = await serve(Number(process.env.PORT ?? 4180));
console.log(`${url}demo/index.html`);
