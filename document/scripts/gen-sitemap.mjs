// vite build 앞에 public/sitemap.xml을 만든다. 페이지마다 영어와 한국어 URL을 hreflang으로 잇는다.
import {writeFileSync} from "node:fs";
import {join} from "node:path";
import {BASE, loadRegistry, ORIGIN, root} from "./registry.mjs";

const {sections, algorithms} = await loadRegistry();
const paths = ["", ...sections.map((s) => `section/${s.id}/`), ...algorithms.map((a) => `algo/${a.slug}/`)];

const entry = (path, lang) => {
    const en = `${ORIGIN}${BASE}${path}`;
    const ko = `${en}?lang=ko`;
    return `  <url>
    <loc>${lang === "ko" ? ko : en}</loc>
    <xhtml:link rel="alternate" hreflang="en" href="${en}"/>
    <xhtml:link rel="alternate" hreflang="ko" href="${ko}"/>
    <xhtml:link rel="alternate" hreflang="x-default" href="${en}"/>
  </url>`;
};

const xml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${paths.flatMap((p) => [entry(p, "en"), entry(p, "ko")]).join("\n")}
</urlset>
`;
writeFileSync(join(root, "public/sitemap.xml"), xml);
console.log(`sitemap: ${paths.length} pages x 2 languages`);
