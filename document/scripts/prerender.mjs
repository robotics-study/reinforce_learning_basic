// vite build 뒤에 페이지별 정적 HTML 셸을 만든다: dist/algo/<slug>/index.html과
// dist/section/<id>/index.html. 셸에는 그 페이지의 제목, 설명, canonical, hreflang, Open Graph,
// JSON-LD가 들어 있어 크롤러가 JS를 실행하지 않아도 페이지별 메타를 본다. 본문은 SPA가 그린다.
import {cpSync, mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {BASE, loadRegistry, ORIGIN, root, SITE} from "./registry.mjs";

const clamp = (t, max = 155) => (t.length <= max ? t : t.slice(0, max - 1).trimEnd() + "…");
const escAttr = (t) => t.replaceAll("&", "&amp;").replaceAll('"', "&quot;");
const escHtml = (t) => t.replaceAll("&", "&amp;").replaceAll("<", "&lt;");

const replaceTag = (html, pattern, replacement, what) => {
    if (!pattern.test(html)) throw new Error(`prerender: pattern not found for ${what}`);
    return html.replace(pattern, replacement);
};

const {sections, algorithms} = await loadRegistry();
const template = readFileSync(join(root, "dist/index.html"), "utf-8");

// subpath: "algo/<slug>" | "section/<id>". 페이지별 메타를 박은 정적 셸을 쓴다.
const writeShell = ({subpath, pageTitle, desc, topics}) => {
    const urlEn = `${ORIGIN}${BASE}${subpath}/`;
    const urlKo = `${urlEn}?lang=ko`;
    const jsonld = {
        "@context": "https://schema.org",
        "@type": "TechArticle",
        headline: pageTitle,
        description: desc,
        inLanguage: "en",
        url: urlEn,
        isPartOf: {"@type": "WebSite", name: SITE, url: `${ORIGIN}${BASE}`},
        about: topics,
    };

    let html = template;
    html = replaceTag(html, /<title>[\s\S]*?<\/title>/, `<title>${escHtml(pageTitle)}</title>`, "title");
    html = replaceTag(html, /(<meta name="description"\s+content=")[^"]*(")/,
        `$1${escAttr(desc)}$2`, "description");
    html = replaceTag(html, /(<meta property="og:title" content=")[^"]*(")/,
        `$1${escAttr(pageTitle)}$2`, "og:title");
    html = replaceTag(html, /(<meta property="og:description"\s+content=")[^"]*(")/,
        `$1${escAttr(desc)}$2`, "og:description");
    html = replaceTag(html, /(<meta property="og:url" content=")[^"]*(")/,
        `$1${escAttr(urlEn)}$2`, "og:url");
    html = replaceTag(html, /(<meta name="twitter:title" content=")[^"]*(")/,
        `$1${escAttr(pageTitle)}$2`, "twitter:title");
    html = replaceTag(html, /(<meta name="twitter:description"\s+content=")[^"]*(")/,
        `$1${escAttr(desc)}$2`, "twitter:description");
    html = replaceTag(html, /(<link rel="canonical" href=")[^"]*(")/,
        `$1${escAttr(urlEn)}$2`, "canonical");
    html = replaceTag(html, /(<link rel="alternate" hreflang="en" href=")[^"]*(")/,
        `$1${escAttr(urlEn)}$2`, "hreflang en");
    html = replaceTag(html, /(<link rel="alternate" hreflang="ko" href=")[^"]*(")/,
        `$1${escAttr(urlKo)}$2`, "hreflang ko");
    html = replaceTag(html, /(<link rel="alternate" hreflang="x-default" href=")[^"]*(")/,
        `$1${escAttr(urlEn)}$2`, "hreflang x-default");
    html = replaceTag(html, /(<script id="page-jsonld" type="application\/ld\+json">)[\s\S]*?(<\/script>)/,
        `$1${JSON.stringify(jsonld)}$2`, "jsonld");

    const dir = join(root, "dist", subpath);
    mkdirSync(dir, {recursive: true});
    writeFileSync(join(dir, "index.html"), html);
};

for (const {slug, title, blurb, sections: heads} of algorithms) {
    const topics = heads.map((h) => h.en);
    writeShell({
        subpath: `algo/${slug}`,
        pageTitle: `${title.en} · ${SITE}`,
        desc: clamp(`${blurb?.en ?? ""} Topics: ${topics.join(", ")}.`.trim()),
        topics,
    });
}

for (const {id, title, desc, sections: heads} of sections) {
    const topics = heads.map((h) => h.en);
    writeShell({
        subpath: `section/${id}`,
        pageTitle: `${title.en} · ${SITE}`,
        desc: clamp(`${desc.en} Topics: ${topics.join(", ")}.`),
        topics,
    });
}

// 알 수 없는 경로도 SPA 로 부팅하도록 404 셸을 둔다 (GitHub Pages 관례).
cpSync(join(root, "dist/index.html"), join(root, "dist/404.html"));
console.log(`prerender: ${algorithms.length} algo + ${sections.length} section shells + 404.html`);
