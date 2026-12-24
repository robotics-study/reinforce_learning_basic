import {IAlgoData} from "../../types/global";
import 'katex/dist/katex.min.css';
import {ALGORITHMS, sectionOf} from "../pages/registry";
import {useAlgoNav} from "../libs/nav";
import {useLang, useTr, pick} from "../libs/i18n";

const REPO = "https://github.com/robotics-study/reinforce_learning_basic"

// 알고리즘 소스는 python과 브라우저 엔진(typescript)에 같은 이름으로 있다.
const codeLinks = (algo: IAlgoData) => [
    {language: "python", href: `${REPO}/blob/main/python/rl/${algo.section}/${algo.slug}.py`},
    {language: "typescript", href: `${REPO}/blob/main/document/src/libs/rl/algorithms/${algo.section}/${algo.slug}.ts`},
]

const AlgorithmContents = (algo: IAlgoData) => {
    const {title, slug, contents: Contents} = algo
    const {go, goSection} = useAlgoNav()
    const {lang} = useLang()
    const t = useTr()

    // pager는 집필된 페이지 사이만 오간다 (registry 배열 순서 = 학습 순서).
    const ready = ALGORITHMS.filter((a) => a.contents)
    const idx = ready.findIndex((a) => a.slug === slug)
    const prev = idx > 0 ? ready[idx - 1] : undefined
    const next = idx >= 0 && idx < ready.length - 1 ? ready[idx + 1] : undefined

    // eyebrow: 이 알고리즘이 속한 갈래의 이름.
    const secTitle = sectionOf(algo).title

    return (
        <main className="content">
            <article className="content-inner">
                <p className="eyebrow">{pick(lang, secTitle)}</p>
                <h1>{pick(lang, title)}</h1>

                <div className="code-links">
                    <span className="cl-label">{t("Source code", "소스 코드")}</span>
                    {codeLinks(algo).map(({language, href}) => (
                        <a key={language} href={href} target="_blank" rel="noopener noreferrer">{language}</a>
                    ))}
                </div>

                {Contents ? <Contents/> : null}

                <nav className="pager">
                    {prev
                        ? <a onClick={() => go(prev.slug)}>
                            <div className="dir">{t("← Prev", "← 이전")}</div>
                            <div className="ttl">{pick(lang, prev.title)}</div>
                        </a>
                        : <a onClick={() => goSection(algo.section)}>
                            <div className="dir">{t("← Prev", "← 이전")}</div>
                            <div className="ttl">
                                {pick(lang, secTitle)} · Introduction
                            </div>
                        </a>}
                    {next
                        ? <a className="next" onClick={() => go(next.slug)}>
                            <div className="dir">{t("Next →", "다음 →")}</div>
                            <div className="ttl">{pick(lang, next.title)}</div>
                        </a>
                        : <span/>}
                </nav>
            </article>
        </main>
    )
}

export default AlgorithmContents
