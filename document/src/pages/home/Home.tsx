import {AlgoSection, Localized} from "../../../types/global";
import {ALGORITHMS, SECTIONS} from "../registry";
import BrandLogo from "../../components/BrandLogo";
import HeroPanel from "../../components/panels/HeroPanel";
import SiteHighlights from "../../components/panels/home/SiteHighlights";
import {useAlgoNav} from "../../libs/nav";
import {useLang, useTr, pick} from "../../libs/i18n";
import cn from "../../libs/cn";

const REPO = "https://github.com/robotics-study/reinforce_learning_basic"

const AlgoCard = ({slug, section, title, blurb, onOpen}: {
    slug: string
    section: AlgoSection
    title: Localized
    blurb?: Localized
    onOpen?: () => void
}) => {
    const {lang} = useLang()
    const t = useTr()
    const files = [
        {lang: "python", path: `python/rl/${section}/${slug}.py`},
        {lang: "typescript", path: `document/src/libs/rl/algorithms/${section}/${slug}.ts`},
    ]
    return (
        <div className={cn("doc-card", onOpen ? "clickable" : "dim")}
             role={onOpen ? "button" : undefined} tabIndex={onOpen ? 0 : undefined}
             onClick={onOpen}
             onKeyDown={(e) => onOpen && (e.key === "Enter" || e.key === " ") && onOpen()}>
            <div className="dc-head">
                <span className="dc-title">{pick(lang, title)}</span>
                {!onOpen && <span className="soon">soon</span>}
            </div>
            {blurb && <p className="dc-blurb">{pick(lang, blurb)}</p>}
            {onOpen && (
                <div className="chips">
                    {files.map((file) => (
                        <a key={file.lang} className="mini-chip" target="_blank" rel="noreferrer"
                           onClick={(e) => e.stopPropagation()} href={`${REPO}/blob/main/${file.path}`}>
                            {t(`${file.lang} code`, `${file.lang} 코드`)}
                        </a>
                    ))}
                </div>
            )}
        </div>
    )
}

const Home = () => {
    const {go, goSection} = useAlgoNav()
    const {lang} = useLang()
    const t = useTr()
    const first = ALGORITHMS.find((a) => a.contents)?.slug

    return (
        <main className="lander">
            <div className="lander-top">
                <BrandLogo size={54} gradId="navLanderLogo"/>
                <h1>reinforcement learning<span className="wm-dim"> study</span></h1>
                <p className="sub">
                    {t(
                        "Reinforcement learning study notes for robotics. They cover tabular methods, deep RL, model-based " +
                        "and offline learning, language model alignment, and walking robots in 3D. Each page derives " +
                        "one algorithm and trains it in your browser.",
                        "로보틱스를 위한 강화학습 노트. Tabular method, deep RL, model-based RL, offline RL, 언어 모델 alignment, " +
                        "3D 보행 로봇을 다룬다. " +
                        "페이지마다 알고리즘 하나를 유도하고 브라우저에서 직접 학습시킨다.",
                    )}
                </p>
                <div className="lander-chips">
                    <span className="chip">Unitree Go2 · 3D</span>
                    <span className="chip">Bandits</span>
                    <span className="chip">Bellman Equations</span>
                    <span className="chip">Q-Learning</span>
                    <span className="chip">DQN</span>
                    <span className="chip">Distributional RL</span>
                    <span className="chip">REINFORCE</span>
                    <span className="chip">PPO</span>
                    <span className="chip">SAC</span>
                    <span className="chip">MCTS · AlphaZero</span>
                    <span className="chip">World Models</span>
                    <span className="chip">Offline RL</span>
                    <span className="chip">Diffusion Policy</span>
                    <span className="chip">RLHF · DPO</span>
                    <span className="chip">GRPO</span>
                    <span className="chip">Python / TypeScript</span>
                </div>
                <div className="lander-btns">
                    {first && (
                        <button className="btn btn-primary" onClick={() => go(first)}>
                            {t("Start reading", "학습 시작")}
                        </button>
                    )}
                    <a className="btn btn-ghost" href={REPO} target="_blank" rel="noopener noreferrer">GitHub</a>
                </div>
            </div>

            <HeroPanel/>

            <SiteHighlights/>

            <div className="lander-cats">
                {SECTIONS.map((sec, si) => (
                    <div key={sec.id} className="lander-cat">
                        <div className="part-head">
                            <h3>
                                <span className="part-index">{["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][si]}</span>
                                {pick(lang, sec.title)}
                                <a className="part-intro" onClick={() => goSection(sec.id)}>
                                    Introduction →
                                </a>
                            </h3>
                            <p className="part-desc">{pick(lang, sec.desc)}</p>
                        </div>
                        <div className="card-grid">
                            {sec.algorithms.map((a) => (
                                <AlgoCard key={a.slug} slug={a.slug} section={a.section} title={a.title}
                                          blurb={a.blurb}
                                          onOpen={a.contents ? () => go(a.slug) : undefined}/>
                            ))}
                        </div>
                    </div>
                ))}
            </div>
        </main>
    )
}

export default Home
