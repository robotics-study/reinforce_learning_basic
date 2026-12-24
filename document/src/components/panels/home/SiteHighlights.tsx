import {useTr} from "../../../libs/i18n";

// 홈의 사이트 소개 카드.
const SiteHighlights = () => {
    const t = useTr()

    const cards: Array<{kicker: string; title: string; desc: string}> = [
        {
            kicker: t("demo", "데모"),
            title: t("Training runs in the browser", "브라우저에서 학습 실행"),
            desc: t(
                "Demos train from random weights in a web worker. After a parameter change, the previous " +
                "learning curve stays on the chart for comparison.",
                "데모는 무작위 가중치로 시작해 web worker에서 학습한다. 파라미터를 바꾸면 이전 학습 곡선이 " +
                "그래프에 남아 비교할 수 있다.",
            ),
        },
        {
            kicker: t("order", "순서"),
            title: t("Arranged by prerequisite", "선수 지식 순서로 배열"),
            desc: t(
                "A page uses only ideas introduced on earlier pages. The previous and next links follow this order.",
                "각 페이지는 앞 페이지에서 배운 개념만 쓴다. 이전, 다음 링크도 이 순서를 따른다.",
            ),
        },
        {
            kicker: t("equations", "수식"),
            title: t("Symbols defined under each equation", "수식 바로 아래에 기호 설명"),
            desc: t(
                "Each update rule is derived, and longer proofs can be unfolded. A list under every equation " +
                "says what its symbols mean.",
                "갱신식을 유도하고, 긴 증명은 접어 두었다. 수식마다 기호의 뜻을 바로 아래에 적었다.",
            ),
        },
        {
            kicker: t("source", "소스"),
            title: t("Python and TypeScript, no framework", "프레임워크 없는 Python, TypeScript 구현"),
            desc: t(
                "Automatic differentiation, networks, and learning rules are implemented in both languages, and " +
                "MuJoCo simulates the 3D robots. A script checks that both versions produce the same numbers.",
                "자동미분, 신경망, 학습 알고리즘을 두 언어로 직접 구현했고, 3D 로봇의 물리는 MuJoCo가 계산한다. 두 구현이 " +
                "같은 숫자를 내는지 스크립트로 확인한다.",
            ),
        },
    ]

    return (
        <div className="grid gap-4 sm:grid-cols-2 mb-12">
            {cards.map((c) => (
                <div key={c.title}
                     className="flex flex-col gap-2 rounded-[var(--radius)] border border-border bg-surface p-5 shadow-card">
                    <span className="text-xs font-bold uppercase tracking-wider"
                          style={{color: "var(--accent)"}}>{c.kicker}</span>
                    <span className="font-semibold" style={{fontSize: "1.02rem"}}>{c.title}</span>
                    <p className="m-0 text-sm text-muted leading-relaxed">{c.desc}</p>
                </div>
            ))}
        </div>
    )
}

export default SiteHighlights
