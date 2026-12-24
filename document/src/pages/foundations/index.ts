import {ISection} from "../../../types/global";

const section: ISection = {
    id: "foundations",
    title: {en: "Foundations", ko: "기초"},
    desc: {
        en: "What reinforcement learning optimizes. Bandits isolate exploration, Markov decision processes add " +
            "state and time, and dynamic programming solves them when the model is known.",
        ko: "강화학습이 무엇을 최적화하는지 다룬다. bandit으로 탐색 문제만 떼어 보고, " +
            "Markov decision process에서 상태와 시간을 더한 뒤, 모델을 알 때의 해법인 dynamic " +
            "programming을 배운다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "bandit",
            title: {en: "Multi-Armed Bandits", ko: "Multi-Armed Bandit"},
            section: "foundations",
        },
        {
            slug: "mdp",
            title: {en: "MDPs and Bellman Equations", ko: "MDP와 Bellman 방정식"},
            section: "foundations",
        },
        {
            slug: "dynamic_programming",
            title: {en: "Dynamic Programming", ko: "Dynamic Programming"},
            section: "foundations",
        },
    ],
}

export default section
