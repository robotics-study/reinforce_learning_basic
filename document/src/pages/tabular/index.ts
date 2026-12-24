import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "tabular",
    title: {en: "Tabular Methods", ko: "표 기반 방법"},
    desc: {
        en: "Learning without a model, one table entry per state. Monte Carlo waits for the return, " +
            "temporal-difference learning bootstraps, and Sarsa and Q-learning turn both into control.",
        ko: "모델 없이 상태마다 값 하나를 표에 적으며 배운다. Monte Carlo는 return이 나올 " +
            "때까지 기다리고, temporal-difference 학습은 추정값으로 추정값을 고친다. " +
            "Sarsa와 Q-learning은 이를 제어로 확장한다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "monte_carlo",
            title: {en: "Monte Carlo Control", ko: "Monte Carlo Control"},
            section: "tabular",
        },
        {
            slug: "td_learning",
            title: {en: "TD Learning and TD(λ)", ko: "TD 학습과 TD(λ)"},
            section: "tabular",
        },
        {
            slug: "sarsa",
            title: {en: "Sarsa and Expected Sarsa", ko: "Sarsa와 Expected Sarsa"},
            section: "tabular",
        },
        {
            slug: "q_learning",
            title: {en: "Q-Learning", ko: "Q-Learning"},
            section: "tabular",
            blurb: {
                en: "Learns the value of the optimal policy while exploring with any other. One max in the " +
                    "update makes it off-policy, and Double Q-learning removes the bias that max brings.",
                ko: "어떤 방법으로 탐색하든 optimal policy의 value를 배운다. 갱신식의 max 하나가 off-policy 학습을 가능하게 " +
                    "하고, 그 max가 만드는 bias는 Double Q-learning이 없앤다.",
            },
            contents: lazy(() => import("./q_learning")),
            sections: [
                {en: "Learning the Optimal Value Directly", ko: "Optimal Value를 직접 배우기"},
                {en: "Cliff Walking Example", ko: "Cliff Walking 예제"},
                {en: "Maximization Bias and Double Q-Learning", ko: "Maximization Bias와 Double Q-learning"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "dyna_q",
            title: {en: "Dyna-Q", ko: "Dyna-Q"},
            section: "tabular",
        },
    ],
}

export default section
