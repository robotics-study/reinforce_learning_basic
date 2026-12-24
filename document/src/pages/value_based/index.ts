import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "value_based",
    title: {en: "Deep Value Methods", ko: "심층 가치 학습"},
    desc: {
        en: "The table becomes a neural network. Function approximation brings instability, DQN tames it with " +
            "replay and a target network, and later work fixes its biases and learns whole return distributions.",
        ko: "표 대신 신경망을 쓴다. 함수 근사는 불안정성을 가져오고, DQN은 replay와 " +
            "target network로 이를 다스린다. 이후 연구는 DQN의 편향을 고치고 return의 분포 " +
            "전체를 학습한다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "function_approximation",
            title: {en: "Function Approximation", ko: "함수 근사"},
            section: "value_based",
        },
        {
            slug: "dqn",
            title: {en: "Deep Q-Network", ko: "Deep Q-Network"},
            section: "value_based",
            blurb: {
                en: "Q-learning with a neural network. A replay buffer decorrelates the samples, and a target " +
                    "network keeps the regression target still.",
                ko: "신경망을 쓰는 Q-learning. replay buffer가 표본 사이의 상관을 끊고, target network가 회귀의 " +
                    "target을 붙잡아 둔다.",
            },
            contents: lazy(() => import("./dqn")),
            sections: [
                {en: "Approximating Q with a Neural Network", ko: "Neural Network로 Q 근사하기"},
                {en: "Replay Buffer and Target Network", ko: "Replay buffer와 target network"},
                {en: "Reward and Input Scale", ko: "보상과 입력의 크기"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "dqn_extensions",
            title: {en: "Double, Dueling, Prioritized", ko: "Double, Dueling, Prioritized"},
            section: "value_based",
        },
        {
            slug: "qr_dqn",
            title: {en: "Distributional RL", ko: "Distributional RL"},
            section: "value_based",
        },
    ],
}

export default section
