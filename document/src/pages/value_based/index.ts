import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "value_based",
    title: {en: "Deep Value Methods", ko: "Deep Value Methods"},
    desc: {
        en: "Q-learning with function approximation. The section covers linear features and their instability, DQN, " +
            "four later corrections to it, and networks that predict the distribution of the return.",
        ko: "Function approximation을 쓰는 Q-learning. Linear feature와 그 불안정성, DQN, DQN을 고친 네 가지 방법, " +
            "return의 분포를 예측하는 신경망을 다룬다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Generalization with Shared Weights", ko: "가중치 공유와 generalization"},
        {en: "Methods in This Section", ko: "이 갈래의 방법들"},
        {en: "What Is Guaranteed", ko: "보장되는 것"},
        {en: "Notation", ko: "표기"},
    ],
    algorithms: [
        {
            slug: "function_approximation",
            title: {en: "Function Approximation", ko: "Function Approximation"},
            section: "value_based",
            blurb: {
                en: "Values computed from features of the state. Tile coding solves mountain car, and Baird's " +
                    "counterexample shows the same update diverging on off-policy data.",
                ko: "상태의 feature로 value를 계산한다. Tile coding으로 mountain car를 풀고, 같은 갱신식이 off-policy " +
                    "데이터에서 발산하는 Baird의 반례를 돌려 본다.",
            },
            contents: lazy(() => import("./function_approximation")),
            sections: [
                {en: "Linear Features and Tile Coding", ko: "Linear feature와 tile coding"},
                {en: "Semi-Gradient TD", ko: "Semi-gradient TD"},
                {en: "Projected Bellman Error and the TD Fixed Point", ko: "Projected Bellman error와 TD fixed point"},
                {en: "The Deadly Triad and Baird's Counterexample", ko: "Deadly triad와 Baird의 반례"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "dqn",
            title: {en: "Deep Q-Network", ko: "Deep Q-Network"},
            section: "value_based",
            blurb: {
                en: "Q-learning with a neural network. A replay buffer decorrelates the samples, and a target " +
                    "network keeps the regression target fixed.",
                ko: "신경망을 쓰는 Q-learning. Replay buffer가 sample 사이의 correlation을 줄이고, target network가 회귀의 " +
                    "target을 고정한다.",
            },
            contents: lazy(() => import("./dqn")),
            sections: [
                {en: "Approximating Q with a Neural Network", ko: "Neural Network로 Q 근사하기"},
                {en: "The Deadly Triad", ko: "Deadly triad"},
                {en: "Replay Buffer and Target Network", ko: "Replay buffer와 target network"},
                {en: "The Huber Loss on a Minibatch", ko: "Minibatch로 계산하는 Huber 손실"},
                {en: "Reward and Input Scale", ko: "보상과 입력의 크기"},
                {en: "Evaluating a Trained Agent", ko: "학습한 agent의 평가"},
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
            blurb: {
                en: "Double DQN, dueling networks, prioritized replay and n-step returns, each with its own switch and " +
                    "measured separately on cart-pole.",
                ko: "Double DQN, dueling network, prioritized replay, n-step return. 하나씩 켜고 끄면서 cart-pole에서 " +
                    "효과를 잰다.",
            },
            contents: lazy(() => import("./dqn_extensions")),
            sections: [
                {en: "Double DQN", ko: "Double DQN"},
                {en: "Dueling Networks", ko: "Dueling network"},
                {en: "Prioritized Experience Replay", ko: "Prioritized Experience Replay"},
                {en: "N-Step Returns and Rainbow", ko: "N-step return과 Rainbow"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "qr_dqn",
            title: {en: "Distributional RL", ko: "Distributional RL"},
            section: "value_based",
            blurb: {
                en: "QR-DQN learns the quantiles of the return and not only its mean. A robot chooses between a short " +
                    "risky gap and a long safe route.",
                ko: "QR-DQN은 return의 평균과 함께 quantile을 배운다. 로봇이 짧고 위험한 틈과 멀고 안전한 길 중 하나를 " +
                    "고른다.",
            },
            contents: lazy(() => import("./qr_dqn")),
            sections: [
                {en: "Distributional Bellman Operator", ko: "Distributional Bellman operator"},
                {en: "Categorical and Quantile Representations", ko: "Categorical 표현과 quantile 표현"},
                {en: "Quantile Regression and the Quantile Huber Loss", ko: "Quantile regression과 quantile Huber loss"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
    ],
}

export default section
