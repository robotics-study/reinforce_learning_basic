import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "tabular",
    title: {en: "Tabular Methods", ko: "Tabular Methods"},
    desc: {
        en: "Learning without a model, one table entry per state. Monte Carlo waits for the return, " +
            "temporal-difference learning bootstraps, and Sarsa and Q-learning turn both into control.",
        ko: "모델 없이 상태마다 값 하나를 표에 적으며 배운다. Monte Carlo는 return이 나올 " +
            "때까지 기다리고, temporal-difference 학습은 다른 추정값으로 추정값을 고친다. " +
            "Sarsa와 Q-learning은 이를 control로 확장한다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Learning from Sampled Transitions", ko: "경험한 transition으로 배우기"},
        {en: "Prediction, Control, and Exploration", ko: "Prediction, control, exploration"},
        {en: "Comparison of the Methods", ko: "방법 비교"},
        {en: "What Each Method Assumes", ko: "방법마다 필요한 가정"},
        {en: "Notation and Prerequisites", ko: "표기와 배경지식"},
    ],
    algorithms: [
        {
            slug: "monte_carlo",
            title: {en: "Monte Carlo Control", ko: "Monte Carlo Control"},
            section: "tabular",
            blurb: {
                en: "Averages the returns of complete episodes, without a model and without bootstrapping. " +
                    "Covers ε-soft control and off-policy evaluation with ordinary and weighted importance sampling.",
                ko: "모델도 bootstrap도 쓰지 않고, 끝까지 진행한 episode의 return을 평균한다. ε-soft 정책을 쓰는 control과 " +
                    "ordinary, weighted importance sampling을 쓰는 off-policy evaluation을 다룬다.",
            },
            contents: lazy(() => import("./monte_carlo")),
            sections: [
                {en: "Averaging Returns", ko: "Return의 평균으로 value 추정하기"},
                {en: "Control with ε-Soft Policies", ko: "ε-soft 정책을 쓰는 control"},
                {en: "Off-Policy Evaluation by Importance Sampling", ko: "Importance sampling을 쓰는 off-policy evaluation"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "td_learning",
            title: {en: "TD Learning and TD(λ)", ko: "TD 학습과 TD(λ)"},
            section: "tabular",
            blurb: {
                en: "Updates a value after every step with the estimate of the next state. Compares TD(0), n-step " +
                    "returns, eligibility traces, and true online TD(λ) on a random walk with known values.",
                ko: "다음 상태의 추정값을 써서 스텝마다 value를 고친다. 참값을 아는 random walk에서 TD(0), n-step return, " +
                    "eligibility trace, true online TD(λ)를 비교한다.",
            },
            contents: lazy(() => import("./td_learning")),
            sections: [
                {en: "TD(0) and the TD Error", ko: "TD(0)와 TD error"},
                {en: "n-Step Returns", ko: "n-step return"},
                {en: "The λ-Return and Eligibility Traces", ko: "λ-return과 eligibility trace"},
                {en: "Batch Updating and Certainty Equivalence", ko: "Batch 갱신과 certainty equivalence"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "sarsa",
            title: {en: "Sarsa and Expected Sarsa", ko: "Sarsa와 Expected Sarsa"},
            section: "tabular",
            blurb: {
                en: "On-policy control: learns the value of the policy that acts, exploration included. Expected Sarsa " +
                    "averages over the next action, which removes one source of variance.",
                ko: "On-policy control. Exploration까지 포함해 지금 행동하는 정책의 value를 배운다. Expected Sarsa는 다음 행동에 대해 " +
                    "평균을 내서 분산의 원인 하나를 없앤다.",
            },
            contents: lazy(() => import("./sarsa")),
            sections: [
                {en: "TD Learning for Action Values", ko: "Action value의 TD 학습"},
                {en: "Expected Sarsa", ko: "Expected Sarsa"},
                {en: "Updates Computed by Hand", ko: "손으로 계산한 갱신"},
                {en: "n-Step Sarsa and Sarsa(λ)", ko: "n-step Sarsa와 Sarsa(λ)"},
                {en: "On-Policy and Off-Policy Targets on the Cliff", ko: "절벽에서 비교한 on-policy와 off-policy target"},
                {en: "Convergence of On-Policy Control", ko: "On-policy control의 수렴"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "q_learning",
            title: {en: "Q-Learning", ko: "Q-Learning"},
            section: "tabular",
            blurb: {
                en: "Learns the value of the optimal policy while exploring with any other. One max in the " +
                    "update makes it off-policy, and Double Q-learning removes the bias that max brings.",
                ko: "어떤 방법으로 exploration을 하든 optimal policy의 value를 배운다. 갱신식의 max 하나가 off-policy 학습을 가능하게 " +
                    "하고, 그 max가 만드는 bias는 Double Q-learning이 없앤다.",
            },
            contents: lazy(() => import("./q_learning")),
            sections: [
                {en: "Learning the Optimal Value Directly", ko: "Optimal Value를 직접 배우기"},
                {en: "Updates Computed by Hand", ko: "손으로 계산한 갱신"},
                {en: "Cliff Walking Example", ko: "Cliff Walking 예제"},
                {en: "Convergence to the Optimal Value", ko: "Optimal value로의 수렴"},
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
            blurb: {
                en: "Stores observed transitions in a model and replays them as extra Q-learning updates. Includes " +
                    "prioritized sweeping and Dyna-Q+ for mazes that change.",
                ko: "관측한 transition을 모델에 저장하고 추가 Q-learning 갱신에 다시 쓴다. Prioritized sweeping과, 바뀌는 미로에 " +
                    "쓰는 Dyna-Q+를 함께 다룬다.",
            },
            contents: lazy(() => import("./dyna_q")),
            sections: [
                {en: "Planning with a Learned Model", ko: "배운 모델로 planning하기"},
                {en: "How a Reward Spreads During Planning", ko: "Planning에서 보상이 퍼지는 과정"},
                {en: "Prioritized Sweeping", ko: "Prioritized sweeping"},
                {en: "Error of the Model and Its Effect on the Values", ko: "모델 오차가 value에 미치는 영향"},
                {en: "Changing Environments and Dyna-Q+", ko: "환경 변화와 Dyna-Q+"},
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
