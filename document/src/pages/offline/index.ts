import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "offline",
    title: {en: "Learning from Data", ko: "Offline RL과 Imitation Learning"},
    desc: {
        en: "Learn a policy from a fixed dataset. Imitation learning copies an expert, and offline RL uses logged " +
            "rewards to do better than the behaviour policy that recorded them.",
        ko: "고정된 데이터에서 정책을 배운다. Imitation learning은 expert를 따라 하고, offline RL은 기록된 보상을 써서 " +
            "데이터를 만든 정책보다 나은 정책을 찾는다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Learning from a Fixed Dataset", ko: "고정된 데이터에서 배우기"},
        {en: "Stitching Trajectories", ko: "Trajectory stitching"},
        {en: "Comparison of the Methods", ko: "방법 비교"},
        {en: "Notation and Prerequisites", ko: "표기와 배경지식"},
    ],
    algorithms: [
        {
            slug: "behavior_cloning",
            title: {en: "Behavior Cloning and DAgger", ko: "Behavior Cloning과 DAgger"},
            section: "offline",
            blurb: {
                en: "Imitate an expert by supervised learning. Small mistakes add up unless the expert also labels the states that the learner visits.",
                ko: "Expert의 행동을 supervised learning으로 따라 한다. 작은 실수가 쌓이는 이유와 이를 줄이는 DAgger를 다룬다.",
            },
            contents: lazy(() => import("./behavior_cloning")),
            sections: [
                {en: "Imitation as Maximum Likelihood", ko: "Maximum likelihood로 보는 imitation"},
                {en: "Compounding Error and DAgger", ko: "Compounding error와 DAgger"},
                {en: "A Problem That Attains Quadratic Growth", ko: "이차로 커지는 예제"},
                {en: "The Guarantee of DAgger", ko: "DAgger의 보장"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "cql",
            title: {en: "Conservative Q-Learning", ko: "Conservative Q-Learning"},
            section: "offline",
            blurb: {
                en: "Q-learning on a fixed dataset overestimates actions it has never seen. One extra loss term keeps those values low.",
                ko: "고정된 데이터로 Q-learning을 하면 본 적 없는 행동의 Q-value가 overestimate된다. 손실에 항 하나를 더해 이를 낮춘다.",
            },
            contents: lazy(() => import("./cql")),
            sections: [
                {en: "Extrapolation Error on Unseen Actions", ko: "데이터에 없는 행동의 extrapolation error"},
                {en: "The Conservative Objective", ko: "Conservative objective"},
                {en: "Values in a Single State", ko: "상태 하나에서 본 value"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "iql",
            title: {en: "Implicit Q-Learning", ko: "Implicit Q-Learning"},
            section: "offline",
            blurb: {
                en: "Learn the value of the best logged action with an asymmetric regression, without evaluating any action outside the data.",
                ko: "좌우가 다른 회귀 손실로 기록된 행동 가운데 가장 좋은 것의 value를 배운다. 데이터에 없는 행동은 평가하지 않는다.",
            },
            contents: lazy(() => import("./iql")),
            sections: [
                {en: "Learning Without Querying Unseen Actions", ko: "데이터에 없는 행동을 묻지 않는 학습"},
                {en: "Expectile Regression", ko: "Expectile regression"},
                {en: "In-Sample Q-Learning and Policy Extraction", ko: "In-sample Q-learning과 policy extraction"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "decision_transformer",
            title: {en: "Decision Transformer", ko: "Decision Transformer"},
            section: "offline",
            blurb: {
                en: "A small causal transformer predicts the next action from the past and a requested return.",
                ko: "작은 causal transformer가 지난 기록과 요청받은 return을 보고 다음 행동을 예측한다.",
            },
            contents: lazy(() => import("./decision_transformer")),
            sections: [
                {en: "Trajectories Conditioned on the Return-to-Go", ko: "Return-to-go를 조건으로 준 trajectory"},
                {en: "Causal Self-Attention", ko: "Causal self-attention"},
                {en: "Combining Parts of Different Trajectories", ko: "서로 다른 trajectory의 연결"},
                {en: "Stochastic Outcomes", ko: "Stochastic한 결과"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "diffusion_policy",
            title: {en: "Diffusion Policy", ko: "Diffusion Policy"},
            section: "offline",
            blurb: {
                en: "Turn random noise into a sequence of actions step by step, and keep both ways around an obstacle.",
                ko: "Noise를 조금씩 걷어 내며 행동 시퀀스를 만든다. 장애물을 피하는 길이 둘이면 둘 다 배운다.",
            },
            contents: lazy(() => import("./diffusion_policy")),
            sections: [
                {en: "Several Valid Actions in One State", ko: "한 상태에 옳은 행동이 여럿일 때"},
                {en: "Denoising an Action Sequence", ko: "Action sequence의 denoising"},
                {en: "One Reverse Step with Numbers", ko: "숫자로 계산한 reverse step"},
                {en: "Sampling with Fewer Steps", ko: "더 적은 단계로 sampling하기"},
                {en: "Receding Horizon Control", ko: "Receding horizon control"},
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
