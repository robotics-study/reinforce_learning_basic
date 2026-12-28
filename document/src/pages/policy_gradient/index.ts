import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "policy_gradient",
    title: {en: "Policy Gradients", ko: "Policy Gradient"},
    desc: {
        en: "Optimize the policy directly. REINFORCE follows a noisy gradient, actor-critic methods reduce its " +
            "variance, and TRPO and PPO bound how far one update may move the policy.",
        ko: "정책을 직접 최적화한다. REINFORCE는 noise가 큰 기울기를 따르고, actor-critic은 " +
            "그 분산을 줄인다. TRPO와 PPO는 한 번의 갱신이 정책을 얼마나 바꿀 수 " +
            "있는지 제한한다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Optimizing the Policy Directly", ko: "정책을 직접 최적화하기"},
        {en: "The Common Problem and the Score Function", ko: "공통 문제와 score function"},
        {en: "How the Methods Differ", ko: "방법들의 차이"},
        {en: "Notation and Background", ko: "표기와 배경"},
    ],
    algorithms: [
        {
            slug: "reinforce",
            title: {en: "REINFORCE", ko: "REINFORCE"},
            section: "policy_gradient",
            blurb: {
                en: "Raises the probability of actions in proportion to the return that followed. Reward-to-go and a " +
                    "learned baseline remove much of the noise without adding bias.",
                ko: "행동 뒤에 얻은 return에 비례해 그 행동의 확률을 높인다. Reward-to-go와 학습한 baseline을 쓰면 " +
                    "편향 없이 noise를 크게 줄일 수 있다.",
            },
            contents: lazy(() => import("./reinforce")),
            sections: [
                {en: "The Objective and Its Gradient", ko: "Objective와 그 기울기"},
                {en: "Reward-to-Go and the Baseline", ko: "Reward-to-go와 baseline"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "a2c",
            title: {en: "Actor-Critic and GAE", ko: "Actor-Critic과 GAE"},
            section: "policy_gradient",
            blurb: {
                en: "A critic estimates state values so that the actor can learn after a few steps. The parameter λ of " +
                    "GAE sets how much of the advantage comes from the critic.",
                ko: "Critic이 state value를 추정하므로 actor는 몇 스텝만 모아도 배울 수 있다. Advantage를 구할 때 critic을 " +
                    "얼마나 믿을지는 GAE의 λ가 정한다.",
            },
            contents: lazy(() => import("./a2c")),
            sections: [
                {en: "Advantage and the TD Error", ko: "Advantage와 TD error"},
                {en: "Generalized Advantage Estimation", ko: "Generalized Advantage Estimation"},
                {en: "Entropy Bonus and Parallel Environments", ko: "Entropy bonus와 병렬 환경"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "trpo",
            title: {en: "TRPO", ko: "TRPO"},
            section: "policy_gradient",
            blurb: {
                en: "Takes the best step for which the KL divergence between the old and the new policy stays below a " +
                    "chosen radius, using the natural gradient and a line search.",
                ko: "예전 정책과 새 정책의 KL divergence가 정한 반지름을 넘지 않는 범위에서 가장 좋은 step을 고른다. natural " +
                    "gradient와 line search를 쓴다.",
            },
            contents: lazy(() => import("./trpo")),
            sections: [
                {en: "Performance Difference and the Surrogate Objective", ko: "Performance difference와 surrogate objective"},
                {en: "The Trust Region", ko: "Trust region"},
                {en: "Natural Gradient by Conjugate Gradient", ko: "Conjugate gradient로 구하는 natural gradient"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "ppo",
            title: {en: "PPO", ko: "PPO"},
            section: "policy_gradient",
            blurb: {
                en: "Clips the probability ratio so that moving the policy too far does not increase the objective. One batch then serves " +
                    "several epochs of ordinary gradient steps.",
                ko: "Probability ratio를 clipping해서 정책을 너무 멀리 옮겨도 objective가 커지지 않게 만든다. 그래서 batch 하나로 평범한 gradient 갱신을 " +
                    "여러 epoch 할 수 있다.",
            },
            contents: lazy(() => import("./ppo")),
            sections: [
                {en: "The Surrogate Objective and Its Range", ko: "Surrogate objective와 그 유효 범위"},
                {en: "The Clipped Objective", ko: "Clipping을 쓴 objective"},
                {en: "The KL Penalty Variant", ko: "KL penalty를 쓰는 변형"},
                {en: "Advantages and Value Targets", ko: "Advantage와 value target"},
                {en: "Details That Affect the Result", ko: "결과를 좌우하는 구현 세부"},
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
