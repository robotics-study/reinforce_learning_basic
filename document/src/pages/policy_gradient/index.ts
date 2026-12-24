import {ISection} from "../../../types/global";

const section: ISection = {
    id: "policy_gradient",
    title: {en: "Policy Gradients", ko: "정책 경사"},
    desc: {
        en: "Optimize the policy directly. REINFORCE follows a noisy gradient, actor-critic methods reduce its " +
            "variance, and TRPO and PPO bound how far one update may move the policy.",
        ko: "정책을 직접 최적화한다. REINFORCE는 잡음이 큰 기울기를 따르고, actor-critic은 " +
            "그 분산을 줄인다. TRPO와 PPO는 한 번의 갱신이 정책을 얼마나 바꿀 수 " +
            "있는지 제한한다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "reinforce",
            title: {en: "REINFORCE", ko: "REINFORCE"},
            section: "policy_gradient",
        },
        {
            slug: "a2c",
            title: {en: "Actor-Critic and GAE", ko: "Actor-Critic과 GAE"},
            section: "policy_gradient",
        },
        {
            slug: "trpo",
            title: {en: "TRPO", ko: "TRPO"},
            section: "policy_gradient",
        },
        {
            slug: "ppo",
            title: {en: "PPO", ko: "PPO"},
            section: "policy_gradient",
        },
    ],
}

export default section
