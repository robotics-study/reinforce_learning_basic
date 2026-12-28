import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "continuous",
    title: {en: "Continuous Control", ko: "Continuous Control"},
    desc: {
        en: "Off-policy learning with real-valued actions, the setting of most robots. DDPG differentiates " +
            "through the critic, TD3 corrects its overestimation, and SAC adds entropy.",
        ko: "행동이 실수인 문제를 off-policy로 푼다. 로봇 대부분이 여기에 해당한다. " +
            "DDPG는 critic을 미분해 정책을 고치고, TD3는 critic의 overestimation을 줄이며, SAC는 " +
            "entropy를 더한다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Why the Maximum over Actions Fails", ko: "행동에 대한 최댓값을 구하기 어려운 이유"},
        {en: "Differentiating the Critic", ko: "Critic을 행동으로 미분하기"},
        {en: "Two Ways to Estimate the Slope", ko: "기울기를 추정하는 두 가지 방법"},
        {en: "How the Methods Differ", ko: "방법들의 차이"},
        {en: "Robots and the Cost of Samples", ko: "로봇과 sample의 비용"},
        {en: "Notation and Background", ko: "표기와 배경"},
    ],
    algorithms: [
        {
            slug: "ddpg",
            title: {en: "DDPG", ko: "DDPG"},
            section: "continuous",
            blurb: {
                en: "An actor outputs one real-valued action and is trained on the slope of the critic. Replay and " +
                    "slowly moving target networks are taken over from DQN.",
                ko: "Actor가 실수 행동 하나를 내놓고, critic의 기울기를 따라 학습한다. Replay buffer와 target " +
                    "network는 DQN에서 가져왔고, target은 조금씩 옮긴다.",
            },
            contents: lazy(() => import("./ddpg")),
            sections: [
                {en: "The Deterministic Policy Gradient", ko: "Deterministic policy gradient"},
                {en: "Actor, Critic, and Soft Target Updates", ko: "Actor, critic, soft target update"},
                {en: "Exploration Noise", ko: "Exploration noise"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "td3",
            title: {en: "TD3", ko: "TD3"},
            section: "continuous",
            blurb: {
                en: "DDPG with two critics, delayed actor updates, and noise in the target action. The demo measures " +
                    "the error of the critic during training.",
                ko: "DDPG에 critic을 하나 더 두고, actor를 덜 자주 갱신하고, target의 행동에 noise를 더한다. " +
                    "데모에서는 학습하는 동안 critic이 얼마나 틀리는지 잰다.",
            },
            contents: lazy(() => import("./td3")),
            sections: [
                {en: "Overestimation with a Learned Actor", ko: "학습한 actor가 일으키는 overestimation"},
                {en: "Clipped Double Q-Learning", ko: "Clipped double Q-learning"},
                {en: "Delayed Updates and Target Smoothing", ko: "Delayed update와 target smoothing"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "sac",
            title: {en: "SAC", ko: "SAC"},
            section: "continuous",
            blurb: {
                en: "A random policy that is rewarded for its entropy as well as its return. The weight of the entropy " +
                    "adjusts itself during training.",
                ko: "Return과 함께 entropy도 보상으로 받는 stochastic policy를 배운다. Entropy에 붙는 계수는 " +
                    "학습하면서 스스로 조절된다.",
            },
            contents: lazy(() => import("./sac")),
            sections: [
                {en: "The Maximum-Entropy Objective", ko: "Maximum entropy objective"},
                {en: "The Soft Bellman Equation", ko: "Soft Bellman equation"},
                {en: "Soft Policy Improvement", ko: "Soft policy improvement"},
                {en: "Reparameterized Actions and tanh Squashing", ko: "행동의 reparameterization과 tanh"},
                {en: "Automatic Temperature", ko: "Temperature 자동 조절"},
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
