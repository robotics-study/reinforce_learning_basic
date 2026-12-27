import {lazy} from "react";
import {ISection} from "../../../types/global";

const TAIL = [
    {en: "Properties and Complexity", ko: "성질과 복잡도"},
    {en: "The Algorithm", ko: "알고리즘"},
    {en: "Demo", ko: "Demo"},
    {en: "Implementation", ko: "Implementation"},
    {en: "References", ko: "References"},
]

const section: ISection = {
    id: "frontier",
    title: {en: "Frontiers", ko: "최신 주제"},
    desc: {
        en: "Exploration bonuses for sparse rewards, policies that transfer from simulation to a real robot, and " +
            "training language models with human preferences and verifiable rewards.",
        ko: "보상이 드문 과제를 위한 exploration bonus, 시뮬레이션에서 배워 실제 로봇에 쓰는 정책, 사람의 preference와 " +
            "검증 가능한 보상으로 언어 모델을 학습시키는 방법을 다룬다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Where the Reward Comes From", ko: "보상의 출처"},
        {en: "Pages in This Section", ko: "이 대분류의 페이지"},
        {en: "Text Generation as an MDP", ko: "MDP로 본 문장 생성"},
        {en: "The Toy Language Model", ko: "Toy language model"},
    ],
    algorithms: [
        {
            slug: "rnd",
            title: {en: "Curiosity and RND", ko: "Curiosity와 RND"},
            section: "frontier",
            blurb: {
                en: "Exploration when the reward is almost always zero. A network trained to imitate a fixed random " +
                    "network makes large errors in unfamiliar states, and the error is paid as a bonus.",
                ko: "보상이 거의 항상 0인 과제의 exploration. 고정된 무작위 신경망을 흉내 내도록 학습한 신경망은 낯선 상태에서 " +
                    "크게 틀리고, 그 오차를 bonus로 준다.",
            },
            contents: lazy(() => import("./rnd")),
            sections: [
                {en: "Sparse Rewards and Count-Based Bonuses", ko: "Sparse reward와 count-based bonus"},
                {en: "Prediction Error and the Noisy-TV Problem", ko: "예측 오차와 noisy-TV 문제"},
                {en: "Random Network Distillation", ko: "Random Network Distillation"},
                ...TAIL,
            ],
        },
        {
            slug: "domain_randomization",
            title: {en: "Domain Randomization", ko: "Domain Randomization"},
            section: "frontier",
            blurb: {
                en: "Training over many versions of the simulator, so that the policy still works when the physical " +
                    "constants of the real robot differ from the nominal ones.",
                ko: "물리 상수가 조금씩 다른 시뮬레이터 여러 개에서 학습해, 실제 로봇의 상수가 기준값과 달라도 동작하는 " +
                    "정책을 얻는다.",
            },
            contents: lazy(() => import("./domain_randomization")),
            sections: [
                {en: "The Reality Gap", ko: "Reality gap"},
                {en: "Randomizing the Dynamics", ko: "Dynamics randomization"},
                {en: "Teacher Policies and Online Adaptation", ko: "Teacher policy와 online adaptation"},
                ...TAIL,
            ],
        },
        {
            slug: "rlhf",
            title: {en: "RLHF", ko: "RLHF"},
            section: "frontier",
            blurb: {
                en: "A reward model fitted to pairwise comparisons, and PPO that maximizes it under a KL penalty " +
                    "toward the original language model.",
                ko: "둘 중 어느 답이 나은지 비교한 데이터로 reward model을 학습하고, 원래 언어 모델에서 멀어지지 않게 KL penalty를 " +
                    "두면서 PPO로 그 보상을 높인다.",
            },
            contents: lazy(() => import("./rlhf")),
            sections: [
                {en: "A Reward Model from Comparisons", ko: "비교 데이터로 학습하는 reward model"},
                {en: "The KL-Regularized Objective", ko: "KL-regularized objective"},
                {en: "PPO on Token Sequences", ko: "Token sequence에 적용한 PPO"},
                {en: "Reward Over-Optimization", ko: "Reward over-optimization"},
                ...TAIL,
            ],
        },
        {
            slug: "dpo",
            title: {en: "Direct Preference Optimization", ko: "Direct Preference Optimization"},
            section: "frontier",
            blurb: {
                en: "Preference learning without a reward model or sampling. The closed-form optimum of the RLHF " +
                    "objective turns the comparisons into a classification loss on the policy.",
                ko: "reward model 없이 preference를 배우는 방법. RLHF objective의 최적해를 식으로 풀어, 비교 데이터를 정책에 대한 " +
                    "분류 손실로 바꾼다.",
            },
            contents: lazy(() => import("./dpo")),
            sections: [
                {en: "Deriving the Loss", ko: "손실 유도"},
                {en: "Likelihood of the Preferred Answer", ko: "Preferred 답의 likelihood"},
                {en: "IPO, KTO, and SimPO", ko: "IPO, KTO, SimPO"},
                ...TAIL,
            ],
        },
        {
            slug: "grpo",
            title: {en: "GRPO and Reasoning", ko: "GRPO와 Reasoning"},
            section: "frontier",
            blurb: {
                en: "Reinforcement learning with a program that checks answers. Several answers to the same question " +
                    "are compared with each other, so no value network is needed.",
                ko: "답을 검사하는 프로그램을 보상으로 쓰는 강화학습. 같은 문제에 답을 여러 개 뽑아 서로 비교하므로 value network가 필요 없다.",
            },
            contents: lazy(() => import("./grpo")),
            sections: [
                {en: "Rewards from a Verifier", ko: "Verifier가 주는 보상"},
                {en: "The Group-Relative Advantage", ko: "Group-relative advantage"},
                {en: "DeepSeek-R1 and Later Work", ko: "DeepSeek-R1과 이후 연구"},
                ...TAIL,
            ],
        },
    ],
}

export default section
