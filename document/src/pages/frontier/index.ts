import {ISection} from "../../../types/global";

const section: ISection = {
    id: "frontier",
    title: {en: "Frontiers", ko: "최신 주제"},
    desc: {
        en: "Where the field is now: exploration driven by novelty, policies that survive the jump from " +
            "simulation to a real robot, and learning from human preferences and verifiable rewards, which trains " +
            "today's language models.",
        ko: "지금 연구가 향하는 곳을 다룬다. 새로움을 좇는 탐색, 시뮬레이션에서 " +
            "실제 로봇으로 옮겨도 무너지지 않는 정책, 그리고 오늘날의 언어 모델을 " +
            "학습시키는 선호 학습과 검증 가능한 보상을 배운다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "rnd",
            title: {en: "Curiosity and RND", ko: "호기심과 RND"},
            section: "frontier",
        },
        {
            slug: "domain_randomization",
            title: {en: "Domain Randomization", ko: "Domain Randomization"},
            section: "frontier",
        },
        {
            slug: "rlhf",
            title: {en: "RLHF", ko: "RLHF"},
            section: "frontier",
        },
        {
            slug: "dpo",
            title: {en: "Direct Preference Optimization", ko: "Direct Preference Optimization"},
            section: "frontier",
        },
        {
            slug: "grpo",
            title: {en: "GRPO and Reasoning", ko: "GRPO와 추론 학습"},
            section: "frontier",
        },
    ],
}

export default section
