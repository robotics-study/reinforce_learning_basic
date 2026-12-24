import {ISection} from "../../../types/global";

const section: ISection = {
    id: "offline",
    title: {en: "Learning from Data", ko: "데이터에서 배우기"},
    desc: {
        en: "Learn from a fixed dataset instead of trial and error. Imitation copies an expert, offline RL " +
            "improves on the data while staying close to it, and sequence and diffusion models treat control as " +
            "generation.",
        ko: "시행착오 대신 고정된 데이터에서 배운다. 모방 학습은 전문가를 따라 " +
            "하고, offline 강화학습은 데이터 가까이에 머물면서 그보다 나은 정책을 " +
            "찾는다. 시퀀스 모델과 diffusion 모델은 제어를 생성 문제로 푼다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "behavior_cloning",
            title: {en: "Behavior Cloning and DAgger", ko: "Behavior Cloning과 DAgger"},
            section: "offline",
        },
        {
            slug: "cql",
            title: {en: "Conservative Q-Learning", ko: "Conservative Q-Learning"},
            section: "offline",
        },
        {
            slug: "iql",
            title: {en: "Implicit Q-Learning", ko: "Implicit Q-Learning"},
            section: "offline",
        },
        {
            slug: "decision_transformer",
            title: {en: "Decision Transformer", ko: "Decision Transformer"},
            section: "offline",
        },
        {
            slug: "diffusion_policy",
            title: {en: "Diffusion Policy", ko: "Diffusion Policy"},
            section: "offline",
        },
    ],
}

export default section
