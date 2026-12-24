import {ISection} from "../../../types/global";

const section: ISection = {
    id: "continuous",
    title: {en: "Continuous Control", ko: "연속 제어"},
    desc: {
        en: "Off-policy learning with real-valued actions, the setting of most robots. DDPG differentiates " +
            "through the critic, TD3 corrects its overestimation, and SAC adds entropy.",
        ko: "행동이 실수인 문제를 off-policy로 푼다. 로봇 대부분이 여기에 해당한다. " +
            "DDPG는 critic을 미분해 정책을 고치고, TD3는 과대평가를 바로잡으며, SAC는 " +
            "entropy를 더한다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "ddpg",
            title: {en: "DDPG", ko: "DDPG"},
            section: "continuous",
        },
        {
            slug: "td3",
            title: {en: "TD3", ko: "TD3"},
            section: "continuous",
        },
        {
            slug: "sac",
            title: {en: "SAC", ko: "SAC"},
            section: "continuous",
        },
    ],
}

export default section
