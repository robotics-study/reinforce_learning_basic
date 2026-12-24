import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "robotics",
    title: {en: "Robot Locomotion", ko: "Robot Locomotion"},
    desc: {
        en: "Walking robots in a full 3D physics simulator. A Unitree Go2 learns in the browser, contacts and motor " +
            "limits included.",
        ko: "3D 물리 시뮬레이터에서 걷는 로봇을 학습시킨다. Unitree Go2가 접촉과 모터의 한계까지 계산하는 환경에서 " +
            "브라우저로 직접 배운다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Why Walking Is Difficult", ko: "보행이 어려운 이유"},
        {en: "The Simulator", ko: "시뮬레이터"},
        {en: "Methods Used for Legged Robots", ko: "다리 로봇에 쓰는 방법"},
    ],
    algorithms: [
        {
            slug: "go2_walk",
            title: {en: "Go2 Walking with ARS", ko: "ARS로 배우는 Go2 보행"},
            section: "robotics",
            blurb: {
                en: "A four-legged robot learns to walk in under a minute. Augmented Random Search changes the policy at " +
                    "random and keeps what makes whole rollouts better.",
                ko: "사족보행 로봇이 1분 안에 걷는 법을 배운다. Augmented Random Search는 정책을 무작위로 바꿔 보고 rollout " +
                    "전체의 성적이 좋아지는 쪽으로 옮긴다.",
            },
            contents: lazy(() => import("./go2_walk")),
            sections: [
                {en: "State, Action, and Reward", ko: "상태, 행동, 보상"},
                {en: "Searching in the Space of Weights", ko: "가중치 공간에서 탐색하기"},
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
