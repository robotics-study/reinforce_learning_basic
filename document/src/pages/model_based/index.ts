import {ISection} from "../../../types/global";

const section: ISection = {
    id: "model_based",
    title: {en: "Model-Based RL", ko: "모델 기반 강화학습"},
    desc: {
        en: "Learn or use a model and plan with it. Sampling-based control plans over learned dynamics, tree " +
            "search plans over game moves, and world models train the policy inside imagination.",
        ko: "모델을 배우거나 이용해 계획한다. 학습한 동역학 위에서 표본으로 제어를 " +
            "찾고, 게임의 수를 트리로 탐색하고, world model 안에서 상상한 경험으로 " +
            "정책을 학습한다.",
    },
    sections: [],
    algorithms: [
        {
            slug: "cem_mpc",
            title: {en: "Learned Dynamics and MPC", ko: "학습한 동역학과 MPC"},
            section: "model_based",
        },
        {
            slug: "mcts",
            title: {en: "Monte Carlo Tree Search", ko: "Monte Carlo Tree Search"},
            section: "model_based",
        },
        {
            slug: "alphazero",
            title: {en: "AlphaZero", ko: "AlphaZero"},
            section: "model_based",
        },
        {
            slug: "world_model",
            title: {en: "World Models and Dreamer", ko: "World Model과 Dreamer"},
            section: "model_based",
        },
    ],
}

export default section
