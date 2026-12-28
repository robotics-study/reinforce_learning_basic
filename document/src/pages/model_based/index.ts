import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "model_based",
    title: {en: "Model-Based RL", ko: "Model-Based RL"},
    desc: {
        en: "Learn or use a model and plan with it. Sampling-based control plans over learned dynamics, tree " +
            "search plans over game moves, and world models train the policy on imagined trajectories.",
        ko: "모델을 배우거나 이용해 planning한다. 학습한 dynamics 위에서 sample로 제어를 " +
            "찾고, 게임의 수를 tree search로 찾고, world model이 만든 imagined trajectory로 " +
            "정책을 학습한다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "Models and Planning", ko: "모델과 planning"},
        {en: "Learned Models and Their Errors", ko: "학습한 모델과 그 오차"},
        {en: "Pages in This Section", ko: "이 대분류의 페이지"},
        {en: "What Each Method Assumes", ko: "방법마다 필요한 가정"},
    ],
    algorithms: [
        {
            slug: "cem_mpc",
            title: {en: "Learned Dynamics and MPC", ko: "Learned Dynamics와 MPC"},
            section: "model_based",
            blurb: {
                en: "An ensemble of networks learns how a pendulum moves, and the cross-entropy method plans on it at " +
                    "every step. The pendulum swings up after a few episodes.",
                ko: "신경망 ensemble이 진자의 움직임을 배우고, cross-entropy method가 매 스텝 그 위에서 planning한다. Episode 몇 번 " +
                    "만에 진자가 선다.",
            },
            contents: lazy(() => import("./cem_mpc")),
            sections: [
                {en: "Probabilistic Ensemble Dynamics Model", ko: "Probabilistic ensemble dynamics model"},
                {en: "Planning with the Cross-Entropy Method", ko: "Cross-entropy method를 쓴 planning"},
                {en: "Compounding Model Error", ko: "Compounding error"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "mcts",
            title: {en: "Monte Carlo Tree Search", ko: "Monte Carlo Tree Search"},
            section: "model_based",
            blurb: {
                en: "Plays many random rollouts from the current position and grows a tree toward the promising moves. The demo shows " +
                    "the statistics and lets you play against the search.",
                ko: "현재 자리에서 random rollout을 많이 두고, 유망해 보이는 쪽으로 트리를 키운다. 통계가 변하는 것을 보고 직접 상대해 " +
                    "볼 수 있다.",
            },
            contents: lazy(() => import("./mcts")),
            sections: [
                {en: "Evaluating Moves with Random Rollouts", ko: "Random rollout으로 수 평가하기"},
                {en: "UCT and the Four Phases", ko: "UCT와 네 단계"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "alphazero",
            title: {en: "AlphaZero", ko: "AlphaZero"},
            section: "model_based",
            blurb: {
                en: "A network guides the tree search and is trained on what the search finds, using only games against " +
                    "itself. It learns tic-tac-toe in the browser.",
                ko: "신경망이 tree search를 이끌고, search가 찾은 결과로 다시 학습한다. Self-play만으로 브라우저에서 " +
                    "tic-tac-toe를 배운다.",
            },
            contents: lazy(() => import("./alphazero")),
            sections: [
                {en: "A Network for Policy and Value", ko: "정책과 value를 함께 내는 신경망"},
                {en: "PUCT Search", ko: "PUCT search"},
                {en: "Self-Play and Policy Improvement", ko: "Self-play와 policy improvement"},
                {en: "MuZero: Search in a Learned Model", ko: "MuZero: 학습한 모델에서의 search"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "world_model",
            title: {en: "World Models and Dreamer", ko: "World Model과 Dreamer"},
            section: "model_based",
            blurb: {
                en: "Learns a latent state and its dynamics from images, then trains the policy on imagined trajectories. " +
                    "The demo shows the open-loop prediction next to the real game.",
                ko: "이미지에서 latent state와 그 dynamics를 배우고, imagined trajectory로 정책을 학습한다. 데모는 open-loop prediction과 실제 게임을 나란히 " +
                    "보여 준다.",
            },
            contents: lazy(() => import("./world_model")),
            sections: [
                {en: "The Recurrent State-Space Model", ko: "Recurrent state-space model"},
                {en: "Training the World Model", ko: "World model의 학습"},
                {en: "Learning by Latent Imagination", ko: "Latent imagination으로 학습하기"},
                {en: "World Models, PlaNet, and the Dreamer Versions", ko: "World Models, PlaNet, Dreamer의 버전들"},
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
