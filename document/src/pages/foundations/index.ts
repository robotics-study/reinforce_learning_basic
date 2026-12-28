import {lazy} from "react";
import {ISection} from "../../../types/global";

const section: ISection = {
    id: "foundations",
    title: {en: "Foundations", ko: "기초"},
    desc: {
        en: "What reinforcement learning optimizes. Bandits isolate exploration, Markov decision processes add " +
            "state and time, and dynamic programming solves them when the model is known.",
        ko: "강화학습이 무엇을 최적화하는지 다룬다. Bandit으로 exploration 문제만 떼어 보고, " +
            "Markov decision process에서 상태와 시간을 더한 뒤, 모델을 알 때의 해법인 dynamic " +
            "programming을 배운다.",
    },
    contents: lazy(() => import("./intro")),
    sections: [
        {en: "The Agent and the Environment", ko: "Agent와 환경"},
        {en: "Why the Problem Is Hard", ko: "이 문제가 어려운 이유"},
        {en: "Evaluation and Improvement", ko: "Evaluation과 improvement"},
        {en: "How the Sections Relax the Assumptions", ko: "대분류마다 달라지는 가정"},
        {en: "Pages in This Section", ko: "이 대분류의 페이지"},
        {en: "Background and Demos", ko: "배경 지식과 데모"},
    ],
    algorithms: [
        {
            slug: "bandit",
            title: {en: "Multi-Armed Bandits", ko: "Multi-Armed Bandit"},
            section: "foundations",
            blurb: {
                en: "Exploration without states. Five agents (ε-greedy, optimistic values, UCB1, Thompson sampling, " +
                    "gradient bandit) play the same arms, and regret measures what their exploration costs.",
                ko: "상태가 없는 문제에서 exploration만 다룬다. ε-greedy, optimistic initial value, UCB1, Thompson sampling, gradient " +
                    "bandit이 같은 arm을 당기고, exploration의 비용을 regret으로 비교한다.",
            },
            contents: lazy(() => import("./bandit")),
            sections: [
                {en: "Arms, Rewards, and Regret", ko: "Arm, 보상, regret"},
                {en: "Exploration Strategies", ko: "Exploration 방법"},
                {en: "Lower and Upper Bounds on Regret", ko: "Regret의 하한과 상한"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "mdp",
            title: {en: "MDPs and Bellman Equations", ko: "MDP와 Bellman equation"},
            section: "foundations",
            blurb: {
                en: "States, returns, and value functions, with the notation used on every page. Evaluates a policy on a " +
                    "grid world by sweeps and compares the result with the exact linear system.",
                ko: "상태, return, value function과 사이트 전체에서 쓰는 기호를 정의한다. Grid world에서 정책을 sweep으로 " +
                    "평가하고 연립방정식의 정확한 해와 비교한다.",
            },
            contents: lazy(() => import("./mdp")),
            sections: [
                {en: "States, Actions, and Transitions", ko: "상태, 행동, transition"},
                {en: "Return and Discounting", ko: "Return과 discounting"},
                {en: "Value Functions", ko: "Value function"},
                {en: "Bellman Expectation Equation", ko: "Bellman expectation equation"},
                {en: "Policy Evaluation as a Linear System", ko: "연립일차방정식을 이용한 policy evaluation"},
                {en: "Bellman Optimality Equation", ko: "Bellman optimality equation"},
                {en: "Notation", ko: "기호"},
                {en: "Properties and Complexity", ko: "성질과 복잡도"},
                {en: "The Algorithm", ko: "알고리즘"},
                {en: "Demo", ko: "Demo"},
                {en: "Implementation", ko: "Implementation"},
                {en: "References", ko: "References"},
            ],
        },
        {
            slug: "dynamic_programming",
            title: {en: "Dynamic Programming", ko: "Dynamic Programming"},
            section: "foundations",
            blurb: {
                en: "Computes an optimal policy from a known model. Policy iteration, value iteration, modified policy " +
                    "iteration, and Gauss-Seidel sweeps are compared by the number of backups they need.",
                ko: "모델을 알 때 optimal policy를 계산한다. policy iteration, value iteration, modified policy iteration, " +
                    "Gauss-Seidel sweep을 필요한 backup 수로 비교한다.",
            },
            contents: lazy(() => import("./dynamic_programming")),
            sections: [
                {en: "Policy Improvement", ko: "Policy improvement"},
                {en: "Policy Iteration", ko: "Policy iteration"},
                {en: "Value Iteration", ko: "Value iteration"},
                {en: "Modified Policy Iteration and In-Place Sweeps", ko: "Modified policy iteration과 in-place sweep"},
                {en: "Greedy Policies from Approximate Values", ko: "Approximate value로 만든 greedy policy"},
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
