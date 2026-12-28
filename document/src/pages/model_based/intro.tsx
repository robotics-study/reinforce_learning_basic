import {ReactNode} from "react";
import {T, useTr} from "../../libs/i18n";
import {useAlgoNav} from "../../libs/nav";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

const MODEL = "\\hat p(s', r \\mid s, a) \\approx p(s', r \\mid s, a), \\qquad a_{0:H-1}^* = \\arg\\max_{a_{0:H-1}}\\; \\mathbb{E}_{\\hat p}\\Big[\\sum_{t=0}^{H-1} \\gamma^t r_{t+1} + \\gamma^H V(s_H)\\Big]"

const ModelBasedIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const page = (slug: string, children: ReactNode) => (
        <button type="button" className="text-[var(--accent)] hover:underline text-left" onClick={() => go(slug)}>
            {children}
        </button>
    )
    return (
        <>
            <T
                en={<p>
                    A model answers the question of what happens next if the agent does this now. Someone who has a model can try actions
                    without executing them. That matters when real experience is slow, expensive, or dangerous, as it usually is on a
                    robot, and it matters in games, where the rules are known and the difficulty lies in the number of possible
                    continuations. The methods in this section use a model to choose actions, to train a policy, or both.
                </p>}
                ko={<p>
                    모델은 지금 이 행동을 하면 다음에 무슨 일이 생기는지 답해 준다. 모델이 있으면 행동을 실제로 하지 않고도 시험해 볼 수 있다.
                    로봇처럼 실제 경험이 느리고 비싸고 위험할 때 큰 도움이 된다. 게임에서도 쓸모가 있다. 규칙은 이미 알지만 이어질 수 있는 수가
                    너무 많은 것이 문제인 경우다. 이 대분류의 방법들은 모델로 행동을 고르거나, 모델 안에서 정책을 학습하거나, 둘 다 한다.
                </p>}
            />

            <h2>{t("Models and Planning", "모델과 planning")}</h2>
            <T
                en={<>
                    <p>
                        A model approximates the dynamics and rewards of the environment. Planning searches it for actions with a high predicted
                        return:
                    </p>
                    <BlockMath math={MODEL}/>
                    <Terms items={[
                        ["p", "real dynamics: probability of next state s' and reward r after action a in state s"],
                        ["\\hat p", "the model, either known rules or a trained network"],
                        ["a_{0:H-1}^*", "best sequence of H actions according to the model"],
                        ["H", "planning horizon"],
                        ["r_{t+1}, \\gamma", "reward after action t, and the discount factor"],
                        ["V(s_H)", "estimate of the return after the horizon; some methods leave it out"],
                        ["\\mathbb{E}_{\\hat p}", "average over what the model predicts"],
                    ]}/>
                    <p>
                        The formula plans a fixed sequence. In practice the agent executes the first action, observes the result, and plans
                        again. A tree search goes further and lets later actions depend on what happened before, which is necessary against an
                        opponent. Dynamic programming, from the first section, is also planning, but it sweeps over all states. The methods here
                        look only at states that are likely to come up from the current one.
                    </p>
                </>}
                ko={<>
                    <p>
                        모델은 환경의 dynamics와 보상을 근사한다. Planning은 그 모델 안에서 예측 return이 큰 행동을 찾는 일이다.
                    </p>
                    <BlockMath math={MODEL}/>
                    <Terms items={[
                        ["p", "실제 dynamics. 상태 s에서 행동 a를 한 뒤 다음 상태 s'과 보상 r이 나올 확률"],
                        ["\\hat p", "모델. 이미 아는 규칙이거나 학습한 신경망이다"],
                        ["a_{0:H-1}^*", "모델이 보기에 가장 좋은 행동 H개"],
                        ["H", "planning horizon"],
                        ["r_{t+1}, \\gamma", "행동 t 뒤의 보상과 discount factor"],
                        ["V(s_H)", "planning horizon이 끝난 뒤의 return 추정값. 쓰지 않는 방법도 있다"],
                        ["\\mathbb{E}_{\\hat p}", "모델이 예측한 결과에 대한 평균"],
                    ]}/>
                    <p>
                        이 식은 action sequence 하나를 미리 정한다. 실제로는 첫 행동만 실행하고 결과를 본 다음 replanning한다. Tree search는 앞에서 일어난 일에
                        따라 나중 행동을 다르게 고를 수 있다. 상대가 있는 게임에는 이것이 필요하다. 첫 대분류에 나온 dynamic programming도 planning이지만 모든
                        상태를 훑는다. 여기 나오는 방법들은 현재 상태에서 갈 만한 상태만 본다.
                    </p>
                </>}
            />

            <h2>{t("Learned Models and Their Errors", "학습한 모델과 그 오차")}</h2>
            <T
                en={<>
                    <p>
                        A learned model makes good use of data. Every transition teaches it something, whether or not a reward was involved. In
                        return the agent has a new source of error. Small mistakes accumulate over a long prediction, and optimization makes this
                        worse, because it seeks out actions that look good, including those that look good only because the model is wrong there.
                    </p>
                    <p>
                        The pages show several answers to this problem: short horizons with frequent replanning, ensembles that report
                        their disagreement, a value function that replaces the far end of the prediction, and models trained to predict only a compact
                        latent state. When the exact rules are available, the problem does not arise and all effort can go into the search.
                    </p>
                </>}
                ko={<>
                    <p>
                        학습한 모델은 데이터를 알뜰하게 쓴다. 보상이 있든 없든 모든 transition에서 배운다. 그 대신 오차가 생길 곳이 하나 늘어난다. 작은
                        오차도 길게 예측하면 쌓인다. 게다가 최적화는 좋아 보이는 행동을 찾아다니므로, 모델이 틀려서 좋아 보일 뿐인 행동까지 골라내
                        문제를 키운다.
                    </p>
                    <p>
                        이에 대처하는 방법이 페이지마다 나온다. Planning horizon을 짧게 잡고 자주 replanning하기도 하고, ensemble의 disagreement를 재기도 한다. 먼
                        미래의 예측을 value function으로 대신하거나, 간결한 latent state만 예측하도록 모델을 학습하기도 한다. 정확한 규칙을 아는 경우에는 이
                        문제가 없으므로 search만 다루면 된다.
                    </p>
                </>}
            />
            <h3>{t("How fast an error grows", "오차가 커지는 속도")}</h3>
            <T
                en={<p>
                    Suppose that the model is wrong by at most <InlineMath math="\epsilon"/> in every step, and that two
                    states a distance <InlineMath math="x"/> apart are at most <InlineMath math="L x"/> apart one step
                    later. After one step the error is at most <InlineMath math="\epsilon"/>. Every further step multiplies
                    the old error by <InlineMath math="L"/> and adds a new one,{" "}
                    <InlineMath math="e_{k+1} \le L\, e_k + \epsilon"/>. Unrolling this gives
                </p>}
                ko={<p>
                    모델이 한 스텝마다 최대 <InlineMath math="\epsilon"/>만큼 틀리고, 거리가 <InlineMath math="x"/>인 두 상태가 한 스텝 뒤에 최대{" "}
                    <InlineMath math="L x"/>만큼 떨어진다고 하자. 한 스텝 뒤의 오차는 <InlineMath math="\epsilon"/> 이하다. 그다음부터는 스텝마다 이전 오차에{" "}
                    <InlineMath math="L"/>이 곱해지고 새 오차가 더해져 <InlineMath math="e_{k+1} \le L\, e_k + \epsilon"/>이 된다. 이 식을 풀어
                    쓰면 다음과 같다.
                </p>}
            />
            <BlockMath math="e_H \;\le\; \epsilon \sum_{k=0}^{H-1} L^k = \epsilon\, \frac{L^H - 1}{L - 1} \quad (L \ne 1)"/>
            <Terms items={[
                ["e_H", t("distance between predicted and real state after H steps", "H스텝 뒤 예측한 상태와 실제 상태의 거리")],
                ["\\epsilon", t("largest error of a single step", "한 스텝의 최대 오차")],
                ["L", t("largest factor by which the real dynamics separates two states in one step", "실제 dynamics가 한 스텝에 두 상태의 거리를 벌리는 최대 비율")],
                ["H", t("length of the prediction", "예측하는 길이")],
            ]}/>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th><InlineMath math="L"/></th><th><InlineMath math="H = 5"/></th><th><InlineMath math="H = 10"/></th><th><InlineMath math="H = 30"/></th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("0.9 (stable system)", "0.9 (안정한 시스템)")}</td>
                        <td><InlineMath math="4.1\, \epsilon"/></td>
                        <td><InlineMath math="6.5\, \epsilon"/></td>
                        <td><InlineMath math="9.6\, \epsilon"/></td>
                    </tr>
                    <tr>
                        <td>1.0</td>
                        <td><InlineMath math="5\, \epsilon"/></td>
                        <td><InlineMath math="10\, \epsilon"/></td>
                        <td><InlineMath math="30\, \epsilon"/></td>
                    </tr>
                    <tr>
                        <td>{t("1.1 (unstable system)", "1.1 (불안정한 시스템)")}</td>
                        <td><InlineMath math="6.1\, \epsilon"/></td>
                        <td><InlineMath math="15.9\, \epsilon"/></td>
                        <td><InlineMath math="164\, \epsilon"/></td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    For a stable system a long horizon is harmless. For a pole that falls or a robot that balances,{" "}
                    <InlineMath math="L"/> exceeds 1 and the error grows exponentially. Replanning after every action resets
                    the error to zero, so only the error within one horizon matters. A short horizon in turn ignores later
                    consequences, and a value function at its end supplies them.
                </p>}
                ko={<p>
                    안정한 시스템에서는 horizon이 길어도 괜찮다. 쓰러지는 막대나 균형을 잡는 로봇에서는 <InlineMath math="L"/>이 1보다 크고 오차가 지수적으로 커진다. 행동할 때마다
                    replanning하면 오차가 0에서 다시 시작하므로 horizon 하나 안에서 생긴 오차만 문제가 된다. 대신 horizon이 짧으면 그 뒤의 결과를 보지 못한다. Horizon 끝에
                    둔 value function이 이 부분을 채운다.
                </p>}
            />

            <h2>{t("Pages in This Section", "이 대분류의 페이지")}</h2>
            <T
                en={<table>
                    <thead><tr><th>Page</th><th>Model</th><th>Use of the model</th><th>What is learned</th></tr></thead>
                    <tbody>
                    <tr><td>{page("cem_mpc", "Learned Dynamics and MPC")}</td><td>learned, on the state</td>
                        <td>samples action sequences at every step</td><td>dynamics</td></tr>
                    <tr><td>{page("mcts", "Monte Carlo Tree Search")}</td><td>known rules</td>
                        <td>grows a search tree with random rollouts</td><td>nothing</td></tr>
                    <tr><td>{page("alphazero", "AlphaZero")}</td><td>known rules (MuZero learns them)</td>
                        <td>tree search guided by a network</td><td>policy and value</td></tr>
                    <tr><td>{page("world_model", "World Models and Dreamer")}</td><td>learned, on a latent state from images</td>
                        <td>generates training data for the policy</td><td>dynamics, policy, and value</td></tr>
                    </tbody>
                </table>}
                ko={<table>
                    <thead><tr><th>페이지</th><th>모델</th><th>모델을 쓰는 방법</th><th>배우는 것</th></tr></thead>
                    <tbody>
                    <tr><td>{page("cem_mpc", "Learned Dynamics와 MPC")}</td><td>상태 위에서 학습</td>
                        <td>매 스텝 action sequence를 sample로 뽑아 비교</td><td>dynamics</td></tr>
                    <tr><td>{page("mcts", "Monte Carlo Tree Search")}</td><td>아는 규칙</td>
                        <td>random rollout으로 search tree를 키움</td><td>없음</td></tr>
                    <tr><td>{page("alphazero", "AlphaZero")}</td><td>아는 규칙 (MuZero는 학습)</td>
                        <td>신경망이 이끄는 tree search</td><td>정책과 value</td></tr>
                    <tr><td>{page("world_model", "World Model과 Dreamer")}</td><td>이미지에서 얻은 latent state 위에서 학습</td>
                        <td>정책이 학습할 데이터를 만듦</td><td>dynamics, 정책, value</td></tr>
                    </tbody>
                </table>}
            />
            <T
                en={<p>
                    AlphaZero builds directly on the tree search page, so read those two in order. The other pages can be read on their own. For all
                    of them it helps to know value functions and policy gradients. The world model page also uses actor-critic learning with a
                    baseline, and its latent state <InlineMath math="s = (h, z)"/> takes the place of the state everywhere.
                </p>}
                ko={<p>
                    AlphaZero는 tree search 페이지의 내용을 그대로 이어받으므로 두 페이지는 순서대로 읽는 편이 좋다. 나머지는 따로 읽어도 된다. Value
                    function과 policy gradient를 알고 있으면 도움이 된다. World model 페이지는 baseline이 있는 actor-critic도 쓰며, 상태 자리에는 언제나
                    latent state <InlineMath math="s = (h, z)"/>가 들어간다.
                </p>}
            />

            <h2>{t("What Each Method Assumes", "방법마다 필요한 가정")}</h2>
            <T
                en={<p>
                    All four solve the problem stated above, a high return with the help of <InlineMath math="\hat p"/>.
                    They make different demands on the model and spend their computation at different times.
                </p>}
                ko={<p>
                    네 방법 모두 위에서 정한 문제, 즉 <InlineMath math="\hat p"/>의 도움으로 return을 크게 만드는 문제를 푼다. 모델에 요구하는 것과 계산을 하는 시점이 서로
                    다르다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Actions", "행동")}</th><th>{t("Model must provide", "모델에 필요한 것")}</th><th>{t("Computation while acting", "행동할 때의 계산")}</th><th>{t("What is known about the result", "결과에 대해 알려진 것")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("CEM with MPC", "CEM을 쓰는 MPC")}</td>
                        <td>{t("continuous", "연속")}</td>
                        <td>{t("next state and reward for any action sequence", "임의의 action sequence에 대한 다음 상태와 보상")}</td>
                        <td>{t("thousands of predictions per step", "스텝마다 수천 번의 예측")}</td>
                        <td>{t("no guarantee; the search is a heuristic", "보장이 없다. Search가 heuristic이다")}</td>
                    </tr>
                    <tr>
                        <td>MCTS</td>
                        <td>{t("finite set", "유한 집합")}</td>
                        <td>{t("exact rules, or a simulator that can be reset", "정확한 규칙이나 되돌릴 수 있는 시뮬레이터")}</td>
                        <td>{t("many simulations per move", "한 수마다 많은 시뮬레이션")}</td>
                        <td>{t("converges to the best move as simulations grow (UCT)", "시뮬레이션이 늘면 최선의 수로 수렴한다(UCT)")}</td>
                    </tr>
                    <tr>
                        <td>AlphaZero</td>
                        <td>{t("finite set", "유한 집합")}</td>
                        <td>{t("exact rules", "정확한 규칙")}</td>
                        <td>{t("fewer simulations, each with a network evaluation", "더 적은 시뮬레이션. 매번 신경망을 계산한다")}</td>
                        <td>{t("no guarantee; strong play shown by experiment", "보장이 없다. 강한 실력은 실험으로 확인되었다")}</td>
                    </tr>
                    <tr>
                        <td>Dreamer</td>
                        <td>{t("either", "둘 다")}</td>
                        <td>{t("latent dynamics learned from the agent's own data", "자기 데이터로 배운 latent dynamics")}</td>
                        <td>{t("one network evaluation", "신경망 계산 한 번")}</td>
                        <td>{t("no guarantee; as good as the model where the policy goes", "보장이 없다. 정책이 가는 곳에서 모델이 정확한 만큼만 좋다")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    If the exact rules are known and actions are finite, tree search is the natural choice. If the robot has
                    few action dimensions and time to compute between steps, MPC with a learned model needs the least data
                    and adapts at once to a new goal, because the reward enters only the search. If decisions must be fast
                    or the observation is an image, training a policy inside the model moves the cost to the training phase.
                </p>}
                ko={<p>
                    정확한 규칙을 알고 행동이 유한하면 tree search가 자연스럽다. 행동의 차원이 작고 스텝 사이에 계산할 시간이 있는 로봇이라면, 학습한 모델을 쓰는 MPC가 데이터를 가장 적게
                    쓴다. 보상은 search에만 들어가므로 목표가 바뀌어도 바로 적응한다. 빠르게 결정해야 하거나 관측이 이미지라면, 모델 안에서 정책을 학습해 계산을 학습 단계로 옮긴다.
                </p>}
            />
        </>
    )
}

export default ModelBasedIntro
