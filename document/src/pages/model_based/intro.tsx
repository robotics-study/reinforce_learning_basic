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
        </>
    )
}

export default ModelBasedIntro
