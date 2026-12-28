import {ReactNode} from "react";
import {T, useTr} from "../../libs/i18n";
import {useAlgoNav} from "../../libs/nav";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

const ValueBasedIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const link = (slug: string, title: string) => <a onClick={() => go(slug)} className="cursor-pointer">{title}</a>
    const rows: Array<[ReactNode, string, string, string]> = [
        [link("function_approximation", "Function Approximation"),
            t("the value itself, with fixed features", "정해 둔 feature로 계산한 value"),
            t("TD error, semi-gradient", "TD error, semi-gradient"),
            "mountain car, Baird"],
        [link("dqn", "Deep Q-Network"),
            t("one Q-value per action", "행동마다 Q-value 하나"),
            t("Huber loss to a target from a frozen copy", "고정한 사본으로 만든 target에 대한 Huber 손실"),
            "cart-pole"],
        [link("dqn_extensions", "Double, Dueling, Prioritized"),
            t("state value plus advantages", "state value와 advantage"),
            t("the same loss, with a less biased target and weighted samples", "같은 손실. Target의 편향을 줄이고 sample에 가중치를 준다"),
            "cart-pole"],
        [link("qr_dqn", "Distributional RL"),
            t("N quantiles of the return per action", "행동마다 return의 quantile N개"),
            t("quantile Huber loss", "quantile Huber loss"),
            t("narrow gap between two pits", "두 구덩이 사이의 좁은 틈")],
    ]
    return (
        <>
            <T
                en={<p>
                    A Q-table needs one entry for every state and action. The state of a robot is a vector of real numbers, or an
                    image, so it never returns to exactly the same entry. The methods in this section keep the Q-learning update and
                    store the values in a parametric function, first a linear one and then a neural network.
                </p>}
                ko={<p>
                    Q-table에는 상태와 행동의 쌍마다 칸이 하나씩 필요하다. 로봇의 상태는 실수 벡터이거나 이미지여서 똑같은 칸을 다시 방문하는
                    일이 없다. 이 갈래의 방법들은 Q-learning의 갱신식을 그대로 쓰되 value를 파라미터가 있는 함수에 저장한다. 먼저 선형
                    함수를 쓰고 그다음에 신경망을 쓴다.
                </p>}
            />

            <h2>{t("Generalization with Shared Weights", "가중치 공유와 generalization")}</h2>
            <T
                en={<>
                    <p>
                        In a table an update touches one entry. In a function all states share the weights, so an update at one state
                        also moves the values of its neighbours. That is why the agent can act sensibly in states it has never seen. It
                        also causes three difficulties that the pages come back to:
                    </p>
                    <ul>
                        <li><strong>The target moves.</strong> TD targets are computed from the same weights. Raising a prediction can
                            raise its own target, and the values may grow without bound.</li>
                        <li><strong>The data distribution matters.</strong> The function cannot be exact everywhere, so the states that
                            appear often are fitted at the expense of the others. The guarantee for linear TD holds only when the data
                            come from the policy being evaluated.</li>
                        <li><strong>Errors are not averaged out.</strong> The maximum over actions prefers estimates that are too high,
                            and bootstrapping passes them on.</li>
                    </ul>
                    <p>
                        Function approximation, bootstrapping and off-policy data together are called the deadly triad. Q-learning with a
                        neural network uses all three. No proof says that DQN converges, and the demos show runs in which a policy gets
                        worse again.
                    </p>
                </>}
                ko={<>
                    <p>
                        표에서는 갱신 한 번이 칸 하나만 바꾼다. 함수에서는 모든 상태가 가중치를 공유하므로 한 상태를 갱신하면 이웃 상태의 value도
                        움직인다. 처음 보는 상태에서도 그럴듯하게 행동할 수 있는 것은 이 때문이다. 그 대신 어려운 점이 생기고, 이 갈래의
                        페이지들은 이 문제를 거듭 다룬다.
                    </p>
                    <ul>
                        <li><strong>Target이 움직인다.</strong> TD target도 같은 가중치로 계산한다. 예측을 올리면 그 예측의 target까지
                            올라갈 수 있고, value가 끝없이 커지기도 한다.</li>
                        <li><strong>데이터의 분포가 결과를 바꾼다.</strong> 함수가 모든 상태에서 정확할 수는 없다. 자주 나오는 상태에
                            맞추느라 다른 상태의 오차가 커진다. 선형 TD의 수렴 보장은 평가하는 정책이 직접 모은 데이터일 때만 성립한다.</li>
                        <li><strong>오차가 상쇄되지 않는다.</strong> 행동에 대한 최댓값은 너무 높게 추정된 값을 고르고, bootstrap은 그
                            오차를 다른 상태로 전달한다.</li>
                    </ul>
                    <p>
                        Function approximation, bootstrap, off-policy 데이터가 함께 있는 것을 deadly triad라고 한다. 신경망을 쓰는
                        Q-learning은 셋을 모두 쓴다. DQN이 수렴한다는 증명은 없고, 데모에서도 잘하던 정책이 다시 나빠지는 실행을 볼 수 있다.
                    </p>
                </>}
            />
            <h3>{t("One update moves every state", "갱신 한 번에 모든 상태가 움직인다")}</h3>
            <T
                en={<>
                    <p>
                        Let <InlineMath math="V(s; w) = w_1 + w_2\, s"/> with <InlineMath math="w = (0, 0)"/>, and let the state{" "}
                        <InlineMath math="s = 1"/> receive the target 1. The error is 1, the gradient of <InlineMath math="V"/>{" "}
                        is <InlineMath math="(1, 1)"/>, and with <InlineMath math="\alpha = 0.1"/> the weights become{" "}
                        <InlineMath math="(0.1, 0.1)"/>. The value at <InlineMath math="s = 1"/> is now 0.2. The values at{" "}
                        <InlineMath math="s = 0"/> and <InlineMath math="s = 2"/>, which were not visited, have changed to 0.1
                        and 0.3, and the state farthest to the right has moved more than the one that was trained. If{" "}
                        <InlineMath math="s = 2"/> is the successor of <InlineMath math="s = 1"/>, the next target is larger as
                        well. The two-state example on the DQN page shows how this can lead to divergence.
                    </p>
                    <p>
                        A function also needs far fewer numbers. A table for cart-pole with 20 intervals for each of the four
                        state variables and two actions has <InlineMath math="2 \cdot 20^4 = 320{,}000"/> entries, and most of
                        them would never be visited. The network of the DQN page, with two hidden layers of 64 units, has 4,610
                        weights.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="V(s; w) = w_1 + w_2\, s"/>이고 <InlineMath math="w = (0, 0)"/>이라고 하자. 상태{" "}
                        <InlineMath math="s = 1"/>에서 target 1을 받으면 오차는 1이고 <InlineMath math="V"/>의 기울기는{" "}
                        <InlineMath math="(1, 1)"/>이다. <InlineMath math="\alpha = 0.1"/>이면 가중치는 <InlineMath math="(0.1, 0.1)"/>이
                        되고, <InlineMath math="s = 1"/>의 value는 0.2가 된다. 방문하지 않은 <InlineMath math="s = 0"/>과{" "}
                        <InlineMath math="s = 2"/>의 value도 0.1과 0.3으로 바뀐다. 학습한 상태보다 오른쪽 상태가 더 많이 움직였다.{" "}
                        <InlineMath math="s = 2"/>가 <InlineMath math="s = 1"/>의 다음 상태라면 다음 target도 커진다. DQN 페이지의 두 상태 예제는 이것이
                        어떻게 발산으로 이어지는지 보여 준다.
                    </p>
                    <p>
                        함수는 숫자도 훨씬 적게 쓴다. Cart-pole의 상태 변수 네 개를 20구간씩 나누고 행동을 두 개로 하면 표의 칸은{" "}
                        <InlineMath math="2 \cdot 20^4 = 320{,}000"/>개이고, 대부분은 한 번도 방문하지 않는다. DQN 페이지의 신경망은 64개짜리 hidden layer가
                        둘이고 가중치는 4,610개다.
                    </p>
                </>}
            />

            <h2>{t("Methods in This Section", "이 갈래의 방법들")}</h2>
            <T
                en={<p>
                    Read the pages in order. Function approximation explains when the update is stable and gives an example where it is
                    not. DQN adds the replay buffer and the target network. The last two pages change what the network predicts and how
                    the samples are used, and both start from the DQN loop.
                </p>}
                ko={<p>
                    차례대로 읽는 것이 좋다. Function Approximation 페이지는 갱신이 언제 안정적인지 설명하고 그렇지 않은 예를 보여 준다. DQN은
                    replay buffer와 target network를 더한다. 나머지 두 페이지는 DQN의 루프를 바탕으로 신경망이 예측하는 대상과 sample을 쓰는
                    방식을 바꾼다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead>
                    <tr>
                        <th>{t("Page", "페이지")}</th>
                        <th>{t("What is predicted", "예측하는 것")}</th>
                        <th>{t("Learning signal", "학습 신호")}</th>
                        <th>{t("Demo task", "데모 과제")}</th>
                    </tr>
                    </thead>
                    <tbody>
                    {rows.map(([page, what, signal, task], i) => (
                        <tr key={i}><td>{page}</td><td>{what}</td><td>{signal}</td><td>{task}</td></tr>
                    ))}
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    All of them choose an action by comparing the outputs, so they need a finite set of actions. For continuous torques or
                    velocities, see the policy gradient and continuous control sections.
                </p>}
                ko={<p>
                    모두 출력을 비교해 행동을 고르므로 행동의 개수가 유한해야 한다. 토크나 속도처럼 연속인 행동은 policy gradient와
                    continuous control 갈래에서 다룬다.
                </p>}
            />

            <h2>{t("What Is Guaranteed", "보장되는 것")}</h2>
            <T
                en={<p>
                    The section has one common problem. Given sampled transitions, find weights such that{" "}
                    <InlineMath math="Q(s, a; \theta)"/> is close to <InlineMath math="q_*(s, a)"/> where it matters for the
                    policy. What can be proved depends on three choices: the form of the function, the target, and the
                    origin of the data.
                </p>}
                ko={<p>
                    이 갈래의 공통 문제는 하나다. Transition sample이 주어졌을 때, 정책에 중요한 곳에서 <InlineMath math="Q(s, a; \theta)"/>가{" "}
                    <InlineMath math="q_*(s, a)"/>에 가깝도록 가중치를 찾는다. 증명할 수 있는 것은 함수의 형태, target, 데이터를 모은 방식에 따라 다르다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Function", "함수")}</th><th>Target</th><th>{t("Data", "데이터")}</th><th>{t("Result", "결과")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("Table", "표")}</td>
                        <td>Q-learning</td>
                        <td>{t("any behaviour that updates all pairs", "모든 쌍을 갱신하는 임의의 행동 방식")}</td>
                        <td><T en={<>converges to <InlineMath math="q_*"/></>} ko={<><InlineMath math="q_*"/>로 수렴</>}/></td>
                    </tr>
                    <tr>
                        <td>{t("Linear", "선형")}</td>
                        <td>{t("observed return", "관측한 return")}</td>
                        <td>on-policy</td>
                        <td>{t("converges to the best fit in the weighted squared error", "가중 제곱 오차가 가장 작은 해로 수렴")}</td>
                    </tr>
                    <tr>
                        <td>{t("Linear", "선형")}</td>
                        <td>{t("TD(0) for a fixed policy", "고정된 정책의 TD(0)")}</td>
                        <td>on-policy</td>
                        <td><T en={<>converges; the error is at most <InlineMath math="1/(1-\gamma)"/> times that of the best fit</>} ko={<>수렴한다. 오차는 가장 좋은 해의 <InlineMath math="1/(1-\gamma)"/>배 이내</>}/></td>
                    </tr>
                    <tr>
                        <td>{t("Linear", "선형")}</td>
                        <td>TD(0)</td>
                        <td>off-policy</td>
                        <td>{t("can diverge (Baird's example)", "발산할 수 있다(Baird의 예제)")}</td>
                    </tr>
                    <tr>
                        <td>{t("Network", "신경망")}</td>
                        <td>Q-learning</td>
                        <td>off-policy</td>
                        <td>{t("no guarantee; can diverge", "보장이 없고 발산할 수 있다")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    The function approximation page treats the linear rows. DQN belongs to the last row. Its replay buffer
                    and target network make training stable in many tasks, which is an experimental result and not a
                    theorem. The extensions reduce the bias and the noise of the target but remain in the same row. In
                    practice this means that several seeds are needed, that the predicted values should be compared with
                    observed returns, and that the best network should be saved during training.
                </p>}
                ko={<p>
                    선형인 경우는 Function Approximation 페이지에서 다룬다. DQN은 마지막 줄에 해당한다. Replay buffer와 target network는 많은 과제에서 학습을
                    안정시키지만, 이것은 실험으로 확인한 사실이고 정리가 아니다. DQN의 확장들은 target의 편향과 noise를 줄이지만 여전히 마지막 줄에 있다. 그래서 실제로 쓸 때는 seed를
                    여러 개 돌리고, 예측한 value를 관측한 return과 비교하며, 학습 도중 가장 좋았던 신경망을 저장해 두어야 한다.
                </p>}
            />

            <h2>{t("Notation", "표기")}</h2>
            <T
                en={<>
                    <p>Every method here minimizes some form of the following error on sampled transitions:</p>
                    <BlockMath math="\delta = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta)"/>
                    <Terms items={[
                        ["\\delta", "TD error"],
                        ["(s, a, r, s')", "transition: state, action, reward, next state"],
                        ["d", "1 if the episode terminated at s'; a time limit does not count"],
                        ["\\gamma", "discount factor"],
                        ["\\theta", "weights being learned, written w in the linear case"],
                        ["\\theta^-", "weights used for the target: an older copy, or the same weights if there is no target network"],
                    ]}/>
                    <p>
                        The gradient is taken only through <InlineMath math="Q(s, a; \theta)"/>, and the target is treated as a constant.
                        The background needed is Q-learning and TD learning from the tabular section, and the chain rule for the
                        networks.
                    </p>
                </>}
                ko={<>
                    <p>여기 나오는 방법은 모두 sample로 뽑은 transition에서 다음 오차를 어떤 형태로든 줄인다.</p>
                    <BlockMath math="\delta = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta)"/>
                    <Terms items={[
                        ["\\delta", "TD error"],
                        ["(s, a, r, s')", "transition. 상태, 행동, 보상, 다음 상태"],
                        ["d", "s'에서 episode가 종료되면 1. 시간 제한으로 끊긴 것은 0이다"],
                        ["\\gamma", "discount factor"],
                        ["\\theta", "학습하는 가중치. 선형일 때는 w로 쓴다"],
                        ["\\theta^-", "target을 계산하는 가중치. 예전 사본이거나, target network가 없으면 같은 가중치다"],
                    ]}/>
                    <p>
                        기울기는 <InlineMath math="Q(s, a; \theta)"/>로만 구하고 target은 상수로 본다. Tabular 갈래의 Q-learning과 TD
                        학습을 알고 있으면 읽을 수 있다. 신경망에는 미분의 chain rule이 필요하다.
                    </p>
                </>}
            />
        </>
    )
}

export default ValueBasedIntro
