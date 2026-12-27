import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

const PolicyGradientIntro = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The methods of the previous sections learn values and act greedily on them. The methods of this section represent
                    the policy itself as a function with adjustable weights and improve those weights by gradient ascent on the
                    expected return.
                </p>}
                ko={<p>
                    앞의 대분류에서 다룬 방법은 value를 배우고, 그 value가 가장 큰 행동을 골랐다. 이 대분류의 방법은 정책 자체를 가중치가 있는
                    함수로 나타내고, 기대 return의 기울기를 따라 그 가중치를 고친다.
                </p>}
            />

            <h2>{t("Optimizing the Policy Directly", "정책을 직접 최적화하기")}</h2>
            <T
                en={<>
                    <p>
                        Three situations make this attractive. A robot joint takes a real-valued command, and finding the maximum of{" "}
                        <InlineMath math="Q(s, a)"/> over all commands is an optimization problem of its own at every step. A policy
                        may need to be random, for example when different situations produce the same observation. And small errors in
                        a value function can flip the greedy action, while a small change of the policy weights changes the
                        probabilities only a little.
                    </p>
                    <p>
                        The price is data. The gradient is an average over what the <em>current</em> policy does, so experience
                        becomes useless soon after the policy changes. The estimate of this gradient is also noisy. All four methods
                        use the same form of gradient:
                    </p>
                    <BlockMath math="g = \mathbb{E}_{\pi_\theta}\Big[\sum_t \Psi_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]"/>
                    <Terms items={[
                        ["g", "direction in which the weights are changed"],
                        ["\\pi_\\theta(a_t \\mid s_t)", "probability (or density) of the action taken at step t"],
                        ["\\theta", "weights of the policy network"],
                        ["\\Psi_t", "weight of the action: how good its outcome was"],
                        ["\\mathbb{E}_{\\pi_\\theta}", "average over episodes played with the current policy"],
                    ]}/>
                    <p>
                        Two questions follow from this formula, and the pages answer them in turn: which{" "}
                        <InlineMath math="\Psi_t"/> gives a gradient with little noise, and how far one may move along{" "}
                        <InlineMath math="g"/> before the data stop describing the policy.
                    </p>
                </>}
                ko={<>
                    <p>
                        이 방법이 유리한 경우가 몇 가지 있다. 로봇 관절의 명령은 실수다. 모든 명령에 대해{" "}
                        <InlineMath math="Q(s, a)"/>가 최대인 곳을 찾으려면 스텝마다 최적화 문제를 따로 풀어야 한다. 서로 다른 상황이 똑같이
                        관측될 때처럼 정책이 stochastic해야 하는 경우도 있다. 또 value function의 작은 오차는 greedy 행동을 통째로 뒤집을 수 있지만,
                        정책의 가중치를 조금 바꾸면 확률도 조금만 바뀐다.
                    </p>
                    <p>
                        대신 데이터가 많이 든다. 기울기는 <em>현재</em> 정책이 하는 일에 대한 평균이라서, 정책이 바뀌면 지난 경험은 곧 쓸모가
                        없어진다. 기울기의 추정값에는 noise도 크다. 네 방법은 모두 같은 꼴의 기울기를 쓴다.
                    </p>
                    <BlockMath math="g = \mathbb{E}_{\pi_\theta}\Big[\sum_t \Psi_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]"/>
                    <Terms items={[
                        ["g", "가중치를 움직이는 방향"],
                        ["\\pi_\\theta(a_t \\mid s_t)", "t번째 스텝에서 한 행동의 확률(연속이면 밀도)"],
                        ["\\theta", "정책 신경망의 가중치"],
                        ["\\Psi_t", "행동에 붙는 가중치. 결과가 얼마나 좋았는지를 나타낸다"],
                        ["\\mathbb{E}_{\\pi_\\theta}", "현재 정책으로 실행한 episode에 대한 평균"],
                    ]}/>
                    <p>
                        이 식에서 물음이 두 가지 나온다. 어떤 <InlineMath math="\Psi_t"/>를 써야 기울기의 noise가 작은가.{" "}
                        <InlineMath math="g"/>를 따라 얼마나 움직이면 데이터가 더 이상 지금의 정책을 나타내지 못하게 되는가. REINFORCE와
                        actor-critic 페이지는 앞의 물음을, TRPO와 PPO 페이지는 뒤의 물음을 다룬다.
                    </p>
                </>}
            />

            <h2>{t("How the Methods Differ", "방법들의 차이")}</h2>
            <T
                en={<table>
                    <thead>
                    <tr><th>Method</th><th>Weight of an action</th><th>Limit on one update</th><th>Use of a batch</th></tr>
                    </thead>
                    <tbody>
                    <tr><td>REINFORCE</td><td>sampled return minus a baseline</td><td>step size only</td><td>one step, whole
                        episodes</td></tr>
                    <tr><td>A2C with GAE</td><td>advantage from a learned critic</td><td>step size only</td><td>one step, short
                        rollouts</td></tr>
                    <tr><td>TRPO</td><td>advantage by GAE</td><td>KL divergence constraint with a line search</td><td>one natural
                        gradient step</td></tr>
                    <tr><td>PPO</td><td>advantage by GAE</td><td>clipped probability ratio</td><td>several epochs of
                        minibatches</td></tr>
                    </tbody>
                </table>}
                ko={<table>
                    <thead>
                    <tr><th>방법</th><th>행동의 가중치</th><th>갱신 한 번의 제한</th><th>batch 사용</th></tr>
                    </thead>
                    <tbody>
                    <tr><td>REINFORCE</td><td>sampled return에서 baseline을 뺀 값</td><td>step size뿐</td><td>완결된 episode로 한 번</td></tr>
                    <tr><td>GAE를 쓰는 A2C</td><td>학습한 critic으로 구한 advantage</td><td>step size뿐</td><td>짧은 rollout으로 한 번</td></tr>
                    <tr><td>TRPO</td><td>GAE로 구한 advantage</td><td>KL divergence 제약과 line search</td><td>natural gradient로 한 번</td></tr>
                    <tr><td>PPO</td><td>GAE로 구한 advantage</td><td>probability ratio clipping</td><td>minibatch로 여러 epoch</td></tr>
                    </tbody>
                </table>}
            />
            <T
                en={<p>
                    Read the pages in this order. Each one keeps the code of the previous one and changes a part of it, and all of them
                    train on cart-pole, so their curves can be compared. PPO also learns a task with a continuous action. If you need a
                    method for a robot in a fast simulator, PPO is the usual first choice. When every sample is expensive, the
                    off-policy methods of the section on continuous control use the data better.
                </p>}
                ko={<p>
                    순서대로 읽는 것이 좋다. 각 페이지는 앞 페이지의 코드를 유지하면서 일부를 바꾼다. 모두 cart-pole을 배우므로 학습 곡선을
                    서로 비교할 수 있고, PPO는 연속 행동 과제도 배운다. 빠른 시뮬레이터에서 로봇을 학습시킬 때는 보통 PPO를 먼저 써 본다. sample
                    하나하나가 비싸다면 Continuous Control 대분류의 off-policy 방법이 데이터를 더 잘 쓴다.
                </p>}
            />

            <h2>{t("Notation and Background", "표기와 배경")}</h2>
            <T
                en={<>
                    <ul>
                        <li><InlineMath math="V^\pi(s)"/>, <InlineMath math="Q^\pi(s, a)"/>: expected return from a state, or from a
                            state and an action, when following <InlineMath math="\pi"/>. The advantage is their difference,{" "}
                            <InlineMath math="A^\pi = Q^\pi - V^\pi"/>.</li>
                        <li><strong>Softmax policy</strong>: the network outputs one logit per action. <strong>Gaussian policy</strong>:
                            it outputs a mean, and the standard deviation is a separate parameter.</li>
                        <li><strong>KL divergence</strong>{" "}
                            <InlineMath math="D_{\mathrm{KL}}(p \,\|\, q) = \sum_a p(a) \log \tfrac{p(a)}{q(a)}"/>: how different two
                            distributions are. It is 0 only if they are equal, and it is not symmetric.</li>
                        <li><strong>Terminated and truncated</strong>: an episode terminates when the task really ends, such as a
                            falling pole. It is truncated when the time limit is reached. Bootstrapping continues in the second case.</li>
                    </ul>
                    <p>
                        Helpful background: TD learning and TD(λ) for the actor-critic page, DQN for training networks on moving
                        targets, and Lagrange multipliers and quadratic forms for TRPO.
                    </p>
                </>}
                ko={<>
                    <ul>
                        <li><InlineMath math="V^\pi(s)"/>, <InlineMath math="Q^\pi(s, a)"/>: <InlineMath math="\pi"/>를 따를 때 상태에서,
                            또는 상태와 행동에서 기대되는 return. 둘의 차이{" "}
                            <InlineMath math="A^\pi = Q^\pi - V^\pi"/>가 advantage다.</li>
                        <li><strong>softmax 정책</strong>: 신경망이 행동마다 logit을 하나씩 출력한다. <strong>Gaussian 정책</strong>:
                            신경망이 평균을 출력하고 표준편차는 별도의 파라미터로 둔다.</li>
                        <li><strong>KL divergence</strong>{" "}
                            <InlineMath math="D_{\mathrm{KL}}(p \,\|\, q) = \sum_a p(a) \log \tfrac{p(a)}{q(a)}"/>: 두 분포가 얼마나
                            다른지 나타낸다. 두 분포가 같을 때만 0이고, 대칭이 아니다.</li>
                        <li><strong>terminated와 truncated</strong>: 막대가 쓰러지는 것처럼 과제가 정말로 끝나면 terminated다. 시간이 다 되어
                            끊기면 truncated다. truncated일 때는 bootstrap을 계속한다.</li>
                    </ul>
                    <p>
                        actor-critic 페이지를 읽을 때는 TD 학습과 TD(λ)를, 움직이는 target으로 신경망을 학습하는 문제는 DQN을 알고 있으면
                        도움이 된다. TRPO에는 Lagrange multiplier와 quadratic form이 나온다.
                    </p>
                </>}
            />
        </>
    )
}

export default PolicyGradientIntro
