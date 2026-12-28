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

            <h2>{t("The Common Problem and the Score Function", "공통 문제와 score function")}</h2>
            <T
                en={<p>
                    Given is a family of policies <InlineMath math="\pi_\theta"/> whose probabilities are differentiable in{" "}
                    <InlineMath math="\theta"/>, and an environment that can be sampled but not differentiated. The weights
                    that maximize the expected return <InlineMath math="J(\theta)"/> are sought. The return depends on{" "}
                    <InlineMath math="\theta"/> only through the probabilities of the actions, so its gradient can be
                    written as an expectation. For a single decision with the return <InlineMath math="R(a)"/> the
                    derivation takes one line:
                </p>}
                ko={<p>
                    주어진 것은 확률을 <InlineMath math="\theta"/>로 미분할 수 있는 정책들 <InlineMath math="\pi_\theta"/>와, sample은 얻을 수 있지만
                    미분할 수는 없는 환경이다. 기대 return <InlineMath math="J(\theta)"/>를 최대로 만드는 가중치를 찾는다. Return은 행동의 확률을 통해서만{" "}
                    <InlineMath math="\theta"/>에 의존하므로 기울기를 기댓값으로 쓸 수 있다. 행동을 한 번만 고르고 return <InlineMath math="R(a)"/>를 받는
                    경우라면 유도는 한 줄이다.
                </p>}
            />
            <BlockMath math="\nabla_\theta \sum_a \pi_\theta(a)\, R(a) = \sum_a \pi_\theta(a)\, \frac{\nabla_\theta \pi_\theta(a)}{\pi_\theta(a)}\, R(a) = \mathbb{E}_{a \sim \pi_\theta}\big[ R(a)\, \nabla_\theta \log \pi_\theta(a) \big]"/>
            <Terms items={[
                ["\\pi_\\theta(a)", t("probability of action a", "행동 a의 확률")],
                ["R(a)", t("return after action a; it need not be differentiable", "행동 a 뒤의 return. 미분할 수 없어도 된다")],
                ["\\nabla_\\theta \\log \\pi_\\theta(a)", <T en={<><strong>new term</strong>: score function</>} ko={<><strong>새로 추가된 항</strong>. score function</>}/>],
                ["\\mathbb{E}_{a \\sim \\pi_\\theta}", t("average over actions drawn from the policy", "정책에서 뽑은 행동에 대한 평균")],
            ]}/>
            <T
                en={<>
                    <p>
                        The REINFORCE page extends this to whole episodes. The score function has mean 0, since the
                        probabilities sum to 1. A constant <InlineMath math="b"/> can therefore be subtracted from the return
                        without changing the expectation, and this constant decides how noisy the estimate is.
                    </p>
                    <p>
                        Take two actions with a softmax policy and equal logits. The score is <InlineMath math="(0.5, -0.5)"/>{" "}
                        for the first action and <InlineMath math="(-0.5, 0.5)"/> for the second. Let the returns be 3 and 1.
                    </p>
                </>}
                ko={<>
                    <p>
                        REINFORCE 페이지에서 이 식을 episode 전체로 넓힌다. 확률의 합이 1이므로 score function의 평균은 0이다. 그래서 return에서 상수{" "}
                        <InlineMath math="b"/>를 빼도 기댓값은 변하지 않는다. 대신 추정값의 noise는 이 상수에 따라 크게 달라진다.
                    </p>
                    <p>
                        행동이 둘이고 logit이 같은 softmax 정책을 보자. Score는 첫 번째 행동에서 <InlineMath math="(0.5, -0.5)"/>, 두 번째 행동에서{" "}
                        <InlineMath math="(-0.5, 0.5)"/>다. Return은 3과 1이라고 하자.
                    </p>
                </>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Weight", "가중치")}</th><th>{t("Sample if action 1", "행동 1일 때의 sample")}</th><th>{t("Sample if action 2", "행동 2일 때의 sample")}</th><th>{t("Mean", "평균")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td><InlineMath math="R"/></td>
                        <td><InlineMath math="3 \cdot (0.5, -0.5) = (1.5, -1.5)"/></td>
                        <td><InlineMath math="1 \cdot (-0.5, 0.5) = (-0.5, 0.5)"/></td>
                        <td><InlineMath math="(0.5, -0.5)"/></td>
                    </tr>
                    <tr>
                        <td><InlineMath math="R - 2"/></td>
                        <td><InlineMath math="1 \cdot (0.5, -0.5) = (0.5, -0.5)"/></td>
                        <td><InlineMath math="-1 \cdot (-0.5, 0.5) = (0.5, -0.5)"/></td>
                        <td><InlineMath math="(0.5, -0.5)"/></td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    Both weights have the same mean. With the baseline 2, the average return, every sample equals the exact
                    gradient. Without it, half of the samples point in the wrong direction. The advantage used by the later
                    pages is this idea with a baseline that depends on the state.
                </p>}
                ko={<p>
                    두 가중치의 평균은 같다. 평균 return인 2를 baseline으로 빼면 어느 sample이든 정확한 기울기와 같다. 빼지 않으면 sample의 절반이 반대 방향을 가리킨다. 뒤의
                    페이지에 나오는 advantage는 이 생각을 상태에 따라 달라지는 baseline으로 넓힌 것이다.
                </p>}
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
                    서로 비교할 수 있고, PPO는 연속 행동 과제도 배운다. 빠른 시뮬레이터에서 로봇을 학습시킬 때는 보통 PPO를 먼저 써 본다. Sample
                    하나하나가 비싸다면 Continuous Control 대분류의 off-policy 방법이 데이터를 더 잘 쓴다.
                </p>}
            />
            <h3>{t("What each method assumes", "방법마다 필요한 가정")}</h3>
            <T
                en={<p>
                    All four need fresh samples of the current policy and a differentiable policy, and none needs a model.
                    All of them find a local optimum at best, and that only with small steps and good estimates.
                </p>}
                ko={<p>
                    네 방법 모두 현재 정책으로 새로 모은 sample과 미분할 수 있는 정책이 필요하고, 모델은 필요하지 않다. 찾을 수 있는 것은 잘해야 local optimum이고, 그것도 step이
                    작고 추정이 정확할 때다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Episodes must end", "Episode가 끝나야 하는가")}</th><th>{t("Bias of the gradient", "기울기의 편향")}</th><th>{t("Statement about one update", "갱신 한 번에 대한 보장")}</th><th>{t("Main parameter", "주로 조절하는 값")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>REINFORCE</td>
                        <td>{t("yes", "예")}</td>
                        <td><T en={<>none if the factor <InlineMath math="\gamma^t"/> is kept; most code, including ours, drops it</>} ko={<><InlineMath math="\gamma^t"/>를 남기면 없음. 이 저장소를 포함해 대부분의 코드는 뺀다</>}/></td>
                        <td>{t("improves for a small enough step and the exact gradient", "정확한 기울기로 충분히 작은 step을 가면 개선된다")}</td>
                        <td>step size</td>
                    </tr>
                    <tr>
                        <td>A2C</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("from errors of the critic, set by λ", "Critic의 오차에서 생기고 λ로 조절한다")}</td>
                        <td>{t("as REINFORCE", "REINFORCE와 같다")}</td>
                        <td>step size, λ</td>
                    </tr>
                    <tr>
                        <td>TRPO</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("as A2C", "A2C와 같다")}</td>
                        <td>{t("lower bound on the return in theory; the practical version approximates it", "이론에서는 return의 하한이 있다. 실제 알고리즘은 이를 근사한다")}</td>
                        <td>{t("radius δ of the KL constraint", "KL 제약의 반지름 δ")}</td>
                    </tr>
                    <tr>
                        <td>PPO</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("as A2C, and more after several epochs", "A2C와 같고, 여러 epoch을 돌면 더 커진다")}</td>
                        <td>{t("none", "없음")}</td>
                        <td>{t("clip range, epochs, step size", "Clipping 범위, epoch 수, step size")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>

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
                        <li><strong>Softmax 정책</strong>: 신경망이 행동마다 logit을 하나씩 출력한다. <strong>Gaussian 정책</strong>:
                            신경망이 평균을 출력하고 표준편차는 별도의 파라미터로 둔다.</li>
                        <li><strong>KL divergence</strong>{" "}
                            <InlineMath math="D_{\mathrm{KL}}(p \,\|\, q) = \sum_a p(a) \log \tfrac{p(a)}{q(a)}"/>: 두 분포가 얼마나
                            다른지 나타낸다. 두 분포가 같을 때만 0이고, 대칭이 아니다.</li>
                        <li><strong>Terminated와 truncated</strong>: 막대가 쓰러지는 것처럼 과제가 정말로 끝나면 terminated다. 시간이 다 되어
                            끊기면 truncated다. Truncated일 때는 bootstrap을 계속한다.</li>
                    </ul>
                    <p>
                        Actor-critic 페이지를 읽을 때는 TD 학습과 TD(λ)를, 움직이는 target으로 신경망을 학습하는 문제는 DQN을 알고 있으면
                        도움이 된다. TRPO에는 Lagrange multiplier와 quadratic form이 나온다.
                    </p>
                </>}
            />
        </>
    )
}

export default PolicyGradientIntro
