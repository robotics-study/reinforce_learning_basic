import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene} from "../../components/lab/scenes";
import python from "../../../../python/rl/policy_gradient/reinforce.py?raw";
import typescript from "../../libs/rl/algorithms/policy_gradient/reinforce.ts?raw";

const PSEUDOCODE = `theta = random policy weights;  w = random baseline weights
repeat:
    run N episodes with actions a ~ pi(. | s; theta)                         # 1
    for each step t of each episode:
        G[t] = r[t] + gamma * G[t+1]                                         # 2
        weight[t] = G[t] - V(s[t]; w)                                        # 3
    g = (1 / N) * sum over all steps of weight[t] * grad log pi(a[t] | s[t]) # 4
    theta = theta + Adam step along g                                        # 5
    fit V(s[t]; w) to G[t] by regression                                     # 6`

const GRAD = "\\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)"

const ReinforcePage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Value methods learn numbers and derive the policy from them. REINFORCE (Williams, 1992) skips that step. The
                    policy itself is a neural network that outputs action probabilities, and its weights climb the expected
                    return. The only information needed is a set of episodes played by the current policy. No model of the
                    dynamics appears anywhere, even though the return depends on the dynamics.
                </p>}
                ko={<p>
                    Value-based 방법은 값을 배운 뒤 그 값에서 정책을 끌어낸다. REINFORCE(Williams, 1992)는 이 단계를 거치지 않는다. 행동의
                    확률을 출력하는 신경망이 곧 정책이고, 그 가중치를 기대 return이 커지는 쪽으로 움직인다. 필요한 정보는 현재 정책으로
                    실행한 episode 몇 개뿐이다. return은 환경의 dynamics에 따라 달라지는데도 계산에는 dynamics model이 나오지 않는다.
                </p>}
            />

            <h2>{t("The Objective and Its Gradient", "Objective와 그 기울기")}</h2>
            <T
                en={<>
                    <p>
                        For cart-pole the network maps the four state variables to two logits, and a softmax turns them into the
                        probabilities of pushing left and right. For a continuous action it would output the mean of a Gaussian.
                        In both cases the quantity to maximize is the expected return of one episode:
                    </p>
                    <BlockMath math="J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\big[G(\tau)\big], \qquad G(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t"/>
                    <Terms items={[
                        ["\\theta", "weights of the policy network"],
                        ["\\tau", "one episode: all its states, actions, and rewards"],
                        ["p_\\theta", "distribution of episodes when acting with the policy"],
                        ["G(\\tau)", "discounted return of the episode"],
                        ["r_t, T", "reward at step t, and the number of steps"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The weights change the <em>distribution</em> under the expectation, so the gradient cannot simply be moved
                        inside. The identity <InlineMath math="\nabla p = p\,\nabla \log p"/> solves this. It turns the gradient
                        back into an expectation that can be estimated by sampling. The logarithm of the probability of an
                        episode is a sum, and the terms of the environment do not depend on{" "}
                        <InlineMath math="\theta"/>, so they vanish:
                    </p>
                    <BlockMath math={`\\nabla_\\theta J(\\theta) = \\mathbb{E}_{\\tau \\sim p_\\theta}\\Big[\\, G(\\tau) \\sum_{t=0}^{T-1} ${GRAD} \\Big]`}/>
                    <Terms items={[
                        ["J(\\theta)", "expected return of an episode"],
                        ["\\tau \\sim p_\\theta", "episode sampled by running the policy"],
                        ["G(\\tau)", "discounted return of that episode"],
                        ["\\pi_\\theta(a_t \\mid s_t)", "probability that the policy assigns to the action it took"],
                        ["\\nabla_\\theta \\log \\pi_\\theta", <><strong>new term</strong>: the score function, the direction in weight space that makes this action more likely</>],
                        ["T", "number of steps of the episode"],
                    ]}/>
                    <p>
                        This is the score function estimator, also called the likelihood ratio estimator. Each action is made more
                        likely in proportion to the return that followed. Differentiating the reward or the simulator is never
                        required, so the reward may be discontinuous and the environment may be a real machine.
                    </p>
                </>}
                ko={<>
                    <p>
                        cart-pole에서는 신경망이 상태 변수 네 개를 받아 logit 두 개를 내고, softmax가 이를 왼쪽과 오른쪽으로 밀 확률로
                        바꾼다. 연속 행동이라면 Gaussian의 평균을 출력하면 된다. 어느 쪽이든 최대화할 양은 episode 하나의 기대
                        return이다.
                    </p>
                    <BlockMath math="J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\big[G(\tau)\big], \qquad G(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t"/>
                    <Terms items={[
                        ["\\theta", "정책 신경망의 가중치"],
                        ["\\tau", "episode 하나. 그 안의 상태, 행동, 보상 전체"],
                        ["p_\\theta", "이 정책으로 행동할 때 나오는 episode의 분포"],
                        ["G(\\tau)", "그 episode의 discounted return"],
                        ["r_t, T", "t번째 보상과 episode의 스텝 수"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        가중치는 기댓값 아래에 있는 <em>분포</em>를 바꾼다. 그래서 기울기를 기댓값 안으로 그냥 넣을 수 없다. 항등식{" "}
                        <InlineMath math="\nabla p = p\,\nabla \log p"/>를 쓰면 기울기가 다시 기댓값 꼴이 되고, sample로 추정할 수
                        있다. episode 확률의 로그는 합으로 풀리는데, 환경에서 온 항은 <InlineMath math="\theta"/>와 무관하므로
                        사라진다.
                    </p>
                    <BlockMath math={`\\nabla_\\theta J(\\theta) = \\mathbb{E}_{\\tau \\sim p_\\theta}\\Big[\\, G(\\tau) \\sum_{t=0}^{T-1} ${GRAD} \\Big]`}/>
                    <Terms items={[
                        ["J(\\theta)", "episode의 기대 return"],
                        ["\\tau \\sim p_\\theta", "정책을 실행해 얻은 episode sample"],
                        ["G(\\tau)", "그 episode의 discounted return"],
                        ["\\pi_\\theta(a_t \\mid s_t)", "실제로 한 행동에 정책이 준 확률"],
                        ["\\nabla_\\theta \\log \\pi_\\theta", <><strong>새로 추가된 항</strong>. score function. 이 행동의 확률을 높이는 가중치 방향이다</>],
                        ["T", "episode의 스텝 수"],
                    ]}/>
                    <p>
                        이것을 score function 추정량 또는 likelihood ratio 추정량이라고 한다. 행동의 확률을 그 뒤에 얻은 return에
                        비례해 높인다. 보상이나 시뮬레이터를 미분할 일이 없으므로 보상이 불연속이어도 되고, 환경이 실제 기계여도 된다.
                    </p>
                </>}
            />

            <h2>{t("Reward-to-Go and the Baseline", "Reward-to-go와 baseline")}</h2>
            <T
                en={<>
                    <p>
                        The estimator above is correct on average and very noisy. Every action is credited with the whole return,
                        including rewards that were received before it. Those earlier rewards contribute zero on average and add
                        variance, so they can be dropped. A second change subtracts a number that depends only on the state:
                    </p>
                    <BlockMath math={`\\begin{gathered} \\nabla_\\theta J(\\theta) = \\mathbb{E}\\Big[\\sum_{t=0}^{T-1} \\gamma^t\\, ${GRAD}\\,\\big(G_t - b(s_t)\\big)\\Big] \\\\[4pt] G_t = \\sum_{k=t}^{T-1} \\gamma^{k-t} r_k \\end{gathered}`}/>
                    <Terms items={[
                        ["G_t", <><strong>new term</strong>: reward-to-go, the discounted return from step t on</>],
                        ["b(s_t)", <><strong>new term</strong>: baseline, any function of the state that does not depend on the action</>],
                        ["\\pi_\\theta(a_t \\mid s_t)", "probability of the action taken"],
                        ["\\gamma, r_k, T", "discount factor, reward at step k, number of steps"],
                        ["\\mathbb{E}", "average over episodes of the current policy"],
                    ]}/>
                    <p>
                        In cart-pole every reward is <InlineMath math="+1"/>, so without a baseline every action is reinforced,
                        good or bad, and only the difference between the pushes carries information. With{" "}
                        <InlineMath math="b(s) \approx V^\pi(s)"/> the weight asks whether things went better than usual from this
                        state. It is positive for good actions and negative for bad ones. The code learns this value function by
                        regression on the observed returns.
                    </p>
                    <p>
                        Practical code, including ours, drops the factor <InlineMath math="\gamma^t"/>. The exact formula would
                        almost ignore everything after the first few hundred steps, because it only cares about the return from the
                        start. Without the factor all steps count equally, which works better in practice, but the resulting
                        direction is in general not the gradient of any function (Nota &amp; Thomas, 2019).
                    </p>
                </>}
                ko={<>
                    <p>
                        위의 추정량은 평균은 맞지만 noise가 아주 크다. 모든 행동이 return 전체를 자기 몫으로 받는다. 그 행동보다 먼저 받은
                        보상까지 들어 있다. 앞선 보상은 평균적으로 0만큼 기여하면서 분산만 키우므로 빼도 된다. 여기에 더해 상태에만
                        의존하는 값을 하나 뺀다.
                    </p>
                    <BlockMath math={`\\begin{gathered} \\nabla_\\theta J(\\theta) = \\mathbb{E}\\Big[\\sum_{t=0}^{T-1} \\gamma^t\\, ${GRAD}\\,\\big(G_t - b(s_t)\\big)\\Big] \\\\[4pt] G_t = \\sum_{k=t}^{T-1} \\gamma^{k-t} r_k \\end{gathered}`}/>
                    <Terms items={[
                        ["G_t", <><strong>새로 추가된 항</strong>. reward-to-go. t번째 스텝 이후의 discounted return이다</>],
                        ["b(s_t)", <><strong>새로 추가된 항</strong>. baseline. 행동에 의존하지 않는 임의의 상태 함수다</>],
                        ["\\pi_\\theta(a_t \\mid s_t)", "실제로 한 행동의 확률"],
                        ["\\gamma, r_k, T", "discount factor, k번째 보상, 스텝 수"],
                        ["\\mathbb{E}", "현재 정책으로 얻은 episode에 대한 평균"],
                    ]}/>
                    <p>
                        cart-pole의 보상은 언제나 <InlineMath math="+1"/>이다. baseline이 없으면 좋은 행동이든 나쁜 행동이든 모두
                        확률을 높이려 하고, 높이는 정도의 차이에만 정보가 담긴다. <InlineMath math="b(s) \approx V^\pi(s)"/>로 두면
                        이 상태에서 평소보다 잘됐는지가 가중치가 된다. 좋은 행동에는 양수, 나쁜 행동에는 음수가 붙는다. 코드는 관측한
                        return에 회귀해 이 value function을 배운다.
                    </p>
                    <p>
                        실제 코드는 대부분 <InlineMath math="\gamma^t"/>를 뺀다. 이 페이지의 코드도 그렇다. 정확한 식은 출발점에서 본
                        return만 따지므로 수백 스텝이 지나면 그 뒤의 일을 거의 무시한다. 이 인자를 빼면 모든 스텝이 똑같이 반영되고
                        실제로도 더 잘 배운다. 대신 그렇게 얻은 방향은 일반적으로 어떤 함수의 기울기도 아니다(Nota &amp; Thomas, 2019).
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Unbiased, high variance.</strong> With the factor <InlineMath math="\gamma^t"/> and a baseline that
                        does not depend on the sampled actions, the expected update is the exact gradient. The variance grows with
                        the length of the episode, because <InlineMath math="G_t"/> sums the randomness of every later step.</li>
                    <li><strong>Finds a local optimum at best.</strong> With exact gradients and decreasing steps it approaches a
                        stationary point of <InlineMath math="J"/>. Nothing guarantees that this point is the global optimum.</li>
                    <li><strong>On-policy.</strong> The expectation is over episodes of the current policy. After one update the
                        data are out of date and are thrown away, so many episodes are needed.</li>
                    <li><strong>Handles continuous and stochastic policies.</strong> There is no maximum over actions, only a
                        density that can be sampled and differentiated.</li>
                    <li><strong>Cost per update</strong>: one forward and one backward pass over all collected steps, plus the
                        regression of the baseline. Memory holds the current episodes only.</li>
                </ul>}
                ko={<ul>
                    <li><strong>편향이 없고 분산이 크다.</strong> <InlineMath math="\gamma^t"/>를 남기고 baseline이 sample로 뽑힌
                        행동에 의존하지 않으면 갱신의 기댓값은 정확한 기울기다. <InlineMath math="G_t"/>에는 이후 모든 스텝의
                        무작위성이 더해지므로 분산은 episode가 길수록 커진다.</li>
                    <li><strong>기껏해야 local optimum을 찾는다.</strong> 기울기가 정확하고 step을 줄여 가면{" "}
                        <InlineMath math="J"/>의 stationary point에 가까워진다. 그 점이 전역 최적이라는 보장은 없다.</li>
                    <li><strong>On-policy다.</strong> 기댓값은 현재 정책의 episode에 대한 것이다. 한 번 갱신하면 데이터가 낡아서
                        버려야 하고, 그만큼 episode가 많이 필요하다.</li>
                    <li><strong>연속 행동과 stochastic policy를 다룬다.</strong> 행동에 대한 최댓값이 없다. sample을 뽑고 미분할 수 있는
                        밀도만 있으면 된다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 모은 스텝 전체에 대한 forward pass와 backward pass 한 번에 baseline 회귀를 더한 것이다.
                        메모리에는 지금 모은 episode만 둔다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Collect a batch of episodes, compute the weights, take one gradient step, and start over with new episodes.
                </p>}
                ko={<p>
                    episode를 한 묶음 모아 가중치를 계산하고, 기울기를 따라 한 번 움직인 뒤 새 episode로 다시 시작한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sample the actions. Taking the most probable action instead would remove exploration and break the
                        derivation, which assumes <InlineMath math="a \sim \pi"/>.</li>
                    <li>Compute the reward-to-go backwards in a single pass.</li>
                    <li>Subtract the baseline and treat the result as a constant. Letting the gradient flow into{" "}
                        <InlineMath math="V"/> here is a common bug.</li>
                    <li>Automatic differentiation needs a scalar, so the code differentiates{" "}
                        <InlineMath math="-\tfrac1N \sum_t w_t \log \pi(a_t \mid s_t)"/>. Its value means nothing and does not
                        measure progress. Watch the return instead.</li>
                    <li>One step only. The batch does not describe the new policy.</li>
                    <li>Fit the baseline <em>after</em> using it. A baseline already fitted to these returns depends on the sampled
                        actions, and the proof below no longer applies.</li>
                </ol>}
                ko={<ol>
                    <li>행동은 확률에 따라 뽑는다. 확률이 가장 높은 행동만 고르면 exploration이 사라지고,{" "}
                        <InlineMath math="a \sim \pi"/>를 가정한 유도도 성립하지 않는다.</li>
                    <li>reward-to-go는 뒤에서 앞으로 한 번 훑어 계산한다.</li>
                    <li>baseline을 빼고 그 결과를 상수로 취급한다. 여기서 기울기가 <InlineMath math="V"/>로 흐르게 두는 버그가
                        흔하다.</li>
                    <li>자동미분에는 스칼라가 필요하므로 코드는{" "}
                        <InlineMath math="-\tfrac1N \sum_t w_t \log \pi(a_t \mid s_t)"/>를 미분한다. 이 값 자체에는 뜻이 없고
                        학습이 잘되는지도 알려 주지 않는다. return을 봐야 한다.</li>
                    <li>한 번만 움직인다. 이 데이터는 새 정책에서 나온 것이 아니다.</li>
                    <li>baseline은 쓰고 <em>난 뒤</em>에 맞춘다. 같은 return에 먼저 맞춘 baseline은 뽑힌 행동에 의존하게 되어 아래
                        증명이 성립하지 않는다.</li>
                </ol>}
            />

            <Proof title={t("Policy gradient theorem, step by step", "Policy gradient theorem의 단계별 증명")}>
                <T
                    en={<>
                        <p>
                            Assume episodes of at most <InlineMath math="T"/> steps (pad shorter ones with zero rewards), bounded
                            rewards, and a policy that is positive and differentiable in <InlineMath math="\theta"/> with bounded
                            derivatives, so that sums and gradients can be exchanged.
                        </p>
                        <p><strong>Step 1.</strong> Write the expectation as a sum over episodes and use{" "}
                            <InlineMath math="\nabla p = p\,\nabla\log p"/>:</p>
                        <BlockMath math="\nabla_\theta J = \sum_\tau \nabla_\theta p_\theta(\tau)\, G(\tau) = \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, G(\tau)"/>
                        <Terms items={[
                            ["J", "expected return"],
                            ["p_\\theta(\\tau)", "probability of the episode (an integral replaces the sum for continuous spaces)"],
                            ["G(\\tau)", "return of the episode; it depends on the episode, not directly on the weights"],
                            ["\\theta", "policy weights"],
                        ]}/>
                        <p><strong>Step 2.</strong> Factor the probability of an episode and take the logarithm. Only the policy
                            terms depend on <InlineMath math="\theta"/>:</p>
                        <BlockMath math="\begin{gathered} p_\theta(\tau) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t) \\[4pt] \nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \end{gathered}"/>
                        <Terms items={[
                            ["\\rho_0", "distribution of the first state"],
                            ["P", "transition probability of the environment, unknown to the agent"],
                            ["\\pi_\\theta", "policy"],
                            ["\\tau, T", "episode and its number of steps"],
                        ]}/>
                        <p>Together these two steps give the first form of the gradient.</p>
                        <p><strong>Step 3.</strong> Take a reward <InlineMath math="r_k"/> with <InlineMath math="k < t"/>. It is
                            fixed once the history <InlineMath math="h_t"/> (everything up to and including{" "}
                            <InlineMath math="s_t"/>) is known. Conditioning on that history,</p>
                        <BlockMath math="\begin{gathered} \mathbb{E}\big[r_k\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\big] = \mathbb{E}\Big[r_k \sum_a \pi_\theta(a \mid s_t)\, \nabla_\theta \log \pi_\theta(a \mid s_t)\Big] \\[4pt] = \mathbb{E}\Big[r_k\, \nabla_\theta \sum_a \pi_\theta(a \mid s_t)\Big] = \mathbb{E}\big[r_k\, \nabla_\theta 1\big] = 0 \end{gathered}"/>
                        <Terms items={[
                            ["r_k", "reward received before step t"],
                            ["\\pi_\\theta(a \\mid s_t)", "policy, whose probabilities sum to 1 over the actions a"],
                            ["\\mathbb{E}", "average over episodes; the inner sum averages over the action at step t"],
                        ]}/>
                        <p><strong>Step 4.</strong> Drop those terms. What remains of the return next to the score of step{" "}
                            <InlineMath math="t"/> is <InlineMath math="\sum_{k \ge t} \gamma^k r_k = \gamma^t G_t"/>. Hence</p>
                        <BlockMath math="\nabla_\theta J = \mathbb{E}\Big[\sum_{t=0}^{T-1} \gamma^t\, G_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]"/>
                        <Terms items={[
                            ["G_t", "reward-to-go from step t"],
                            ["\\gamma^t", "discount factor to the power t"],
                            ["\\pi_\\theta", "policy"],
                            ["J, \\theta, T", "expected return, policy weights, number of steps"],
                        ]}/>
                        <p>
                            Averaging <InlineMath math="G_t"/> over the future given <InlineMath math="(s_t, a_t)"/> turns it into{" "}
                            <InlineMath math="Q^\pi(s_t, a_t)"/>, the form in Sutton et al. (1999).{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            episode는 최대 <InlineMath math="T"/>스텝이고(짧은 episode는 보상 0으로 채운다) 보상은 유계라고 가정한다.
                            정책은 양수이고 <InlineMath math="\theta"/>로 미분할 수 있으며 도함수가 유계여서 합과 기울기의 순서를 바꿀 수
                            있다고 하자.
                        </p>
                        <p><strong>1단계.</strong> 기댓값을 episode에 대한 합으로 쓰고{" "}
                            <InlineMath math="\nabla p = p\,\nabla\log p"/>를 적용한다.</p>
                        <BlockMath math="\nabla_\theta J = \sum_\tau \nabla_\theta p_\theta(\tau)\, G(\tau) = \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, G(\tau)"/>
                        <Terms items={[
                            ["J", "기대 return"],
                            ["p_\\theta(\\tau)", "episode의 확률. 연속 공간이면 합 대신 적분이다"],
                            ["G(\\tau)", "episode의 return. episode가 정해지면 가중치와는 무관하다"],
                            ["\\theta", "정책의 가중치"],
                        ]}/>
                        <p><strong>2단계.</strong> episode의 확률을 인수로 나누고 로그를 취한다.{" "}
                            <InlineMath math="\theta"/>에 의존하는 것은 정책의 항뿐이다.</p>
                        <BlockMath math="\begin{gathered} p_\theta(\tau) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t) \\[4pt] \nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \end{gathered}"/>
                        <Terms items={[
                            ["\\rho_0", "첫 상태의 분포"],
                            ["P", "환경의 transition probability. agent는 알지 못한다"],
                            ["\\pi_\\theta", "정책"],
                            ["\\tau, T", "episode와 그 스텝 수"],
                        ]}/>
                        <p>두 단계를 합치면 본문의 첫 번째 꼴이 나온다.</p>
                        <p><strong>3단계.</strong> <InlineMath math="k < t"/>인 보상 <InlineMath math="r_k"/>를 보자.{" "}
                            <InlineMath math="s_t"/>를 포함한 그때까지의 기록 <InlineMath math="h_t"/>가 주어지면 이 보상은 이미
                            정해진 값이다. 이 기록을 조건으로 두면 다음이 성립한다.</p>
                        <BlockMath math="\begin{gathered} \mathbb{E}\big[r_k\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\big] = \mathbb{E}\Big[r_k \sum_a \pi_\theta(a \mid s_t)\, \nabla_\theta \log \pi_\theta(a \mid s_t)\Big] \\[4pt] = \mathbb{E}\Big[r_k\, \nabla_\theta \sum_a \pi_\theta(a \mid s_t)\Big] = \mathbb{E}\big[r_k\, \nabla_\theta 1\big] = 0 \end{gathered}"/>
                        <Terms items={[
                            ["r_k", "t번째 스텝보다 먼저 받은 보상"],
                            ["\\pi_\\theta(a \\mid s_t)", "정책. 행동 a에 대해 더하면 1이다"],
                            ["\\mathbb{E}", "episode에 대한 평균. 안쪽 합은 t번째 행동에 대한 평균이다"],
                        ]}/>
                        <p><strong>4단계.</strong> 이 항들을 버린다. <InlineMath math="t"/>번째 score 옆에 남는 return은{" "}
                            <InlineMath math="\sum_{k \ge t} \gamma^k r_k = \gamma^t G_t"/>이다. 따라서 다음을 얻는다.</p>
                        <BlockMath math="\nabla_\theta J = \mathbb{E}\Big[\sum_{t=0}^{T-1} \gamma^t\, G_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]"/>
                        <Terms items={[
                            ["G_t", "t번째 스텝 이후의 reward-to-go"],
                            ["\\gamma^t", "discount factor의 t제곱"],
                            ["\\pi_\\theta", "정책"],
                            ["J, \\theta, T", "기대 return, 정책의 가중치, 스텝 수"],
                        ]}/>
                        <p>
                            <InlineMath math="(s_t, a_t)"/>가 주어졌을 때 <InlineMath math="G_t"/>를 미래에 대해 평균 내면{" "}
                            <InlineMath math="Q^\pi(s_t, a_t)"/>가 된다. Sutton et al.(1999)이 쓴 꼴이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>
            <Proof title={t("A baseline adds no bias, and which one reduces the variance most",
                "baseline이 편향을 만들지 않는 이유와 분산을 가장 많이 줄이는 baseline")}>
                <T
                    en={<>
                        <p>
                            Assume that <InlineMath math="b(s)"/> does not depend on the action drawn in <InlineMath math="s"/>.
                        </p>
                        <p><strong>Step 1 (no bias).</strong> For every state,</p>
                        <BlockMath math="\mathbb{E}_{a \sim \pi_\theta}\big[b(s)\, \nabla_\theta \log \pi_\theta(a \mid s)\big] = b(s)\, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s)\, \nabla_\theta 1 = 0"/>
                        <Terms items={[
                            ["b(s)", "baseline, constant with respect to the action"],
                            ["\\pi_\\theta(a \\mid s)", "policy; its probabilities sum to 1"],
                            ["\\theta", "policy weights"],
                        ]}/>
                        <p>
                            Subtracting it changes each sample and leaves the mean unchanged.
                        </p>
                        <p><strong>Step 2 (variance).</strong> Look at one weight of the network and one state. Let{" "}
                            <InlineMath math="z"/> be the score for that weight. Since the mean does not depend on{" "}
                            <InlineMath math="b"/>, only the second moment matters:</p>
                        <BlockMath math="\frac{d}{db}\, \mathbb{E}\big[z^2 (G - b)^2\big] = -2\,\mathbb{E}\big[z^2 G\big] + 2b\,\mathbb{E}\big[z^2\big] = 0 \;\Rightarrow\; b^* = \frac{\mathbb{E}[z^2 G]}{\mathbb{E}[z^2]}"/>
                        <Terms items={[
                            ["z", "derivative of the log-probability with respect to one weight"],
                            ["G", "reward-to-go from this state"],
                            ["b", "value of the baseline in this state"],
                            ["b^*", "value with the smallest variance"],
                        ]}/>
                        <p>
                            The optimum is a mean of the return weighted by <InlineMath math="z^2"/>, and it differs for each
                            weight. When <InlineMath math="z^2"/> and <InlineMath math="G"/> are uncorrelated it equals{" "}
                            <InlineMath math="\mathbb{E}[G] = V^\pi(s)"/>. The value function is therefore a convenient choice that
                            is usually good and not exactly optimal (Greensmith et al., 2004). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="b(s)"/>가 상태 <InlineMath math="s"/>에서 뽑은 행동에 의존하지 않는다고 가정한다.
                        </p>
                        <p><strong>1단계 (편향 없음).</strong> 모든 상태에서 다음이 성립한다.</p>
                        <BlockMath math="\mathbb{E}_{a \sim \pi_\theta}\big[b(s)\, \nabla_\theta \log \pi_\theta(a \mid s)\big] = b(s)\, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s)\, \nabla_\theta 1 = 0"/>
                        <Terms items={[
                            ["b(s)", "baseline. 행동에 대해서는 상수다"],
                            ["\\pi_\\theta(a \\mid s)", "정책. 확률을 모두 더하면 1이다"],
                            ["\\theta", "정책의 가중치"],
                        ]}/>
                        <p>baseline을 빼면 sample 하나하나는 달라지지만 평균은 그대로다.</p>
                        <p><strong>2단계 (분산).</strong> 신경망의 가중치 하나와 상태 하나만 놓고 보자. 그 가중치에 대한 score를{" "}
                            <InlineMath math="z"/>라 한다. 평균은 <InlineMath math="b"/>와 무관하므로 second moment만 줄이면 된다.</p>
                        <BlockMath math="\frac{d}{db}\, \mathbb{E}\big[z^2 (G - b)^2\big] = -2\,\mathbb{E}\big[z^2 G\big] + 2b\,\mathbb{E}\big[z^2\big] = 0 \;\Rightarrow\; b^* = \frac{\mathbb{E}[z^2 G]}{\mathbb{E}[z^2]}"/>
                        <Terms items={[
                            ["z", "가중치 하나로 미분한 log 확률"],
                            ["G", "이 상태에서 본 reward-to-go"],
                            ["b", "이 상태의 baseline 값"],
                            ["b^*", "분산이 가장 작아지는 값"],
                        ]}/>
                        <p>
                            최적값은 <InlineMath math="z^2"/>로 가중한 return의 평균이고 가중치마다 다르다.{" "}
                            <InlineMath math="z^2"/>과 <InlineMath math="G"/>에 상관이 없으면{" "}
                            <InlineMath math="\mathbb{E}[G] = V^\pi(s)"/>와 같다. value function은 구하기 쉽고 대체로 좋은 baseline이지만
                            엄밀한 최적은 아니다(Greensmith et al., 2004). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Each update uses 8 episodes. The right chart shows the spread of the gradient between the episodes of one
                        batch, computed by differentiating each episode separately. With the default settings the return passed
                        180 within about 55 updates on all five seeds we tried and was above 195 at the end.
                    </p>
                    <p>
                        Turn <code>baseline</code> off. The spread in the second half of the run becomes roughly three to four
                        times as large, and four of the five seeds lost a good policy for a while. Then turn <code>reward_to_go</code> off as
                        well. Learning becomes much slower, and only one of five seeds was still above 180 at the end. The spread
                        also grows with the return itself, because the weights are longer sums, so compare runs at a similar
                        return.
                    </p>
                    <p>
                        An episode stops after 200 steps. Here this limit is part of the task: the return is the sum over at most
                        200 steps, and nothing is bootstrapped.
                    </p>
                </>}
                ko={<>
                    <p>
                        갱신 한 번에 episode 8개를 쓴다. 오른쪽 그래프는 한 묶음 안에서 episode마다 기울기가 얼마나 다른지를 나타낸다.
                        episode를 하나씩 따로 미분해 계산한 값이다. 기본 설정으로는 seed 다섯 개 모두 갱신 55번쯤 안에 return이 180을
                        넘었고, 끝날 때는 195 이상이었다.
                    </p>
                    <p>
                        <code>baseline</code>을 꺼 본다. 학습 후반의 표준편차가 대략 서너 배로 커지고, 다섯 seed 중 넷에서 잘하던 정책이
                        한동안 무너졌다. 이어서 <code>reward_to_go</code>까지 끄면 학습이 훨씬 느려진다. 이때 끝까지 180을 넘긴
                        것은 seed 다섯 개 중 하나뿐이었다. 기울기의 표준편차는 return이 커질수록 함께 커진다. 더 긴 합이 가중치가 되기
                        때문이다. 그래서 실행끼리 비교할 때는 return이 비슷한 구간을 봐야 한다.
                    </p>
                    <p>
                        episode는 200스텝에서 끝난다. 여기서는 이 제한을 과제의 일부로 본다. return은 최대 200스텝까지의 합이고
                        bootstrap은 쓰지 않는다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="reinforce"
                label={t("REINFORCE on cart-pole", "cart-pole을 배우는 REINFORCE")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "baseline", values: [true, false]},
                    {name: "reward_to_go", values: [true, false]},
                    {name: "lr", values: [0.001, 0.003, 0.01]},
                ]}
                charts={[
                    {
                        title: {en: "Mean return of the batch", ko: "batch의 평균 return"}, smooth: 5, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Standard deviation of the per-episode gradient", ko: "episode별 기울기의 표준편차"}, smooth: 5,
                        series: [{metric: "grad_std", label: {en: "standard deviation", ko: "표준편차"}}],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The policy classes and the regression of the critic are in <code>common.py</code> and{" "}
                    <code>common.ts</code> next to these files. The original paper uses plain stochastic gradient steps, and this
                    code uses Adam.
                </p>}
                ko={<p>
                    정책 클래스와 critic 회귀는 같은 디렉토리의 <code>common.py</code>와 <code>common.ts</code>에 있다. 원 논문은 평범한
                    stochastic gradient 갱신을 쓰고, 이 코드는 Adam을 쓴다.
                </p>}
            />
            <Source section="policy_gradient" slug="reinforce" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    R. J. Williams,{" "}
                    <a href="https://doi.org/10.1007/BF00992696" target="_blank" rel="noopener noreferrer">
                        <em>Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning</em></a>,
                    Machine Learning 8, 1992.
                </li>
                <li>
                    R. S. Sutton, D. McAllester, S. Singh, Y. Mansour,{" "}
                    <a href="https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html" target="_blank" rel="noopener noreferrer">
                        <em>Policy Gradient Methods for Reinforcement Learning with Function Approximation</em></a>, NIPS 1999.
                </li>
                <li>
                    E. Greensmith, P. L. Bartlett, J. Baxter,{" "}
                    <a href="https://jmlr.org/papers/v5/greensmith04a.html" target="_blank" rel="noopener noreferrer">
                        <em>Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning</em></a>, JMLR 5, 2004.
                </li>
                <li>
                    C. Nota, P. S. Thomas,{" "}
                    <a href="https://arxiv.org/abs/1906.07073" target="_blank" rel="noopener noreferrer">
                        <em>Is the Policy Gradient a Gradient?</em></a>, 2019.
                </li>
            </ul>
        </>
    )
}

export default ReinforcePage
