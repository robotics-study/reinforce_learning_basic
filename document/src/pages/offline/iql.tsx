import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CrossingValueScene} from "../../components/lab/scenes_offline";
import python from "../../../../python/rl/offline/iql.py?raw";
import typescript from "../../libs/rl/algorithms/offline/iql.ts?raw";

const PSEUDOCODE = `D = fixed dataset;  Q, V, pi = random networks;  Q_target = Q
for each gradient step:
    sample a minibatch (s, a, r, s', terminated) from D
    u = Q_target(s, a) - V(s)                                                 # 1
    one Adam step for V on the mean of |tau - 1(u < 0)| * u^2                 # 2
    y = r + gamma * (1 - terminated) * V(s')                                  # 3
    one Adam step for Q on the mean of (Q(s, a) - y)^2
    Q_target = (1 - rho) * Q_target + rho * Q
    w = min(exp(beta * (Q_target(s, a) - V(s))), 100)                         # 4
    one Adam step for pi on the mean of -w * log pi(a | s)                    # 5`

const LOSS_V = String.raw`L_V(\psi) = \mathbb{E}_{(s,a) \sim D}\big[ L_2^\tau\big(\bar Q(s,a) - V_\psi(s)\big) \big], \qquad L_2^\tau(u) = \lvert \tau - \mathbb{1}(u < 0) \rvert\, u^2`
const LOSS_Q = String.raw`L_Q(\theta) = \mathbb{E}_{(s,a,r,s',d) \sim D}\big[ \big( r + \gamma (1 - d) V_\psi(s') - Q_\theta(s,a) \big)^2 \big]`
const LOSS_PI = String.raw`L_\pi(\phi) = -\,\mathbb{E}_{(s,a) \sim D}\Big[ \exp\!\big(\beta\, (\bar Q(s,a) - V_\psi(s))\big)\, \log \pi_\phi(a \mid s) \Big]`
const FOC = String.raw`\tau\, \mathbb{E}\big[(X - m_\tau)_+\big] = (1 - \tau)\, \mathbb{E}\big[(m_\tau - X)_+\big]`

const IqlPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    CQL lets the network evaluate unseen actions and then lowers their values. Implicit Q-Learning (IQL;
                    Kostrikov, Nair &amp; Levine, 2022) never evaluates them. It learns only from actions in the log, and still
                    finds the value of the best logged action by changing the shape of a regression loss. In the
                    demo it finds a route that no logged walk contains.
                </p>}
                ko={<p>
                    CQL은 데이터에 없는 행동도 일단 평가한 다음 그 값을 낮춘다. Implicit Q-Learning(IQL, Kostrikov, Nair &amp; Levine, 2022)은
                    그런 행동을 아예 평가하지 않는다. 기록에 있는 행동만 보고 배우면서, 회귀 손실의 모양을 바꿔 기록된 행동 가운데 가장 좋은
                    것의 value를 알아낸다. 데모에서는 어떤 기록에도 통째로 들어 있지 않은 길을 찾아낸다.
                </p>}
            />

            <h2>{t("Learning Without Querying Unseen Actions", "데이터에 없는 행동을 묻지 않는 학습")}</h2>
            <T
                en={<p>
                    Given is a fixed data set <InlineMath math="D"/> of transitions <InlineMath math="(s, a, r, s', d)"/>{" "}
                    collected by a behaviour policy <InlineMath math="\pi_\beta"/>. No further interaction is possible. A
                    policy better than <InlineMath math="\pi_\beta"/> is sought. The target of Q-learning,{" "}
                    <InlineMath math="r + \gamma \max_{a'} Q(s', a')"/>, compares all actions in <InlineMath math="s'"/>,
                    and for an action that never occurs in <InlineMath math="D"/> the value <InlineMath math="Q(s', a')"/>{" "}
                    is an unconstrained output of the network. The maximum prefers those outputs that are too high. The data
                    support a smaller goal, the optimality equation restricted to actions that{" "}
                    <InlineMath math="\pi_\beta"/> can take:
                </p>}
                ko={<p>
                    주어진 것은 behaviour policy <InlineMath math="\pi_\beta"/>가 모은 transition{" "}
                    <InlineMath math="(s, a, r, s', d)"/>의 고정된 데이터 <InlineMath math="D"/>다. 환경과 더 상호작용할 수는 없다. 찾으려는 것은{" "}
                    <InlineMath math="\pi_\beta"/>보다 나은 정책이다. Q-learning의 target{" "}
                    <InlineMath math="r + \gamma \max_{a'} Q(s', a')"/>는 <InlineMath math="s'"/>의 모든 행동을 비교한다. 그런데{" "}
                    <InlineMath math="D"/>에 한 번도 나오지 않은 행동의 <InlineMath math="Q(s', a')"/>은 학습으로 정해진 적이 없는 출력이고, 최댓값은 그 가운데
                    지나치게 큰 것을 고른다. 데이터로 풀 수 있는 것은 <InlineMath math="\pi_\beta"/>가 할 수 있는 행동으로 범위를 좁힌 optimality equation이다.
                </p>}
            />
            <BlockMath math="Q^*_D(s, a) = \mathbb{E}\Big[r + \gamma \max_{a' :\, \pi_\beta(a' \mid s') > 0} Q^*_D(s', a')\Big]"/>
            <Terms items={[
                ["Q^*_D", <T en={<><strong>new term</strong>: optimal action value among policies that use only actions in the support of the behaviour policy</>} ko={<><strong>새로 추가된 항</strong>. behaviour policy가 고를 수 있는 행동만 쓰는 정책 가운데 최적인 정책의 action value</>}/>],
                ["\\pi_\\beta(a' \\mid s')", t("probability of the action under the behaviour policy", "behaviour policy가 그 행동을 할 확률")],
                ["r, s'", t("reward and next state", "보상과 다음 상태")],
                ["\\gamma", "discount factor"],
            ]}/>
            <T
                en={<p>
                    The remaining difficulty is the restricted maximum. In a large state space every state occurs about
                    once, so one cannot list the logged actions of <InlineMath math="s'"/> and compare them. IQL obtains the
                    maximum from a regression on single samples.
                </p>}
                ko={<p>
                    남은 문제는 범위를 좁힌 최댓값을 어떻게 구하느냐다. 상태공간이 크면 같은 상태는 거의 한 번씩만 나오므로, <InlineMath math="s'"/>에서 기록된 행동을 모아 비교할 수
                    없다. IQL은 sample을 하나씩 쓰는 회귀로 이 최댓값을 구한다.
                </p>}
            />

            <h2>{t("Expectile Regression", "Expectile regression")}</h2>
            <T
                en={<>
                    <p>
                        Sarsa uses the next action from the log in its target, so it never queries an unseen action. It learns the
                        value of the behaviour policy, though, and we want something better than that. In each state, the logged
                        actions have different values. The mean of those values belongs to the behaviour policy. Their maximum
                        belongs to the best policy the data supports. Expectiles lie between the two:
                    </p>
                    <BlockMath math={LOSS_V}/>
                    <Terms items={[
                        ["V_\\psi(s)", "network for the state value, with weights ψ"],
                        ["\\bar Q(s, a)", "target network of the action value, read at the logged action only"],
                        ["L_2^\\tau", <><strong>new term</strong>: asymmetric squared error</>],
                        ["\\tau", <><strong>new term</strong>: expectile in (0, 1). 0.5 gives the ordinary mean</>],
                        ["\\mathbb{1}(u < 0)", "1 when the value V is above the sample, otherwise 0"],
                        ["D", "fixed dataset"],
                    ]}/>
                    <p>
                        For <InlineMath math="\tau = 0.9"/>, a sample above <InlineMath math="V"/> has nine times the weight of one below. The solution moves toward the largest sample. Take a state where a share{" "}
                        <InlineMath math="p"/> of the logs chooses an action worth <InlineMath math="q"/> and the rest an action
                        worth 0. Balancing the two sides gives
                    </p>
                    <BlockMath math="V = \frac{\tau p}{\tau p + (1 - \tau)(1 - p)}\; q"/>
                    <Terms items={[
                        ["V", "expectile of the two values"],
                        ["p", "share of the logs that take the good action"],
                        ["q", "value of the good action"],
                        ["\\tau", "expectile"],
                    ]}/>
                    <p>
                        With <InlineMath math="p = 1/3"/> the factor is 0.33 for <InlineMath math="\tau = 0.5"/>, 0.54 for 0.7, and
                        0.82 for 0.9. The crossing in the demo has just this structure.
                    </p>
                </>}
                ko={<>
                    <p>
                        Sarsa는 target에 기록된 다음 행동을 쓰므로 데이터에 없는 행동을 묻는 일이 없다. 하지만 그렇게 배운 값은 behaviour
                        policy의 value이고, 우리는 그보다 나은 것을 원한다. 한 상태에서 기록된 행동들의 값은 서로 다르다. 그 평균은 behaviour
                        policy의 value이고, 최댓값은 데이터로 얻을 수 있는 가장 좋은 정책의 value다. Expectile은 이 둘 사이의 값이다.
                    </p>
                    <BlockMath math={LOSS_V}/>
                    <Terms items={[
                        ["V_\\psi(s)", "state value를 내는 신경망. 가중치는 ψ"],
                        ["\\bar Q(s, a)", "action value의 target network. 기록된 행동에서만 읽는다"],
                        ["L_2^\\tau", <><strong>새로 추가된 항</strong>. 좌우가 다른 제곱 오차</>],
                        ["\\tau", <><strong>새로 추가된 항</strong>. 0과 1 사이의 expectile. 0.5면 보통의 평균이다</>],
                        ["\\mathbb{1}(u < 0)", "V가 sample보다 크면 1, 아니면 0"],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>
                        <InlineMath math="\tau = 0.9"/>이면 <InlineMath math="V"/>보다 큰 sample의 오차에 작은 sample의 아홉 배 가중치가 붙는다. 그래서
                        답이 가장 큰 sample 쪽으로 옮겨 간다. 어떤 상태에서 기록의 <InlineMath math="p"/>만큼은 값이{" "}
                        <InlineMath math="q"/>인 행동을 하고 나머지는 값이 0인 행동을 했다고 하자. 양쪽의 가중 오차가 같아지는 값은 다음과 같다.
                    </p>
                    <BlockMath math="V = \frac{\tau p}{\tau p + (1 - \tau)(1 - p)}\; q"/>
                    <Terms items={[
                        ["V", "두 값의 expectile"],
                        ["p", "좋은 행동을 한 기록의 비율"],
                        ["q", "좋은 행동의 값"],
                        ["\\tau", "expectile"],
                    ]}/>
                    <p>
                        <InlineMath math="p = 1/3"/>일 때 <InlineMath math="q"/>에 곱해지는 수는 <InlineMath math="\tau = 0.5"/>에서 0.33,
                        0.7에서 0.54, 0.9에서 0.82다. 데모의 교차로가 바로 이런 상황이다.
                    </p>
                </>}
            />
            <h3>{t("Computing an expectile", "Expectile의 계산")}</h3>
            <T
                en={<p>
                    The formula for two values is a special case of the optimality condition. Write <InlineMath math="m"/>{" "}
                    for the unknown value of <InlineMath math="V"/> and <InlineMath math="X"/> for the random value{" "}
                    <InlineMath math="\bar Q(s, a)"/>. The derivative of <InlineMath math="\mathbb{E}[L_2^\tau(X - m)]"/>{" "}
                    with respect to <InlineMath math="m"/> is{" "}
                    <InlineMath math="-2\,\mathbb{E}\big[\,|\tau - \mathbb{1}(X < m)|\,(X - m)\big]"/>. Setting it to 0 and
                    separating samples above and below <InlineMath math="m"/> gives
                </p>}
                ko={<p>
                    두 값에 대한 식은 최적 조건의 특수한 경우다. 구하려는 <InlineMath math="V"/>의 값을 <InlineMath math="m"/>, 무작위 값{" "}
                    <InlineMath math="\bar Q(s, a)"/>를 <InlineMath math="X"/>로 쓰자.{" "}
                    <InlineMath math="\mathbb{E}[L_2^\tau(X - m)]"/>을 <InlineMath math="m"/>으로 미분하면{" "}
                    <InlineMath math="-2\,\mathbb{E}\big[\,|\tau - \mathbb{1}(X < m)|\,(X - m)\big]"/>이다. 이 값을 0으로 두고{" "}
                    <InlineMath math="m"/>보다 큰 sample과 작은 sample을 나누면 다음과 같다.
                </p>}
            />
            <BlockMath math="\tau\, \mathbb{E}\big[(X - m)_+\big] = (1 - \tau)\, \mathbb{E}\big[(m - X)_+\big]"/>
            <Terms items={[
                ["m", t("the τ-expectile of X", "X의 τ-expectile")],
                ["X", t("value of a logged action, random because the action is drawn from the behaviour policy", "기록된 행동의 value. 행동을 behaviour policy로 뽑으므로 확률변수다")],
                ["(\\cdot)_+", t("positive part, max(·, 0)", "양수 부분. max(·, 0)")],
                ["\\tau", t("level in (0, 1)", "0과 1 사이의 값")],
            ]}/>
            <T
                en={<p>
                    For two values, <InlineMath math="0 < m < q"/>, the condition reads{" "}
                    <InlineMath math="\tau p (q - m) = (1 - \tau)(1 - p) m"/>, and solving for <InlineMath math="m"/> gives
                    the formula above. Now take three logged actions with the values 0, 1 and 2 and the probabilities 0.5,
                    0.4 and 0.1. For <InlineMath math="\tau = 0.9"/> suppose that <InlineMath math="m"/> lies between 1 and
                    2. The condition is <InlineMath math="0.9 \cdot 0.1\,(2 - m) = 0.1\,\big(0.5\, m + 0.4\,(m - 1)\big)"/>,
                    so <InlineMath math="0.18 - 0.09 m = 0.09 m - 0.04"/> and <InlineMath math="m = 0.22 / 0.18 = 1.222"/>,
                    which lies in the assumed interval. Other levels:
                </p>}
                ko={<p>
                    두 값이고 <InlineMath math="0 < m < q"/>이면 이 조건은 <InlineMath math="\tau p (q - m) = (1 - \tau)(1 - p) m"/>이
                    되고, <InlineMath math="m"/>에 대해 풀면 위의 식이 나온다. 이번에는 기록된 행동 세 개의 값이 0, 1, 2이고 확률이 0.5, 0.4, 0.1이라고 하자.{" "}
                    <InlineMath math="\tau = 0.9"/>에서 <InlineMath math="m"/>이 1과 2 사이라고 가정하면 조건은{" "}
                    <InlineMath math="0.9 \cdot 0.1\,(2 - m) = 0.1\,\big(0.5\, m + 0.4\,(m - 1)\big)"/>이다. 즉{" "}
                    <InlineMath math="0.18 - 0.09 m = 0.09 m - 0.04"/>이므로 <InlineMath math="m = 0.22 / 0.18 = 1.222"/>이고,
                    가정한 구간 안에 있다. 다른 <InlineMath math="\tau"/>에서는 다음과 같다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th><InlineMath math="\tau"/></th><th>0.5</th><th>0.7</th><th>0.9</th><th>0.99</th><th>0.999</th></tr></thead>
                    <tbody>
                    <tr><td>Expectile</td><td>0.6</td><td>0.84</td><td>1.222</td><td>1.870</td><td>1.986</td></tr>
                    <tr><td>Quantile</td><td>0</td><td>1</td><td>1</td><td>2</td><td>2</td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<>
                    <p>
                        The quantile minimizes the absolute error with the same asymmetric weights. It depends only on how many
                        samples lie on each side, and it jumps between the values. The expectile also depends on the distances
                        and changes continuously. The table shows the effect of a rare good action. At{" "}
                        <InlineMath math="\tau = 0.9"/> the value 2, which has probability 0.1, is still far from reached. How
                        far it can be is bounded.
                    </p>
                    <p>
                        <strong>Distance to the maximum.</strong> Let <InlineMath math="x^*"/> be the largest value, taken with
                        probability at least <InlineMath math="p"/>, and let <InlineMath math="x_{\min}"/> be the smallest. In
                        the condition above the left side is at least <InlineMath math="\tau p\,(x^* - m)"/>, and the right side
                        is at most <InlineMath math="(1 - \tau)(x^* - x_{\min})"/>. Therefore
                    </p>
                </>}
                ko={<>
                    <p>
                        Quantile은 같은 비대칭 가중치로 절대 오차를 최소화하는 값이다. 양쪽에 sample이 몇 개 있는지에만 의존하고, 값들 사이를 건너뛴다. Expectile은 거리에도 의존하며
                        연속으로 변한다. 표에는 드물게 나오는 좋은 행동의 영향도 보인다. <InlineMath math="\tau = 0.9"/>에서는 확률이 0.1인 값 2에 아직 한참 못 미친다. 이
                        차이에는 상한이 있다.
                    </p>
                    <p>
                        <strong>최댓값까지의 거리.</strong> 가장 큰 값 <InlineMath math="x^*"/>의 확률이 <InlineMath math="p"/> 이상이고 가장 작은 값이{" "}
                        <InlineMath math="x_{\min}"/>이라고 하자. 위 조건의 좌변은 <InlineMath math="\tau p\,(x^* - m)"/> 이상이고 우변은{" "}
                        <InlineMath math="(1 - \tau)(x^* - x_{\min})"/> 이하다. 따라서 다음이 성립한다.
                    </p>
                </>}
            />
            <BlockMath math="0 \le x^* - m \le \frac{1 - \tau}{\tau} \cdot \frac{x^* - x_{\min}}{p}"/>
            <Terms items={[
                ["x^*", t("largest value of X", "X의 가장 큰 값")],
                ["x_{\\min}", t("smallest value of X", "X의 가장 작은 값")],
                ["p", t("probability of the largest value", "가장 큰 값의 확률")],
                ["m", "τ-expectile"],
                ["\\tau", t("level in (0, 1)", "0과 1 사이의 값")],
            ]}/>
            <T
                en={<p>
                    For the example with <InlineMath math="\tau = 0.99"/> the bound is{" "}
                    <InlineMath math="0.0101 \cdot 2 / 0.1 = 0.202"/>, and the true gap is 0.130. A good action that occurs
                    in one of a thousand logs needs a <InlineMath math="\tau"/> far closer to 1.
                </p>}
                ko={<p>
                    예제에서 <InlineMath math="\tau = 0.99"/>이면 상한은 <InlineMath math="0.0101 \cdot 2 / 0.1 = 0.202"/>이고 실제 차이는
                    0.130이다. 기록 천 개 가운데 하나에만 나오는 좋은 행동이라면 <InlineMath math="\tau"/>가 1에 훨씬 더 가까워야 한다.
                </p>}
            />

            <h2>{t("In-Sample Q-Learning and Policy Extraction", "In-sample Q-learning과 policy extraction")}</h2>
            <T
                en={<>
                    <p>The action value is an ordinary regression that bootstraps from <InlineMath math="V"/>:</p>
                    <BlockMath math={LOSS_Q}/>
                    <Terms items={[
                        ["Q_\\theta(s, a)", "network for the action value, trained at logged pairs"],
                        ["V_\\psi(s')", "value of the next state; no action has to be chosen there"],
                        ["r, d", "logged reward and termination flag"],
                        ["\\gamma", "discount factor"],
                        ["D", "fixed dataset"],
                    ]}/>
                    <p>
                        Why two networks? The expectile should prefer good <em>actions</em>, not favourable{" "}
                        <em>transitions</em>. If one applied it directly to <InlineMath math="r + \gamma V(s')"/>, an action that
                        pays off once in a hundred tries would count as good. The plain mean in{" "}
                        <InlineMath math="L_Q"/> averages over the randomness of the environment first.
                    </p>
                    <p>
                        So far there is no policy, only the values of an implicit one. To extract it, look for the policy with the
                        largest advantage that stays close to the behaviour policy in KL divergence. The solution is
                        proportional to <InlineMath math="\pi_\beta(a \mid s)\, e^{\beta A(s, a)}"/>, and fitting a network to it
                        is weighted behavior cloning (advantage-weighted regression, Peng et al., 2019):
                    </p>
                    <BlockMath math={LOSS_PI}/>
                    <Terms items={[
                        ["\\pi_\\phi", "policy network"],
                        ["\\bar Q(s, a) - V_\\psi(s)", "advantage A of the logged action"],
                        ["\\beta", <><strong>new term</strong>: inverse temperature. 0 gives behavior cloning, a large value nearly the greedy choice among logged actions</>],
                        ["D", "fixed dataset"],
                    ]}/>
                    <p>The gradient of the policy does not flow into <InlineMath math="Q"/> or <InlineMath math="V"/>, so the values
                        are the same whatever <InlineMath math="\beta"/> is.</p>
                </>}
                ko={<>
                    <p>Action value는 <InlineMath math="V"/>로 bootstrap하는 평범한 회귀로 배운다.</p>
                    <BlockMath math={LOSS_Q}/>
                    <Terms items={[
                        ["Q_\\theta(s, a)", "action value를 내는 신경망. 기록된 쌍에서만 학습한다"],
                        ["V_\\psi(s')", "다음 상태의 value. 거기서 행동을 고를 필요가 없다"],
                        ["r, d", "기록된 보상과 종료 여부"],
                        ["\\gamma", "discount factor"],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>
                        신경망을 둘로 나눈 데는 이유가 있다. Expectile은 좋은 <em>행동</em>을 골라야지 우연히 결과가 좋았던 <em>transition</em>을 골라서는 안
                        된다. <InlineMath math="r + \gamma V(s')"/>에 expectile을 바로 적용하면, 백 번에 한 번 성공하는 행동도 좋은 행동으로
                        친다. <InlineMath math="L_Q"/>의 보통 평균이 환경의 무작위성을 먼저 평균 내 준다.
                    </p>
                    <p>
                        아직 정책은 없고 value만 있다. 정책을 뽑아내려면 behaviour policy와의 KL divergence를 작게 유지하면서 advantage가 가장 큰
                        정책을 찾는다. 답은 <InlineMath math="\pi_\beta(a \mid s)\, e^{\beta A(s, a)}"/>에 비례한다. 여기에 신경망을 맞추는 것이
                        가중치를 준 behavior cloning이다(advantage-weighted regression, Peng et al., 2019).
                    </p>
                    <BlockMath math={LOSS_PI}/>
                    <Terms items={[
                        ["\\pi_\\phi", "정책 신경망"],
                        ["\\bar Q(s, a) - V_\\psi(s)", "기록된 행동의 advantage A"],
                        ["\\beta", <><strong>새로 추가된 항</strong>. temperature의 역수. 0이면 behavior cloning이고, 크면 기록된 행동 중 가장 좋은 것만 고르는 쪽에 가까워진다</>],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>정책의 기울기는 <InlineMath math="Q"/>와 <InlineMath math="V"/>로 흐르지 않는다. 그래서{" "}
                        <InlineMath math="\beta"/>를 바꿔도 value는 그대로다.</p>
                </>}
            />
            <h3>{t("A lucky transition", "운이 좋았던 transition")}</h3>
            <T
                en={<p>
                    The separation of <InlineMath math="Q"/> and <InlineMath math="V"/> can be checked with numbers. In a
                    state, action A ends the episode with reward 1 in 10% of the cases and with 0 otherwise, and action B
                    always gives 0.3. The true values are 0.1 and 0.3. A single network that applies the expectile with{" "}
                    <InlineMath math="\tau = 0.9"/> to the observed rewards would assign to A the value{" "}
                    <InlineMath math="0.9 \cdot 0.1 / (0.9 \cdot 0.1 + 0.1 \cdot 0.9) = 0.5"/> and prefer it to B. In IQL
                    the squared loss for <InlineMath math="Q"/> first gives 0.1 and 0.3. The expectile is then taken over
                    actions only, and its limit is 0.3.
                </p>}
                ko={<p>
                    <InlineMath math="Q"/>와 <InlineMath math="V"/>를 나눈 효과는 숫자로 확인할 수 있다. 한 상태에서 행동 A는 10%의 확률로 보상 1을, 나머지는
                    0을 주고 episode를 끝낸다. 행동 B는 언제나 0.3을 준다. 참값은 0.1과 0.3이다. 신경망 하나로 관측한 보상에 <InlineMath math="\tau = 0.9"/>인
                    expectile을 바로 적용하면 A의 값은 <InlineMath math="0.9 \cdot 0.1 / (0.9 \cdot 0.1 + 0.1 \cdot 0.9) = 0.5"/>가 되어
                    B보다 좋아 보인다. IQL에서는 <InlineMath math="Q"/>의 제곱 손실이 먼저 0.1과 0.3을 구한다. Expectile은 행동에 대해서만 적용되고, 그 극한은
                    0.3이다.
                </p>}
            />
            <h3>{t("Derivation of the policy weights", "정책 가중치의 유도")}</h3>
            <T
                en={<p>
                    Fix a state. The policy extraction problem is to maximize the expected advantage under a bound on the
                    divergence from the behaviour policy:
                </p>}
                ko={<p>
                    상태 하나를 고정하자. Policy extraction은 behaviour policy에서 벗어나는 정도를 제한하고 advantage의 기댓값을 최대로 만드는 문제다.
                </p>}
            />
            <BlockMath math="\max_{\pi}\; \sum_a \pi(a)\, A(a) \quad \text{subject to} \quad \sum_a \pi(a) \log \frac{\pi(a)}{\pi_\beta(a)} \le \epsilon, \quad \sum_a \pi(a) = 1"/>
            <Terms items={[
                ["\\pi(a)", t("probability sought for action a in this state", "이 상태에서 구하려는 행동 a의 확률")],
                ["A(a)", "advantage Q(s, a) − V(s)"],
                ["\\pi_\\beta(a)", t("probability under the behaviour policy", "behaviour policy의 확률")],
                ["\\epsilon", t("allowed KL divergence", "허용하는 KL divergence")],
            ]}/>
            <T
                en={<p>
                    Give the divergence the Lagrange multiplier <InlineMath math="1/\beta"/> and the normalization the
                    multiplier <InlineMath math="\nu"/>. The Lagrangian is{" "}
                    <InlineMath math="\sum_a \pi A - \tfrac{1}{\beta}\big(\sum_a \pi \log \tfrac{\pi}{\pi_\beta} - \epsilon\big) - \nu\,(\sum_a \pi - 1)"/>.
                    It is concave in <InlineMath math="\pi"/>, so a stationary point is the maximum. The derivative with
                    respect to <InlineMath math="\pi(a)"/> is
                </p>}
                ko={<p>
                    Divergence 제약에 Lagrange multiplier <InlineMath math="1/\beta"/>를, 합이 1이라는 제약에 <InlineMath math="\nu"/>를
                    준다. Lagrangian은{" "}
                    <InlineMath math="\sum_a \pi A - \tfrac{1}{\beta}\big(\sum_a \pi \log \tfrac{\pi}{\pi_\beta} - \epsilon\big) - \nu\,(\sum_a \pi - 1)"/>이다.{" "}
                    <InlineMath math="\pi"/>에 대해 concave이므로 미분이 0인 점이 최댓값이다. <InlineMath math="\pi(a)"/>로 미분해 0으로 두면 다음과 같다.
                </p>}
            />
            <BlockMath math="A(a) - \frac{1}{\beta}\Big(\log \frac{\pi(a)}{\pi_\beta(a)} + 1\Big) - \nu = 0 \quad \Longrightarrow \quad \pi^*(a) = \frac{\pi_\beta(a)\, e^{\beta A(a)}}{Z}"/>
            <Terms items={[
                ["\\pi^*", t("solution of the constrained problem", "제약이 있는 문제의 해")],
                ["\\beta", t("inverse of the multiplier of the KL constraint", "KL 제약의 multiplier의 역수")],
                ["\\nu", t("multiplier of the normalization", "합이 1이라는 제약의 multiplier")],
                ["Z", t("constant that makes the probabilities sum to 1; it absorbs ν", "확률의 합을 1로 만드는 상수. ν가 여기에 들어간다")],
                ["A(a), \\pi_\\beta(a)", t("advantage and behaviour probability", "advantage와 behaviour policy의 확률")],
            ]}/>
            <T
                en={<p>
                    An action with <InlineMath math="\pi_\beta(a) = 0"/> keeps probability 0. The behaviour policy is not
                    known as a function, only through samples. Project <InlineMath math="\pi^*"/> onto the network by
                    minimizing <InlineMath math="D_{\mathrm{KL}}(\pi^* \,\Vert\, \pi_\phi)"/>. Only the cross term depends
                    on <InlineMath math="\phi"/>, and the sum over <InlineMath math="\pi^*"/> can be written as an
                    expectation over logged actions:
                </p>}
                ko={<p>
                    <InlineMath math="\pi_\beta(a) = 0"/>인 행동의 확률은 그대로 0이다. Behaviour policy는 함수로 알지 못하고 sample로만 안다.{" "}
                    <InlineMath math="D_{\mathrm{KL}}(\pi^* \,\Vert\, \pi_\phi)"/>를 최소화해 <InlineMath math="\pi^*"/>를 신경망에
                    projection한다. <InlineMath math="\phi"/>에 의존하는 것은 cross entropy 항뿐이고, <InlineMath math="\pi^*"/>에 대한 합은
                    기록된 행동에 대한 기댓값으로 쓸 수 있다.
                </p>}
            />
            <BlockMath math="-\sum_a \pi^*(a) \log \pi_\phi(a) = -\frac{1}{Z}\, \mathbb{E}_{a \sim \pi_\beta}\big[ e^{\beta A(a)} \log \pi_\phi(a) \big]"/>
            <Terms items={[
                ["\\pi_\\phi", t("policy network", "정책 신경망")],
                ["\\pi^*", t("solution of the constrained problem", "제약이 있는 문제의 해")],
                ["Z", t("normalization of this state", "이 상태의 정규화 상수")],
                ["e^{\\beta A(a)}", t("weight of a logged action", "기록된 행동의 가중치")],
                ["\\mathbb{E}_{a \\sim \\pi_\\beta}", t("average over logged actions", "기록된 행동에 대한 평균")],
            ]}/>
            <T
                en={<>
                    <p>
                        The loss <InlineMath math="L_\pi"/> omits <InlineMath math="1/Z(s)"/>. In each state the minimizer is
                        unchanged, because <InlineMath math="Z"/> does not depend on the action. The relative importance of the
                        states does change, which matters when the network cannot fit all of them.
                    </p>
                    <p>
                        In the example with the values 0, 1, 2 and <InlineMath math="V = 1.222"/>, the advantages are −1.222,
                        −0.222 and 0.778. For <InlineMath math="\beta = 3"/> the weights are 0.026, 0.513 and 10.3. Multiplied
                        by the probabilities 0.5, 0.4, 0.1 and normalized, they give the policy 0.010, 0.164, 0.825 with mean
                        value 1.82, against 0.6 for the behaviour policy. For <InlineMath math="\beta = 1"/> the policy is
                        0.215, 0.467, 0.318 with mean 1.10.
                    </p>
                </>}
                ko={<>
                    <p>
                        손실 <InlineMath math="L_\pi"/>에는 <InlineMath math="1/Z(s)"/>가 빠져 있다. <InlineMath math="Z"/>는 행동과 무관하므로
                        상태마다 구한 최적해는 같다. 다만 상태들 사이의 상대적인 비중은 달라지고, 신경망이 모든 상태에 맞출 수 없을 때는 이 차이가 결과에 영향을 준다.
                    </p>
                    <p>
                        값이 0, 1, 2이고 <InlineMath math="V = 1.222"/>인 예제에서 advantage는 −1.222, −0.222, 0.778이다.{" "}
                        <InlineMath math="\beta = 3"/>이면 가중치는 0.026, 0.513, 10.3이다. 확률 0.5, 0.4, 0.1을 곱해 정규화하면 정책은 0.010, 0.164,
                        0.825가 되고 value의 평균은 1.82다. Behaviour policy의 평균은 0.6이다. <InlineMath math="\beta = 1"/>이면 정책은 0.215,
                        0.467, 0.318이고 평균은 1.10이다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Can stitch.</strong> The bootstrap carries the value of the good ending of one trajectory back into
                        the beginning of another. Methods that copy whole trajectories cannot do this.</li>
                    <li><strong>In the limit <InlineMath math="\tau \to 1"/></strong> and with exact tabular expectations, the
                        values approach the optimal ones among policies that use only logged actions. In practice a value close to
                        1 is unstable. The few largest samples decide, and errors of the networks count as large samples.</li>
                    <li><strong>Limited to the data.</strong> An action that was never logged receives no weight. If the good action is missing,
                        IQL cannot invent it.</li>
                    <li><strong>Cost</strong>: three small regressions per step. The policy does not influence the values and could
                        be trained afterwards.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Stitching이 된다.</strong> 한 trajectory의 좋은 결말이 bootstrap을 타고 다른 trajectory의 앞부분까지 전해진다.
                        Trajectory를 통째로 흉내 내는 방법은 이렇게 하지 못한다.</li>
                    <li><strong><InlineMath math="\tau \to 1"/>인 극한에서</strong>, tabular이고 기댓값이 정확하면 기록된 행동만 쓰는 정책 가운데
                        최적인 정책의 value로 다가간다. 실제로 1에 가까운 값을 쓰면 불안정하다. 가장 큰 sample 몇 개가 답을 정하는데,
                        신경망의 오차도 큰 sample로 취급되기 때문이다.</li>
                    <li><strong>데이터를 벗어나지 못한다.</strong> 한 번도 기록되지 않은 행동은 가중치를 받지 못한다. 좋은 행동이 데이터에 없으면 IQL도
                        만들어 내지 못한다.</li>
                    <li><strong>비용</strong>은 스텝마다 작은 회귀 세 번이다. 정책은 value에 영향을 주지 않으므로 나중에 따로 학습해도
                        된다.</li>
                </ul>}
            />
            <h3>{t("Choosing τ and β", "τ와 β의 선택")}</h3>
            <T
                en={<>
                    <p>
                        Both parameters trade improvement against reliability. The expectile <InlineMath math="\tau"/> decides
                        how far the values move away from those of <InlineMath math="\pi_\beta"/>, and{" "}
                        <InlineMath math="\beta"/> how strongly the policy follows them. Kostrikov et al. use{" "}
                        <InlineMath math="\tau = 0.7"/>, <InlineMath math="\beta = 3"/> for the locomotion data sets of D4RL and{" "}
                        <InlineMath math="\tau = 0.9"/>, <InlineMath math="\beta = 10"/> for the AntMaze tasks, where success
                        requires stitching. Near-optimal data need little improvement, and a moderate <InlineMath math="\tau"/>{" "}
                        is then enough.
                    </p>
                    <p>
                        The scale of the rewards belongs to the choice of <InlineMath math="\beta"/>, since only the product{" "}
                        <InlineMath math="\beta A"/> matters. The cap of 100 becomes active when{" "}
                        <InlineMath math="A > \ln(100)/\beta"/>, that is 1.54 for <InlineMath math="\beta = 3"/> and 0.46 for{" "}
                        <InlineMath math="\beta = 10"/>. If many samples reach the cap, their weights are equal and the policy
                        no longer distinguishes good from very good actions. The authors divide the locomotion rewards by the
                        difference between the best and the worst return in the data set. The values of an offline run should be
                        compared with the best return that the data can contain. A larger value of the start state, as in the
                        demo at <InlineMath math="\tau = 0.99"/>, is a sign of extrapolation by the network.
                    </p>
                </>}
                ko={<>
                    <p>
                        두 파라미터 모두 개선의 폭과 안정성 사이의 선택이다. <InlineMath math="\tau"/>는 value가 <InlineMath math="\pi_\beta"/>의 value에서
                        얼마나 멀어질지를 정하고, <InlineMath math="\beta"/>는 정책이 그 value를 얼마나 강하게 따를지를 정한다. Kostrikov et al.은 D4RL의
                        locomotion 데이터에 <InlineMath math="\tau = 0.7"/>, <InlineMath math="\beta = 3"/>을 쓰고, stitching을 해야 성공하는
                        AntMaze에는 <InlineMath math="\tau = 0.9"/>, <InlineMath math="\beta = 10"/>을 쓴다. 최적에 가까운 데이터는 개선할 여지가
                        적으므로 <InlineMath math="\tau"/>가 크지 않아도 된다.
                    </p>
                    <p>
                        결과에 영향을 주는 것은 곱 <InlineMath math="\beta A"/>이므로 <InlineMath math="\beta"/>를 고를 때는 보상의 크기도 함께 봐야 한다. 상한
                        100은 <InlineMath math="A > \ln(100)/\beta"/>일 때, 즉 <InlineMath math="\beta = 3"/>이면 1.54,{" "}
                        <InlineMath math="\beta = 10"/>이면 0.46을 넘을 때 작동한다. 많은 sample이 상한에 걸리면 가중치가 모두 같아져서 정책이 좋은 행동과 아주 좋은 행동을
                        구별하지 못한다. 저자들은 locomotion의 보상을 데이터 안의 최고 return과 최저 return의 차이로 나눈다. Offline으로 배운 value는 데이터로 얻을 수 있는 최대
                        return과 비교해 봐야 한다. 데모에서 <InlineMath math="\tau = 0.99"/>일 때처럼 출발 상태의 value가 그보다 크면 신경망이 extrapolation을
                        하고 있다는 표시다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Three networks learn side by side from the same minibatch. The paper uses the smaller of two Q-networks and, for
                    continuous actions, a Gaussian policy. The version here has one Q-network and a softmax policy over four moves.
                </p>}
                ko={<p>
                    세 신경망이 같은 minibatch로 나란히 배운다. 원 논문은 Q 신경망 두 개 중 작은 값을 쓰고, 행동이 연속이면 Gaussian 정책을
                    쓴다. 여기서는 Q 신경망 하나와 네 방향에 대한 softmax 정책을 쓴다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Read the target network at the logged action. No maximum and no other action appears anywhere below.</li>
                    <li>Weight the squared error by the sign of the difference. Swapping the two weights is an easy mistake. It gives
                        the value of the worst logged action.</li>
                    <li>Bootstrap from <InlineMath math="V"/>, except at a true termination.</li>
                    <li>Turn the advantage into a weight. The cap of 100 keeps single samples from dominating the
                        minibatch.</li>
                    <li>Weighted maximum likelihood. The weight is a constant for the gradient.</li>
                </ol>}
                ko={<ol>
                    <li>Target network를 기록된 행동에서 읽는다. 아래 어디에도 최댓값이나 다른 행동은 나오지 않는다.</li>
                    <li>차이의 부호에 따라 제곱 오차에 다른 가중치를 준다. 두 가중치를 서로 바꿔 쓰기 쉬운데, 그러면 기록된 행동 중 가장 나쁜
                        것의 value가 나온다.</li>
                    <li><InlineMath math="V"/>로 bootstrap한다. 정말로 종료된 상태에서는 하지 않는다.</li>
                    <li>Advantage를 가중치로 바꾼다. 100을 넘지 않게 해서 sample 하나가 minibatch를 좌우하지 못하게 한다.</li>
                    <li>가중치를 준 maximum likelihood다. 기울기를 구할 때 가중치는 상수로 둔다.</li>
                </ol>}
            />

            <Proof title={t("Expectiles approach the maximum", "Expectile이 최댓값으로 수렴하는 이유")}>
                <T
                    en={<>
                        <p>
                            Let <InlineMath math="X"/> be a bounded random variable with largest value{" "}
                            <InlineMath math="x^*"/> (its essential supremum), and <InlineMath math="m_\tau"/> its{" "}
                            <InlineMath math="\tau"/>-expectile. In IQL, <InlineMath math="X"/> is{" "}
                            <InlineMath math="Q(s, a)"/> with <InlineMath math="a"/> drawn from the behaviour policy.
                        </p>
                        <p><strong>Step 1.</strong> The loss is convex and differentiable in <InlineMath math="m"/>. Setting the
                            derivative to zero gives</p>
                        <BlockMath math={FOC}/>
                        <Terms items={[
                            ["X", "bounded random variable"],
                            ["m_\\tau", "expectile for the level τ"],
                            ["(\\cdot)_+", "positive part, max(·, 0)"],
                            ["\\tau", "level in (0, 1)"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> <InlineMath math="m_\tau \le x^*"/>. If it were larger, the left side would be 0
                            and the right side positive.
                        </p>
                        <p>
                            <strong>Step 3.</strong> <InlineMath math="m_\tau"/> does not decrease with{" "}
                            <InlineMath math="\tau"/>. The ratio{" "}
                            <InlineMath math="\mathbb{E}[(m - X)_+] / \mathbb{E}[(X - m)_+]"/> increases in{" "}
                            <InlineMath math="m"/>, and by Step 1 it equals <InlineMath math="\tau / (1 - \tau)"/>.
                        </p>
                        <p>
                            <strong>Step 4.</strong> As <InlineMath math="\tau \to 1"/> the right side of Step 1 goes to 0, because{" "}
                            <InlineMath math="X"/> is bounded. Then <InlineMath math="\mathbb{E}[(X - m_\tau)_+] \to 0"/>. For any{" "}
                            <InlineMath math="m < x^*"/> this expectation is a positive number, so the limit of{" "}
                            <InlineMath math="m_\tau"/> cannot stay below <InlineMath math="x^*"/>. Hence{" "}
                            <InlineMath math="m_\tau \to x^*"/>. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="X"/>를 유계인 확률변수, <InlineMath math="x^*"/>를 그 최댓값(essential supremum),{" "}
                            <InlineMath math="m_\tau"/>를 <InlineMath math="\tau"/>-expectile이라고 하자. IQL에서 <InlineMath math="X"/>는
                            behaviour policy로 뽑은 <InlineMath math="a"/>의 <InlineMath math="Q(s, a)"/>다.
                        </p>
                        <p><strong>1단계.</strong> 손실은 <InlineMath math="m"/>에 대해 convex이고 미분 가능하다. 미분해서 0으로 두면 다음 식이
                            나온다.</p>
                        <BlockMath math={FOC}/>
                        <Terms items={[
                            ["X", "유계인 확률변수"],
                            ["m_\\tau", "τ에 대한 expectile"],
                            ["(\\cdot)_+", "양수 부분. max(·, 0)"],
                            ["\\tau", "0과 1 사이의 값"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="m_\tau \le x^*"/>이다. 더 크다면 좌변은 0인데 우변은 양수가 되어
                            모순이다.
                        </p>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="\tau"/>가 커질 때 <InlineMath math="m_\tau"/>는 줄지 않는다.{" "}
                            <InlineMath math="\mathbb{E}[(m - X)_+] / \mathbb{E}[(X - m)_+]"/>는 <InlineMath math="m"/>에 대해 증가하고, 1단계에
                            따라 이 비가 <InlineMath math="\tau / (1 - \tau)"/>와 같기 때문이다.
                        </p>
                        <p>
                            <strong>4단계.</strong> <InlineMath math="X"/>가 유계이므로 <InlineMath math="\tau \to 1"/>이면 1단계 식의 우변이
                            0으로 간다. 따라서 <InlineMath math="\mathbb{E}[(X - m_\tau)_+] \to 0"/>이다. <InlineMath math="m < x^*"/>인 어떤{" "}
                            <InlineMath math="m"/>에서도 이 기댓값은 양수이므로 <InlineMath math="m_\tau"/>의 극한은{" "}
                            <InlineMath math="x^*"/>보다 작을 수 없다. 그러므로 <InlineMath math="m_\tau \to x^*"/>이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <Proof title={t("Limit of the values for τ → 1", "τ → 1에서 value의 극한")}>
                <T
                    en={<>
                        <p>
                            Consider finitely many states and actions, exact expectations and <InlineMath math="\gamma < 1"/>.
                            Let <InlineMath math="\bar p"/> be the smallest nonzero probability of a logged action and{" "}
                            <InlineMath math="\rho"/> a bound on the range of the action values within a state.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Define <InlineMath math="(\mathcal{T}_\tau V)(s)"/> as the{" "}
                            <InlineMath math="\tau"/>-expectile, over <InlineMath math="a \sim \pi_\beta(\cdot \mid s)"/>, of{" "}
                            <InlineMath math="\mathbb{E}[r + \gamma V(s')]"/>. An expectile does not decrease when all values
                            increase, and it increases by <InlineMath math="c"/> when <InlineMath math="c"/> is added to all of
                            them. Hence changing the values by at most <InlineMath math="\Delta"/> changes the expectile by at
                            most <InlineMath math="\Delta"/>, and <InlineMath math="\mathcal{T}_\tau"/> is a contraction with
                            factor <InlineMath math="\gamma"/>. It has a unique fixed point <InlineMath math="V_\tau"/>, the
                            solution of the two losses of IQL.
                        </p>
                        <p>
                            <strong>Step 2.</strong> Let <InlineMath math="\mathcal{T}_1"/> take the maximum over logged actions
                            instead. Its fixed point is{" "}
                            <InlineMath math="V^*_D(s) = \max_{a : \pi_\beta(a \mid s) > 0} Q^*_D(s, a)"/>. By the bound on the
                            distance to the maximum,{" "}
                            <InlineMath math="\lVert \mathcal{T}_\tau V^*_D - \mathcal{T}_1 V^*_D \rVert_\infty \le \tfrac{1-\tau}{\tau} \cdot \tfrac{\rho}{\bar p}"/>.
                        </p>
                        <p>
                            <strong>Step 3.</strong> Insert <InlineMath math="\mathcal{T}_\tau V^*_D"/> between the two fixed
                            points:
                        </p>
                    </>}
                    ko={<>
                        <p>
                            상태와 행동이 유한하고 기댓값이 정확하며 <InlineMath math="\gamma < 1"/>이라고 하자. <InlineMath math="\bar p"/>는 기록된 행동의
                            확률 가운데 가장 작은 값이고, <InlineMath math="\rho"/>는 한 상태 안에서 action value가 퍼진 범위의 상한이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="a \sim \pi_\beta(\cdot \mid s)"/>에 대한{" "}
                            <InlineMath math="\mathbb{E}[r + \gamma V(s')]"/>의 <InlineMath math="\tau"/>-expectile을{" "}
                            <InlineMath math="(\mathcal{T}_\tau V)(s)"/>라고 정의한다. 모든 값이 커지면 expectile은 줄지 않고, 모든 값에{" "}
                            <InlineMath math="c"/>를 더하면 expectile도 <InlineMath math="c"/>만큼 커진다. 따라서 값들이{" "}
                            <InlineMath math="\Delta"/> 이하로 변하면 expectile의 변화도 <InlineMath math="\Delta"/> 이하이고,{" "}
                            <InlineMath math="\mathcal{T}_\tau"/>는 비율이 <InlineMath math="\gamma"/>인 contraction이다. 하나뿐인 fixed
                            point <InlineMath math="V_\tau"/>가 IQL의 두 손실을 푼 해다.
                        </p>
                        <p>
                            <strong>2단계.</strong> 기록된 행동에 대한 최댓값을 쓰는 operator를 <InlineMath math="\mathcal{T}_1"/>이라고 하자. 그 fixed
                            point는 <InlineMath math="V^*_D(s) = \max_{a : \pi_\beta(a \mid s) > 0} Q^*_D(s, a)"/>다. 최댓값까지의 거리에
                            대한 상한에 따라{" "}
                            <InlineMath math="\lVert \mathcal{T}_\tau V^*_D - \mathcal{T}_1 V^*_D \rVert_\infty \le \tfrac{1-\tau}{\tau} \cdot \tfrac{\rho}{\bar p}"/>다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 두 fixed point 사이에 <InlineMath math="\mathcal{T}_\tau V^*_D"/>를 넣는다.
                        </p>
                    </>}
                />
                <BlockMath math="\begin{gathered} \lVert V_\tau - V^*_D \rVert_\infty \le \lVert \mathcal{T}_\tau V_\tau - \mathcal{T}_\tau V^*_D \rVert_\infty + \lVert \mathcal{T}_\tau V^*_D - \mathcal{T}_1 V^*_D \rVert_\infty \\[4pt] \le \gamma \lVert V_\tau - V^*_D \rVert_\infty + \frac{1-\tau}{\tau} \cdot \frac{\rho}{\bar p} \end{gathered}"/>
                <Terms items={[
                    ["V_\\tau", t("fixed point for the level τ", "τ에 대한 fixed point")],
                    ["V^*_D", t("optimal value with logged actions", "기록된 행동만 쓸 때의 optimal value")],
                    ["\\mathcal{T}_\\tau, \\mathcal{T}_1", t("operators with the expectile and with the maximum", "expectile을 쓰는 operator와 최댓값을 쓰는 operator")],
                    ["\\rho", t("largest range of the action values in one state", "한 상태 안에서 action value가 퍼진 최대 범위")],
                    ["\\bar p", t("smallest nonzero probability of an action", "0이 아닌 행동 확률의 최솟값")],
                    ["\\gamma", "discount factor"],
                ]}/>
                <T
                    en={<p>
                        Solving for the norm gives{" "}
                        <InlineMath math="\lVert V_\tau - V^*_D \rVert_\infty \le \frac{1 - \tau}{\tau} \cdot \frac{\rho}{\bar p\,(1 - \gamma)}"/>,
                        which tends to 0 as <InlineMath math="\tau \to 1"/>. The limit itself is Theorem 3 of Kostrikov et
                        al. The argument uses exact expectations. With function approximation the contraction in Step 1 is
                        lost, and the statement no longer follows. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        Norm에 대해 풀면{" "}
                        <InlineMath math="\lVert V_\tau - V^*_D \rVert_\infty \le \frac{1 - \tau}{\tau} \cdot \frac{\rho}{\bar p\,(1 - \gamma)}"/>이고,{" "}
                        <InlineMath math="\tau \to 1"/>이면 0으로 간다. 극한에 대한 결과는 Kostrikov et al.의 정리 3이다. 이 논증에는 정확한 기댓값이 필요하다.
                        Function approximation을 쓰면 1단계의 contraction이 깨지므로 같은 결론을 내릴 수 없다. <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The log contains three kinds of walks. A quarter take the long way from S around the right side to G in
                        19 moves. Half go from S up to the crossing and turn right into the dead end X. A quarter come from the
                        far left, turn up at the crossing, and reach G. One move in ten is random. The short way from S to
                        G takes 13 moves, and no log contains it.
                    </p>
                    <p>
                        With <code>tau</code> at 0.9 the policy combines the second and third kind and walks the short way. At 0.5
                        the crossing is worth the average of its visitors, most of whom fail, and the policy settles on the long way.
                        Set <code>beta</code> to 0 for behavior cloning, which nearly always follows the majority into the dead end.
                        At 0.99 the value of the start ends above the dashed line, the best return that the log allows.
                    </p>
                </>}
                ko={<>
                    <p>
                        기록에는 세 종류의 걸음이 있다. 4분의 1은 S에서 오른쪽으로 크게 돌아 19번 만에 G에 닿는다. 절반은 S에서 교차로까지
                        올라간 뒤 오른쪽으로 꺾어 막다른 곳 X에서 끝난다. 나머지 4분의 1은 왼쪽 끝에서 와서 교차로에서 위로 꺾어 G에 닿는다. 열
                        번에 한 번은 무작위로 움직인다. S에서 G까지 가장 짧은 길은 13번이면 되는데, 이 길을 간 기록은 없다.
                    </p>
                    <p>
                        <code>tau</code>가 0.9이면 정책은 두 번째와 세 번째 종류를 이어 붙여 짧은 길로 간다. 0.5이면 교차로의 value가 그곳을
                        지나간 걸음들의 평균이 된다. 대부분 실패한 걸음이므로 정책은 결국 먼 길을 택한다. <code>beta</code>를 0으로 두면
                        behavior cloning이 되고, 거의 언제나 다수를 따라 막다른 곳으로 들어간다. <code>tau</code>를 0.99로 올리면 출발 상태의
                        value가 점선보다 높아진다. 점선은 이 기록으로 얻을 수 있는 최대 return이다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="iql" fps={10}
                label={t("Finding a route that no log contains", "기록에 없는 길 찾기")}
                xLabel={{en: "gradient steps", ko: "gradient step"}}
                controls={[
                    {name: "tau", values: [0.5, 0.7, 0.9, 0.99]},
                    {name: "beta", values: [0, 3, 30]},
                    {name: "noise", values: [0, 0.1, 0.3]},
                ]}
                charts={[
                    {
                        title: {en: "Learned state values", ko: "학습한 state value"}, yRange: [0, 0.8],
                        series: [
                            {metric: "v_start", label: {en: "start S", ko: "출발점 S"}},
                            {metric: "v_crossing", label: {en: "crossing", ko: "교차로"}},
                        ],
                        marks: [{y: 0.9 ** 12, label: {en: "best possible at S", ko: "S에서 가능한 최대"}}],
                    },
                    {
                        title: {en: "Return of the greedy policy", ko: "greedy 정책의 return"}, yRange: [0, 0.35],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                        marks: [
                            {y: 0.9 ** 12, label: {en: "13 moves", ko: "13번 이동"}},
                            {y: 0.9 ** 18, label: {en: "19 moves", ko: "19번 이동"}},
                        ],
                    },
                ]}
                scene={(props) => <CrossingValueScene {...props}/>}
            />

            <h2>Implementation</h2>
            <Source section="offline" slug="iql" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    I. Kostrikov, A. Nair, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/2110.06169" target="_blank" rel="noopener noreferrer">
                        <em>Offline Reinforcement Learning with Implicit Q-Learning</em></a>, ICLR 2022.
                </li>
                <li>
                    X. B. Peng, A. Kumar, G. Zhang, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/1910.00177" target="_blank" rel="noopener noreferrer">
                        <em>Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning</em></a>, 2019.
                </li>
                <li>
                    W. K. Newey, J. L. Powell,{" "}
                    <a href="https://doi.org/10.2307/1911031" target="_blank" rel="noopener noreferrer">
                        <em>Asymmetric Least Squares Estimation and Testing</em></a>, Econometrica 55(4), 1987.
                </li>
            </ul>
        </>
    )
}

export default IqlPage
