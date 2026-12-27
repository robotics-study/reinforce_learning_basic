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
                        For <InlineMath math="\tau = 0.9"/>, a sample above <InlineMath math="V"/> pulls nine times as hard as one
                        below. The solution moves toward the largest sample. Take a state where a share{" "}
                        <InlineMath math="p"/> of the logs chooses an action worth <InlineMath math="q"/> and the rest an action
                        worth 0. Balancing the two pulls gives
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
                        policy의 value이고, 최댓값은 데이터로 얻을 수 있는 가장 좋은 정책의 value다. expectile은 이 둘 사이의 값이다.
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
                        Why two networks? The expectile should prefer good <em>actions</em>, not lucky{" "}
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
                    <p>action value는 <InlineMath math="V"/>로 bootstrap하는 평범한 회귀로 배운다.</p>
                    <BlockMath math={LOSS_Q}/>
                    <Terms items={[
                        ["Q_\\theta(s, a)", "action value를 내는 신경망. 기록된 쌍에서만 학습한다"],
                        ["V_\\psi(s')", "다음 상태의 value. 거기서 행동을 고를 필요가 없다"],
                        ["r, d", "기록된 보상과 종료 여부"],
                        ["\\gamma", "discount factor"],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>
                        신경망을 둘로 나눈 데는 이유가 있다. expectile은 좋은 <em>행동</em>을 골라야지 운 좋은 <em>transition</em>을 골라서는 안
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
                    <li><strong>stitching이 된다.</strong> 한 trajectory의 좋은 결말이 bootstrap을 타고 다른 trajectory의 앞부분까지 전해진다.
                        trajectory를 통째로 흉내 내는 방법은 이렇게 하지 못한다.</li>
                    <li><strong><InlineMath math="\tau \to 1"/>인 극한에서</strong>, tabular이고 기댓값이 정확하면 기록된 행동만 쓰는 정책 가운데
                        최적인 정책의 value로 다가간다. 실제로 1에 가까운 값을 쓰면 불안정하다. 가장 큰 sample 몇 개가 답을 정하는데,
                        신경망의 오차도 큰 sample로 취급되기 때문이다.</li>
                    <li><strong>데이터를 벗어나지 못한다.</strong> 한 번도 기록되지 않은 행동은 가중치를 받지 못한다. 좋은 행동이 데이터에 없으면 IQL도
                        만들어 내지 못한다.</li>
                    <li><strong>비용</strong>은 스텝마다 작은 회귀 세 번이다. 정책은 value에 영향을 주지 않으므로 나중에 따로 학습해도
                        된다.</li>
                </ul>}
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
                    <li>target network를 기록된 행동에서 읽는다. 아래 어디에도 최댓값이나 다른 행동은 나오지 않는다.</li>
                    <li>차이의 부호에 따라 제곱 오차에 다른 가중치를 준다. 두 가중치를 서로 바꿔 쓰기 쉬운데, 그러면 기록된 행동 중 가장 나쁜
                        것의 value가 나온다.</li>
                    <li><InlineMath math="V"/>로 bootstrap한다. 정말로 종료된 상태에서는 하지 않는다.</li>
                    <li>advantage를 가중치로 바꾼다. 100을 넘지 않게 해서 sample 하나가 minibatch를 좌우하지 못하게 한다.</li>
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
                        title: {en: "Return of the greedy walk", ko: "greedy 정책의 return"}, yRange: [0, 0.35],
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
