import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {LoggedTrajectoriesScene} from "../../components/lab/scenes_offline";
import python from "../../../../python/rl/offline/cql.py?raw";
import typescript from "../../libs/rl/algorithms/offline/cql.ts?raw";

const PSEUDOCODE = `D = fixed dataset;  theta = random weights;  theta_target = theta
for each gradient step:
    sample a minibatch (s, a, r, s', terminated) from D                       # 1
    pi(. | s') = softmax(Q(s'; theta_target) / T)
    y = r + gamma * (1 - terminated) * sum_a' pi(a' | s') Q(s', a'; theta_target)  # 2
    bellman = mean of (Q(s, a; theta) - y)^2 / 2
    regularizer = mean of T * logsumexp(Q(s; theta) / T) - Q(s, a; theta)             # 3
    one Adam step on bellman + alpha * regularizer                                    # 4
    theta_target = (1 - tau) * theta_target + tau * theta
drive with argmax Q(s; theta)                                                 # 5`

const TARGET = String.raw`y = r + \gamma\,(1 - d) \sum_{a'} \pi(a' \mid s')\, \bar Q(s', a'), \qquad \pi(a \mid s) = \frac{e^{\bar Q(s,a)/T}}{\sum_b e^{\bar Q(s,b)/T}}`
const FAMILY = String.raw`\begin{gathered} \min_Q\; \alpha\, \mathbb{E}_{s \sim D}\Big[\max_\mu \Big( \sum_a \mu(a \mid s)\, Q(s,a) + T\, \mathcal{H}(\mu(\cdot \mid s)) \Big) - \sum_a \hat\pi_\beta(a \mid s)\, Q(s,a)\Big] \\[4pt] +\; \tfrac12\, \mathbb{E}_{(s,a,r,s',d) \sim D}\big[(Q(s,a) - y)^2\big] \end{gathered}`
const CQLH = String.raw`L(\theta) = \alpha\, \mathbb{E}_{(s,a) \sim D}\Big[\,T \log \sum_{b} e^{Q(s,b;\theta)/T} - Q(s,a;\theta)\Big] + \tfrac12\, \mathbb{E}_{D}\big[(Q(s,a;\theta) - y)^2\big]`

const CqlPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A robot fleet leaves behind months of logs, and new experiments are expensive or unsafe. Offline RL asks for the
                    best policy that a fixed dataset supports, without a single new step in the environment. Q-learning is
                    off-policy, so it can in principle be applied here. In practice its values can grow without bound and the policy runs into the wall. This page explains where the error comes from and how Conservative Q-Learning (CQL; Kumar et
                    al., 2020) adds one term to the loss that lowers the Q-values.
                </p>}
                ko={<p>
                    로봇을 여러 대 굴리면 몇 달 치 기록이 쌓인다. 반면 새로 실험하는 것은 비싸거나 위험하다. Offline RL은 환경과 한
                    번도 더 상호작용하지 않고, 고정된 데이터로 얻을 수 있는 가장 좋은 정책을 찾는 문제다. Q-learning은 off-policy이니
                    그대로 쓰면 될 것 같다. 하지만 실제로 돌려 보면 Q-value가 끝없이 커지고 정책은 벽으로 돌진하곤 한다. 이 페이지에서는 그
                    오차가 어디서 생기는지 설명하고, Conservative Q-Learning(CQL, Kumar et al., 2020)이 손실에 항 하나를 더해 Q-value를 낮추는 방법을 다룬다.
                </p>}
            />

            <h2>{t("Extrapolation Error on Unseen Actions", "데이터에 없는 행동의 extrapolation error")}</h2>
            <T
                en={<>
                    <p>
                        Write the target of Q-learning with a policy that prefers large values. As the temperature{" "}
                        <InlineMath math="T"/> goes to 0, the average becomes the maximum:
                    </p>
                    <BlockMath math={TARGET}/>
                    <Terms items={[
                        ["y", "regression target for Q(s, a), treated as a constant"],
                        ["(s, a, r, s', d)", "logged transition; d is 1 if the episode terminated at s'"],
                        ["\\bar Q", "target network, a slowly moving copy of Q"],
                        ["\\pi", "policy defined by the current values"],
                        ["T", "temperature of the softmax"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The pair <InlineMath math="(s, a)"/> comes from the data, but <InlineMath math="a'"/> ranges over all
                        actions. If the log never contains <InlineMath math="a'"/> in <InlineMath math="s'"/>, no regression
                        target has ever corrected <InlineMath math="Q(s', a')"/>. Its value is whatever the network
                        extrapolates. Some of these estimates are too high, and the policy prefers exactly those. The error enters
                        the target, raises <InlineMath math="Q(s, a)"/>, and moves on to earlier states.
                    </p>
                    <p>
                        An online agent has the same errors, but it tries the overestimated action, receives a lower return, and corrects the value. A fixed dataset never gives this feedback. The effect is called extrapolation error (Fujimoto et al.,
                        2019) and concerns <em>out-of-distribution</em> actions. The states in the loss are not the problem here,
                        since training evaluates only states that occur in the log.
                    </p>
                </>}
                ko={<>
                    <p>
                        Q-learning의 target을 값이 큰 행동을 선호하는 정책으로 쓴다. Temperature <InlineMath math="T"/>가 0으로 가면
                        평균은 최댓값이 된다.
                    </p>
                    <BlockMath math={TARGET}/>
                    <Terms items={[
                        ["y", "Q(s, a)의 회귀 target. 미분할 때는 상수로 본다"],
                        ["(s, a, r, s', d)", "기록된 transition. s'에서 episode가 종료됐으면 d가 1이다"],
                        ["\\bar Q", "target network. Q를 천천히 따라오는 사본"],
                        ["\\pi", "현재 Q-value로 정한 정책"],
                        ["T", "softmax의 temperature"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="(s, a)"/>는 데이터에서 나오지만 <InlineMath math="a'"/>은 모든 행동을 훑는다. 기록에{" "}
                        <InlineMath math="s'"/>에서 <InlineMath math="a'"/>을 한 적이 없다면 <InlineMath math="Q(s', a')"/>를 바로잡아 준
                        target도 없었다. 그 값은 신경망이 짐작으로 내놓은 것이다. 짐작 가운데 일부는 너무 높고, 정책은 하필 그런 행동을
                        고른다. 이 오차가 target에 들어가 <InlineMath math="Q(s, a)"/>를 올리고, 다시 그 앞의 상태로 번진다.
                    </p>
                    <p>
                        Online agent에게도 같은 오차가 있다. 하지만 높게 잘못 평가한 행동을 직접 해 보고, 기대에 못 미치면 값을 고친다.
                        고정된 데이터에서는 이런 답을 얻을 수 없다. 이 현상을 extrapolation error라고 하고(Fujimoto et al., 2019), 문제가 되는
                        행동을 <em>out-of-distribution</em> action이라고 한다. 학습할 때 계산하는 상태는 모두 기록에 있는 상태라서, 여기서
                        문제가 되는 것은 상태가 아니라 행동이다.
                    </p>
                </>}
            />
            <T
                en={<p>
                    <strong>Size of the error.</strong> Assume that all ten actions in every state are worth 0 and that the
                    network returns independent errors with standard deviation 0.1. The largest of ten such values has mean
                    0.154. With <InlineMath math="\gamma = 0.97"/> each backup adds{" "}
                    <InlineMath math="0.97 \cdot 0.154 = 0.149"/> to the target and passes on the bias it has received,{" "}
                    <InlineMath math="b_{k+1} = 0.97\, b_k + 0.149"/>, whose limit is{" "}
                    <InlineMath math="0.149 / 0.03 = 4.98"/>. An error of 0.1 has become a bias of 5. If the errors grow in
                    proportion to the values, with standard deviation <InlineMath math="\kappa \lvert Q \rvert"/>, each
                    backup multiplies the values by <InlineMath math="0.97\,(1 + 1.54\,\kappa)"/>. For{" "}
                    <InlineMath math="\kappa > 0.02"/> the factor exceeds 1 and there is no limit at all. In online learning
                    the overestimated action is tried and corrected, which interrupts this recursion.
                </p>}
                ko={<p>
                    <strong>오차의 크기.</strong> 모든 상태에서 행동 열 개의 참값이 0이고, 신경망의 출력에는 표준편차 0.1인 독립 오차가 있다고 하자. 이런 값 열 개 가운데 최댓값의
                    평균은 0.154다. <InlineMath math="\gamma = 0.97"/>이면 backup할 때마다 target에{" "}
                    <InlineMath math="0.97 \cdot 0.154 = 0.149"/>가 더해지고, 앞에서 받은 편향도 함께 전달된다. 즉{" "}
                    <InlineMath math="b_{k+1} = 0.97\, b_k + 0.149"/>이고 극한은 <InlineMath math="0.149 / 0.03 = 4.98"/>이다. 0.1의
                    오차가 5의 편향이 된 것이다. 오차가 value에 비례해 표준편차 <InlineMath math="\kappa \lvert Q \rvert"/>로 커진다면 backup마다 value에{" "}
                    <InlineMath math="0.97\,(1 + 1.54\,\kappa)"/>가 곱해진다. <InlineMath math="\kappa > 0.02"/>이면 이 수가 1보다 커서
                    극한조차 없다. Online 학습에서는 지나치게 높게 평가된 행동을 직접 해 보고 고치므로 이 되풀이가 끊어진다.
                </p>}
            />

            <h2>{t("The Conservative Objective", "Conservative objective")}</h2>
            <T
                en={<>
                    <p>
                        CQL adds a term that lowers the values of actions chosen by a distribution <InlineMath math="\mu"/> and
                        raises those of the logged actions. The distribution <InlineMath math="\mu"/> looks for overestimated actions, and
                        an entropy bonus keeps it spread out:
                    </p>
                    <BlockMath math={FAMILY}/>
                    <Terms items={[
                        ["\\alpha", <><strong>new term</strong>: weight of the conservative part; 0 gives back plain Q-learning</>],
                        ["\\mu", <><strong>new term</strong>: distribution that searches for actions with a high value</>],
                        ["\\hat\\pi_\\beta", "behaviour policy as it appears in the data"],
                        ["\\mathcal{H}(\\mu)", "entropy of that distribution"],
                        ["T", "temperature, the weight of the entropy"],
                        ["y", "target from the previous section"],
                        ["D", "fixed dataset of transitions (s, a, r, s', d)"],
                    ]}/>
                    <p>
                        The inner maximum has a closed form. It is reached at <InlineMath math="\mu = \mathrm{softmax}(Q/T)"/>, the
                        policy itself, and its value is a log-sum-exp. This gives CQL(<InlineMath math="\mathcal{H}"/>):
                    </p>
                    <BlockMath math={CQLH}/>
                    <Terms items={[
                        ["L(\\theta)", "loss for the weights of the Q-network"],
                        ["T \\log \\sum_b e^{Q/T}", <><strong>new term</strong>: soft maximum over all actions, pushed down</>],
                        ["- Q(s, a)", <><strong>new term</strong>: value of the logged action, pushed up</>],
                        ["\\alpha", "weight of the conservative part"],
                        ["y", "target, a constant here"],
                        ["D", "fixed dataset"],
                    ]}/>
                    <p>
                        The difference of the two new terms equals <InlineMath math="-T \log \pi(a \mid s)"/>. The regularizer is
                        therefore the loss of behavior cloning, applied to the softmax policy. A large{" "}
                        <InlineMath math="\alpha"/> imitates the data, a small one follows the Bellman backup, and offline RL works
                        between the two. The paper uses <InlineMath math="T = 1"/>. Here all returns lie between 0 and 1, so a
                        temperature of 0.02 is needed for the policy to tell actions apart.
                    </p>
                </>}
                ko={<>
                    <p>
                        CQL은 분포 <InlineMath math="\mu"/>가 고른 행동의 값은 내리고 기록된 행동의 값은 올리는 항을 더한다.{" "}
                        <InlineMath math="\mu"/>는 지나치게 높게 평가된 행동을 찾아다니는 역할을 하고, entropy 항이 한 행동에만 몰리지
                        않게 한다.
                    </p>
                    <BlockMath math={FAMILY}/>
                    <Terms items={[
                        ["\\alpha", <><strong>새로 추가된 항</strong>. conservative 항의 비중. 0이면 원래의 Q-learning이다</>],
                        ["\\mu", <><strong>새로 추가된 항</strong>. Q-value가 높은 행동을 찾는 분포</>],
                        ["\\hat\\pi_\\beta", "데이터에 나타난 behaviour policy"],
                        ["\\mathcal{H}(\\mu)", "그 분포의 entropy"],
                        ["T", "temperature. Entropy의 비중이다"],
                        ["y", "앞 절의 target"],
                        ["D", "transition (s, a, r, s', d)를 모은 고정된 데이터"],
                    ]}/>
                    <p>
                        안쪽의 최댓값은 식으로 풀린다. <InlineMath math="\mu = \mathrm{softmax}(Q/T)"/>, 즉 정책 자신일 때 최대가 되고 그
                        값은 log-sum-exp다. 이것이 CQL(<InlineMath math="\mathcal{H}"/>)이다.
                    </p>
                    <BlockMath math={CQLH}/>
                    <Terms items={[
                        ["L(\\theta)", "Q 신경망의 가중치에 대한 손실"],
                        ["T \\log \\sum_b e^{Q/T}", <><strong>새로 추가된 항</strong>. 모든 행동에 대한 부드러운 최댓값. 내린다</>],
                        ["- Q(s, a)", <><strong>새로 추가된 항</strong>. 기록된 행동의 Q-value. 올린다</>],
                        ["\\alpha", "conservative 항의 비중"],
                        ["y", "target. 여기서는 상수다"],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>
                        새로 생긴 두 항의 차이는 <InlineMath math="-T \log \pi(a \mid s)"/>와 같다. 곧 이 regularizer는 softmax 정책에
                        behavior cloning의 손실을 준 것이다. <InlineMath math="\alpha"/>가 크면 데이터를 흉내 내고, 작으면 Bellman backup을
                        믿는다. Offline RL은 그 사이에서 움직인다. 원 논문은 <InlineMath math="T = 1"/>을 쓴다. 여기서는 return이 모두 0과 1
                        사이에 있어서, temperature를 0.02로 낮춰야 정책이 행동을 구별할 수 있다.
                    </p>
                </>}
            />

            <Proof title={t("Solving the inner maximum", "안쪽 최댓값의 풀이")}>
                <T
                    en={<p>
                        Fix a state and write <InlineMath math="\mu_a"/> and <InlineMath math="Q_a"/>. The function{" "}
                        <InlineMath math="\sum_a \mu_a Q_a - T \sum_a \mu_a \log \mu_a"/> is concave in{" "}
                        <InlineMath math="\mu"/>. With the multiplier <InlineMath math="\nu"/> for{" "}
                        <InlineMath math="\sum_a \mu_a = 1"/>, the derivative with respect to <InlineMath math="\mu_a"/> is
                        zero when
                    </p>}
                    ko={<p>
                        상태 하나를 고정하고 <InlineMath math="\mu_a"/>, <InlineMath math="Q_a"/>로 쓴다. 함수{" "}
                        <InlineMath math="\sum_a \mu_a Q_a - T \sum_a \mu_a \log \mu_a"/>는 <InlineMath math="\mu"/>에 대해
                        concave다. <InlineMath math="\sum_a \mu_a = 1"/>에 multiplier <InlineMath math="\nu"/>를 주면{" "}
                        <InlineMath math="\mu_a"/>에 대한 미분이 0이 되는 조건은 다음과 같다.
                    </p>}
                />
                <BlockMath math="Q_a - T (\log \mu_a + 1) - \nu = 0 \quad \Longrightarrow \quad \mu_a = \frac{e^{Q_a / T}}{\sum_b e^{Q_b / T}}"/>
                <Terms items={[
                    ["\\mu_a", t("probability sought for action a", "구하려는 행동 a의 확률")],
                    ["Q_a", t("Q-value of action a in this state", "이 상태에서 행동 a의 Q-value")],
                    ["T", "temperature"],
                    ["\\nu", t("multiplier of the constraint that the probabilities sum to 1; the normalization determines it", "확률의 합이 1이라는 제약의 multiplier. 정규화로 정해진다")],
                ]}/>
                <T
                    en={<p>
                        Hence <InlineMath math="\log \mu_a = Q_a / T - \log \sum_b e^{Q_b/T}"/>. Insert this into the
                        objective. The terms <InlineMath math="\sum_a \mu_a Q_a"/> cancel, and{" "}
                        <InlineMath math="T \log \sum_b e^{Q_b/T}"/> remains. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        따라서 <InlineMath math="\log \mu_a = Q_a / T - \log \sum_b e^{Q_b/T}"/>다. 이것을 원래 식에 넣으면{" "}
                        <InlineMath math="\sum_a \mu_a Q_a"/>가 지워지고 <InlineMath math="T \log \sum_b e^{Q_b/T}"/>만 남는다.{" "}
                        <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <T
                en={<p>
                    The log-sum-exp lies between <InlineMath math="\max_a Q_a"/> and{" "}
                    <InlineMath math="\max_a Q_a + T \ln |\mathcal{A}|"/>. Its derivative with respect to{" "}
                    <InlineMath math="Q_a"/> is <InlineMath math="\mu_a"/>, so the regularizer has the gradient
                </p>}
                ko={<p>
                    Log-sum-exp는 <InlineMath math="\max_a Q_a"/>와 <InlineMath math="\max_a Q_a + T \ln |\mathcal{A}|"/> 사이에
                    있다. <InlineMath math="Q_a"/>로 미분하면 <InlineMath math="\mu_a"/>이므로 regularizer의 기울기는 다음과 같다.
                </p>}
            />
            <BlockMath math="\frac{\partial}{\partial Q(s, b)} \Big[ T \log \sum_c e^{Q(s,c)/T} - Q(s, a) \Big] = \pi(b \mid s) - \mathbb{1}[b = a]"/>
            <Terms items={[
                ["a", t("logged action", "기록된 행동")],
                ["b, c", t("any action", "임의의 행동")],
                ["\\pi(b \\mid s)", t("probability of b under softmax(Q/T)", "softmax(Q/T)에서 b의 확률")],
                ["\\mathbb{1}[b = a]", t("1 for the logged action, otherwise 0", "기록된 행동이면 1, 아니면 0")],
                ["T", "temperature"],
            ]}/>
            <T
                en={<p>
                    For <InlineMath math="Q = (1, 2, 0)"/>, <InlineMath math="T = 1"/> and the first action logged, the
                    policy is <InlineMath math="(0.245, 0.665, 0.090)"/>, the regularizer is{" "}
                    <InlineMath math="2.408 - 1 = 1.408"/>, and its gradient is <InlineMath math="(-0.755, 0.665, 0.090)"/>.
                    Gradient descent raises the logged action and lowers the others, most strongly the one with the largest
                    value. The components sum to 0. The regularizer therefore shifts value between the actions of a state
                    and does not change their sum.
                </p>}
                ko={<p>
                    <InlineMath math="Q = (1, 2, 0)"/>, <InlineMath math="T = 1"/>이고 첫 번째 행동이 기록돼 있다고 하자. 정책은{" "}
                    <InlineMath math="(0.245, 0.665, 0.090)"/>, regularizer는 <InlineMath math="2.408 - 1 = 1.408"/>, 기울기는{" "}
                    <InlineMath math="(-0.755, 0.665, 0.090)"/>이다. Gradient descent는 기록된 행동의 값을 올리고 나머지를 내리며, 값이 가장 큰 행동을 가장
                    많이 내린다. 기울기의 성분을 모두 더하면 0이다. 곧 regularizer는 한 상태의 행동들 사이에서 값을 옮길 뿐이고 합은 바꾸지 않는다.
                </p>}
            />

            <h2>{t("Values in a Single State", "상태 하나에서 본 value")}</h2>
            <T
                en={<p>
                    The effect on the values can be computed exactly for one state with two actions. The logs contain them
                    with frequencies <InlineMath math="\pi_\beta = (0.8, 0.2)"/>, and the policy to be evaluated prefers the
                    rare one, <InlineMath math="\pi = (0.2, 0.8)"/>. Both actions end the episode, with mean rewards 0.6 and
                    0.4. Take <InlineMath math="\mu = \pi"/> and <InlineMath math="\alpha = 0.1"/>. Setting the derivative
                    of the objective to zero for each action gives
                </p>}
                ko={<p>
                    Value가 어떻게 달라지는지는 행동이 두 개인 상태 하나에서 정확히 계산할 수 있다. 기록에는 두 행동이 <InlineMath math="\pi_\beta = (0.8, 0.2)"/>의
                    비율로 들어 있고, 평가할 정책은 드문 행동을 더 자주 고르는 <InlineMath math="\pi = (0.2, 0.8)"/>이다. 두 행동 모두 episode를 끝내고 평균 보상은
                    0.6과 0.4다. <InlineMath math="\mu = \pi"/>, <InlineMath math="\alpha = 0.1"/>로 두자. 행동마다 objective의 미분을
                    0으로 두면 다음 식이 나온다.
                </p>}
            />
            <BlockMath math="\alpha\,(\pi(a) - \pi_\beta(a)) + \pi_\beta(a)\,(\hat Q(a) - y(a)) = 0 \quad \Longrightarrow \quad \hat Q(a) = y(a) - \alpha \Big( \frac{\pi(a)}{\pi_\beta(a)} - 1 \Big)"/>
            <Terms items={[
                ["\\hat Q(a)", t("value learned by CQL", "CQL이 배운 값")],
                ["y(a)", t("target, here the mean reward", "target. 여기서는 평균 보상이다")],
                ["\\pi, \\pi_\\beta", t("policy that is evaluated, and behaviour policy", "평가할 정책과 behaviour policy")],
                ["\\alpha", t("weight of the conservative term", "conservative 항의 비중")],
            ]}/>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Quantity", "값")}</th><th>{t("Frequent action", "자주 기록된 행동")}</th><th>{t("Rare action", "드물게 기록된 행동")}</th><th><T en={<>Average under <InlineMath math="\pi"/></>} ko={<><InlineMath math="\pi"/>에 대한 평균</>}/></th></tr></thead>
                    <tbody>
                    <tr>
                        <td><InlineMath math="\pi / \pi_\beta - 1"/></td>
                        <td>−0.75</td>
                        <td>3</td>
                        <td><InlineMath math="D = 0.2 \cdot (-0.75) + 0.8 \cdot 3 = 2.25"/></td>
                    </tr>
                    <tr>
                        <td><T en={<>True value <InlineMath math="y"/></>} ko={<>참값 <InlineMath math="y"/></>}/></td>
                        <td>0.6</td>
                        <td>0.4</td>
                        <td>0.44</td>
                    </tr>
                    <tr>
                        <td><T en={<><InlineMath math="\hat Q"/> with both terms</>} ko={<>두 항을 모두 쓴 <InlineMath math="\hat Q"/></>}/></td>
                        <td>0.675</td>
                        <td>0.1</td>
                        <td><InlineMath math="0.215 = 0.44 - 0.1 \cdot 2.25"/></td>
                    </tr>
                    <tr>
                        <td><T en={<><InlineMath math="\hat Q"/> without <InlineMath math="-\hat\pi_\beta Q"/></>} ko={<><InlineMath math="-\hat\pi_\beta Q"/> 없이 구한 <InlineMath math="\hat Q"/></>}/></td>
                        <td>0.575</td>
                        <td>0</td>
                        <td>0.115</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<>
                    <p>
                        The value of the policy, 0.215, lies below the true 0.44, although the frequent action is overestimated.
                        If only the lowering term is used, <InlineMath math="\hat Q = y - \alpha\, \pi / \pi_\beta"/> is below
                        the truth for every single action, but the value of the policy is lower than necessary. Kumar et al.
                        prove a bound of each kind and choose the tighter one.
                    </p>
                    <p>
                        The gap between logged and preferred actions widens as well. Averaged over{" "}
                        <InlineMath math="\pi_\beta"/>, the correction <InlineMath math="\pi/\pi_\beta - 1"/> is 0, and averaged
                        over <InlineMath math="\pi"/> it is <InlineMath math="D"/>. The difference of the two averages of{" "}
                        <InlineMath math="\hat Q"/> therefore exceeds the true one by <InlineMath math="\alpha D"/>, here{" "}
                        <InlineMath math="0.56 - 0.215 = 0.345"/> instead of 0.12. The paper calls this property gap-expanding.
                        An error of the network must be larger than this margin to make an unlogged action look best.
                    </p>
                </>}
                ko={<>
                    <p>
                        자주 기록된 행동은 참값보다 높게 평가되지만, 정책의 value 0.215는 참값 0.44보다 작다. 값을 내리는 항만 쓰면{" "}
                        <InlineMath math="\hat Q = y - \alpha\, \pi / \pi_\beta"/>이므로 모든 행동이 참값보다 낮아진다. 대신 정책의 value가 필요 이상으로
                        낮다. Kumar et al.은 두 종류의 bound를 모두 증명하고 더 tight한 쪽을 쓴다.
                    </p>
                    <p>
                        기록된 행동과 정책이 고르는 행동 사이의 차이도 벌어진다. 보정 항 <InlineMath math="\pi/\pi_\beta - 1"/>을{" "}
                        <InlineMath math="\pi_\beta"/>로 평균하면 0이고 <InlineMath math="\pi"/>로 평균하면 <InlineMath math="D"/>다. 그래서{" "}
                        <InlineMath math="\hat Q"/>의 두 평균의 차이는 참값의 차이보다 <InlineMath math="\alpha D"/>만큼 크다. 여기서는 0.12가 아니라{" "}
                        <InlineMath math="0.56 - 0.215 = 0.345"/>다. 논문은 이 성질을 gap-expanding이라고 부른다. 신경망의 오차가 이 여유보다 커야만 기록에 없는
                        행동이 가장 좋아 보이게 된다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Lower bound on the value of the policy.</strong> For a fixed policy with{" "}
                        <InlineMath math="\mu = \pi"/>, tabular values, and data that covers its actions, the estimate satisfies{" "}
                        <InlineMath math="\hat V(s) \le V^\pi(s)"/>, provided <InlineMath math="\alpha"/> is large enough to
                        outweigh the sampling error. The two proofs below treat the case without sampling error and the case with it. The paper extends the
                        result to a policy that changes slowly during training. Nothing is proved for a neural network.</li>
                    <li><strong>The bound is about the average over the policy.</strong> The value of a single logged action can end
                        up too high, since the second term pushes it up. This is why the target here averages over{" "}
                        <InlineMath math="\pi"/>. With a hard maximum in the target, our values rose above 1, the largest
                        possible return.</li>
                    <li><strong>Sensitive to <InlineMath math="\alpha"/>.</strong> The right size depends on the scale of the rewards
                        and on the data. Without an environment there is no safe way to tune it, which is a general difficulty
                        of offline RL.</li>
                    <li><strong>Cost</strong>: the same as DQN. With discrete actions the log-sum-exp uses outputs that are already
                        computed. Continuous actions need samples to estimate it.</li>
                </ul>}
                ko={<ul>
                    <li><strong>정책의 value에 대한 lower bound.</strong> 정책이 고정돼 있고 <InlineMath math="\mu = \pi"/>이며, tabular이고
                        그 정책의 행동이 데이터에 들어 있다면 <InlineMath math="\hat V(s) \le V^\pi(s)"/>가 성립한다. 단{" "}
                        <InlineMath math="\alpha"/>가 sampling error를 상쇄할 만큼 커야 한다. 아래의 두 증명은 sampling error가 없는 경우와 있는 경우를 차례로 다룬다.
                        논문은 학습 중에 정책이 천천히 변하는 경우로도 결과를 넓혔다. 신경망에 대해서는 증명된 것이 없다.</li>
                    <li><strong>이 bound는 정책에 대한 평균에만 적용된다.</strong> 두 번째 항이 기록된 행동의 값을 올리므로, 행동 하나의
                        Q-value는 참값보다 높아질 수 있다. 그래서 여기서는 target에서 <InlineMath math="\pi"/>에 대한 평균을 쓴다. Target에
                        최댓값을 그대로 썼을 때는 예측값이 가능한 최대 return인 1을 넘어 버렸다.</li>
                    <li><strong><InlineMath math="\alpha"/>에 민감하다.</strong> 알맞은 크기는 보상의 크기와 데이터에 따라 다르다. 환경에서
                        시험해 보지 않고는 안전하게 고를 방법이 없다. Offline RL 전반의 어려움이기도 하다.</li>
                    <li><strong>비용</strong>은 DQN과 같다. 행동이 이산이면 이미 계산한 출력으로 log-sum-exp를 구한다. 연속이면 행동을 sample로 뽑아 추정해야 한다.</li>
                </ul>}
            />
            <h3>{t("Choosing α", "α의 선택")}</h3>
            <T
                en={<p>
                    For discrete actions the paper uses a fixed <InlineMath math="\alpha"/>. For continuous control it can
                    be adjusted automatically. The regularizer gets a threshold <InlineMath math="\zeta"/>, and{" "}
                    <InlineMath math="\alpha"/> acts as its Lagrange multiplier:
                </p>}
                ko={<p>
                    논문은 이산 행동에는 고정된 <InlineMath math="\alpha"/>를 쓴다. 연속 제어에서는 자동으로 조절할 수 있다. Regularizer에 threshold{" "}
                    <InlineMath math="\zeta"/>를 정하고 <InlineMath math="\alpha"/>를 그 Lagrange multiplier로 쓴다.
                </p>}
            />
            <BlockMath math="\min_Q\; \max_{\alpha \ge 0}\; \alpha \Big( \mathbb{E}_{(s,a) \sim D}\Big[ \log \sum_b e^{Q(s,b)} - Q(s,a) \Big] - \zeta \Big) + \tfrac12\, \mathbb{E}_{D}\big[(Q(s,a) - y)^2\big]"/>
            <Terms items={[
                ["\\zeta", <T en={<><strong>new term</strong>: largest value of the regularizer that is tolerated</>} ko={<><strong>새로 추가된 항</strong>. 허용하는 regularizer의 최댓값</>}/>],
                ["\\alpha", t("multiplier, updated by gradient ascent", "gradient ascent로 갱신하는 multiplier")],
                ["Q(s, b)", t("value of any action b", "임의의 행동 b의 값")],
                ["Q(s, a)", t("value of the logged action", "기록된 행동의 값")],
                ["y", t("target, a constant here", "target. 여기서는 상수다")],
                ["D", t("fixed dataset", "고정된 데이터")],
            ]}/>
            <T
                en={<>
                    <p>
                        While the regularizer is above <InlineMath math="\zeta"/>, <InlineMath math="\alpha"/> grows. Below it,{" "}
                        <InlineMath math="\alpha"/> decreases to 0. The threshold replaces one parameter by another, but it is
                        measured in units of Q-values and is easier to transfer between tasks with similar rewards.
                    </p>
                    <p>
                        Two situations are difficult. If the logs come from one narrow policy,{" "}
                        <InlineMath math="\pi_\beta(a \mid s)"/> is nearly 0 for all other actions, the penalty dominates, and
                        CQL behaves like behavior cloning. If the good actions are rare in the logs,{" "}
                        <InlineMath math="\pi/\pi_\beta"/> is large for exactly these actions, and a large{" "}
                        <InlineMath math="\alpha"/> hides them together with the errors. A useful check without an environment
                        is the predicted value of the start states. It should not exceed the largest return that the task
                        allows, and it should not grow steadily during training.
                    </p>
                </>}
                ko={<>
                    <p>
                        Regularizer가 <InlineMath math="\zeta"/>보다 크면 <InlineMath math="\alpha"/>가 커지고, 작으면 0까지 줄어든다. 파라미터 하나를 다른
                        파라미터로 바꾼 것이지만, <InlineMath math="\zeta"/>는 Q-value와 같은 단위의 값이라 보상의 크기가 비슷한 과제로 옮겨 쓰기가 더 쉽다.
                    </p>
                    <p>
                        어려운 경우가 둘 있다. 기록이 좁은 정책 하나에서 나왔다면 다른 행동의 <InlineMath math="\pi_\beta(a \mid s)"/>가 거의 0이라서 벌점이 지배적이고,
                        CQL은 behavior cloning처럼 움직인다. 좋은 행동이 기록에 드물게 나온다면 바로 그 행동에서 <InlineMath math="\pi/\pi_\beta"/>가 크다. 그래서{" "}
                        <InlineMath math="\alpha"/>가 크면 오차와 함께 좋은 행동까지 가려진다. 환경 없이 확인할 수 있는 것은 출발 상태의 예측 value다. 과제에서 얻을 수 있는 최대
                        return을 넘으면 안 되고, 학습하는 동안 계속 커져서도 안 된다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The loop is that of DQN without the environment. The dataset plays the part of a replay buffer that never
                    changes.
                </p>}
                ko={<p>
                    DQN의 루프에서 환경만 뺀 모양이다. 데이터는 내용이 바뀌지 않는 replay buffer 역할을 한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sample uniformly. Nothing is ever added to <InlineMath math="D"/>.</li>
                    <li>Average over all actions of the policy. This is the place where unseen actions enter. As in DQN, only
                        true termination removes the bootstrap.</li>
                    <li>Compute the regularizer on the states of the log. It is zero only when the policy is certain of the logged
                        action.</li>
                    <li>With <InlineMath math="\alpha = 0"/> this step is offline Q-learning. A frequent mistake is to tune{" "}
                        <InlineMath math="\alpha"/> by the Bellman error. That error can be small while every value is far too
                        large.</li>
                    <li>The evaluation rollout takes the most likely heading. The environment is used only for this measurement, never for
                        learning.</li>
                </ol>}
                ko={<ol>
                    <li>균등하게 뽑는다. <InlineMath math="D"/>에는 아무것도 더하지 않는다.</li>
                    <li>정책이 고를 수 있는 모든 행동에 대해 평균을 낸다. 데이터에 없는 행동이 끼어드는 곳이 여기다. DQN처럼 정말로
                        종료됐을 때만 bootstrap을 뺀다.</li>
                    <li>기록에 있는 상태에서 regularizer를 계산한다. 정책이 기록된 행동을 확신할 때만 0이 된다.</li>
                    <li><InlineMath math="\alpha = 0"/>이면 offline Q-learning이다. Bellman error를 보고 <InlineMath math="\alpha"/>를 고르는
                        실수를 하기 쉽다. 모든 값이 터무니없이 커도 이 오차는 작을 수 있다.</li>
                    <li>Evaluation rollout에서는 확률이 가장 높은 방향으로 간다. 환경은 이렇게 성능을 잴 때만 쓰고 학습에는 쓰지 않는다.</li>
                </ol>}
            />

            <Proof title={t("The lower bound without sampling error", "sampling error가 없을 때의 lower bound")}>
                <T
                    en={<>
                        <p>
                            Assume a finite MDP, tabular values, a fixed policy <InlineMath math="\pi"/>,{" "}
                            <InlineMath math="\mu = \pi"/>, exact expectations, <InlineMath math="\gamma < 1"/>, and{" "}
                            <InlineMath math="\pi_\beta(a \mid s) > 0"/> wherever <InlineMath math="\pi(a \mid s) > 0"/>.
                        </p>
                        <p><strong>Step 1.</strong> For each pair the objective is a parabola in <InlineMath math="Q(s,a)"/>. Setting
                            its derivative to zero gives one iteration:</p>
                        <BlockMath math="Q_{k+1}(s,a) = (\mathcal{B}^\pi Q_k)(s,a) - \alpha \left( \frac{\pi(a \mid s)}{\pi_\beta(a \mid s)} - 1 \right)"/>
                        <Terms items={[
                            ["Q_k", "values after k iterations"],
                            ["\\mathcal{B}^\\pi", "Bellman operator of the policy"],
                            ["\\pi_\\beta", "behaviour policy that produced the data"],
                            ["\\alpha", "weight of the conservative part"],
                        ]}/>
                        <p>The correction is negative for actions the policy likes more than the data does, and positive for the
                            others.</p>
                        <p><strong>Step 2.</strong> Average over the policy:</p>
                        <BlockMath math="V_{k+1}(s) = (\mathcal{T}^\pi V_k)(s) - \alpha D(s), \qquad D(s) = \sum_a \pi(a \mid s) \left( \frac{\pi(a \mid s)}{\pi_\beta(a \mid s)} - 1 \right)"/>
                        <Terms items={[
                            ["V_k(s)", "average of the values over the policy"],
                            ["\\mathcal{T}^\\pi", "Bellman operator for state values"],
                            ["D(s)", "distance between policy and behaviour policy in state s"],
                            ["\\alpha", "weight of the conservative part"],
                        ]}/>
                        <p><strong>Step 3.</strong> This distance is never negative. Both policies sum to 1, so</p>
                        <BlockMath math="D(s) = \sum_a \frac{\big(\pi(a \mid s) - \pi_\beta(a \mid s)\big)^2}{\pi_\beta(a \mid s)} \;\ge\; 0"/>
                        <Terms items={[
                            ["D(s)", "chi-square divergence, zero only if the two policies agree in s"],
                            ["\\pi, \\pi_\\beta", "evaluated policy and behaviour policy"],
                        ]}/>
                        <p><strong>Step 4.</strong> The iteration is a contraction. Its fixed point is</p>
                        <BlockMath math="\hat V = V^\pi - \alpha\, (I - \gamma P^\pi)^{-1} D \;\le\; V^\pi"/>
                        <Terms items={[
                            ["\\hat V", "limit of the conservative iteration"],
                            ["V^\\pi", "true value of the policy"],
                            ["P^\\pi", "transition matrix under the policy"],
                            ["(I - \\gamma P^\\pi)^{-1}", "sum of the discounted powers of that matrix; all entries are nonnegative"],
                        ]}/>
                        <p>
                            With finite data the empirical operator differs from the true one by an amount that shrinks as{" "}
                            <InlineMath math="1/\sqrt{|D(s,a)|}"/>, where <InlineMath math="|D(s,a)|"/> counts the visits of the pair.
                            The bound then holds with high probability if <InlineMath math="\alpha D(s)"/> exceeds this error.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            유한한 MDP, tabular 표현, 고정된 정책 <InlineMath math="\pi"/>를 가정한다. 또 <InlineMath math="\mu = \pi"/>이고,
                            기댓값은 정확하며, <InlineMath math="\gamma < 1"/>이다. <InlineMath math="\pi(a \mid s) > 0"/>인 곳에서는 늘{" "}
                            <InlineMath math="\pi_\beta(a \mid s) > 0"/>이라고 하자.
                        </p>
                        <p><strong>1단계.</strong> 상태와 행동의 쌍마다 objective는 <InlineMath math="Q(s,a)"/>의 이차식이다. 미분해서 0으로
                            두면 한 번의 반복이 나온다.</p>
                        <BlockMath math="Q_{k+1}(s,a) = (\mathcal{B}^\pi Q_k)(s,a) - \alpha \left( \frac{\pi(a \mid s)}{\pi_\beta(a \mid s)} - 1 \right)"/>
                        <Terms items={[
                            ["Q_k", "k번 반복한 뒤의 Q-value"],
                            ["\\mathcal{B}^\\pi", "정책의 Bellman operator"],
                            ["\\pi_\\beta", "데이터를 만든 behaviour policy"],
                            ["\\alpha", "conservative 항의 비중"],
                        ]}/>
                        <p>정책이 데이터보다 더 좋아하는 행동은 값이 깎이고, 나머지 행동은 값이 올라간다.</p>
                        <p><strong>2단계.</strong> 정책에 대해 평균을 낸다.</p>
                        <BlockMath math="V_{k+1}(s) = (\mathcal{T}^\pi V_k)(s) - \alpha D(s), \qquad D(s) = \sum_a \pi(a \mid s) \left( \frac{\pi(a \mid s)}{\pi_\beta(a \mid s)} - 1 \right)"/>
                        <Terms items={[
                            ["V_k(s)", "Q-value를 정책에 대해 평균 낸 값"],
                            ["\\mathcal{T}^\\pi", "state value의 Bellman operator"],
                            ["D(s)", "상태 s에서 정책과 behaviour policy가 떨어진 정도"],
                            ["\\alpha", "conservative 항의 비중"],
                        ]}/>
                        <p><strong>3단계.</strong> 이 거리는 음수가 되지 않는다. 두 정책 모두 확률의 합이 1이므로 다음과 같이 쓸 수 있다.</p>
                        <BlockMath math="D(s) = \sum_a \frac{\big(\pi(a \mid s) - \pi_\beta(a \mid s)\big)^2}{\pi_\beta(a \mid s)} \;\ge\; 0"/>
                        <Terms items={[
                            ["D(s)", "chi-square divergence. s에서 두 정책이 같을 때만 0이다"],
                            ["\\pi, \\pi_\\beta", "평가하는 정책과 behaviour policy"],
                        ]}/>
                        <p><strong>4단계.</strong> 이 반복은 contraction이고, fixed point는 다음과 같다.</p>
                        <BlockMath math="\hat V = V^\pi - \alpha\, (I - \gamma P^\pi)^{-1} D \;\le\; V^\pi"/>
                        <Terms items={[
                            ["\\hat V", "conservative 반복의 극한"],
                            ["V^\\pi", "정책의 실제 value"],
                            ["P^\\pi", "정책을 따를 때의 transition matrix"],
                            ["(I - \\gamma P^\\pi)^{-1}", "그 행렬의 거듭제곱을 discount해서 더한 것. 원소가 모두 0 이상이다"],
                        ]}/>
                        <p>
                            데이터가 유한하면 데이터로 만든 operator와 실제 operator가 다르다. 그 차이는 쌍을 방문한 횟수{" "}
                            <InlineMath math="|D(s,a)|"/>에 대해 <InlineMath math="1/\sqrt{|D(s,a)|}"/>로 줄어든다.{" "}
                            <InlineMath math="\alpha D(s)"/>가 이 오차보다 크면 bound가 높은 확률로 성립한다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <Proof title={t("The lower bound with sampling error", "Sampling error가 있을 때의 lower bound")}>
                <T
                    en={<p>
                        <strong>Assumption.</strong> The backup <InlineMath math="\hat{\mathcal{B}}^\pi"/> computed from the
                        data differs from the exact one by little where there are many samples. With probability at least{" "}
                        <InlineMath math="1 - \delta"/>, for all <InlineMath math="(s, a)"/> in the data and all iterates{" "}
                        <InlineMath math="Q_k"/>,
                    </p>}
                    ko={<p>
                        <strong>가정.</strong> 데이터로 계산한 backup <InlineMath math="\hat{\mathcal{B}}^\pi"/>는 sample이 많은 곳에서 정확한
                        backup과 차이가 작다. 확률 <InlineMath math="1 - \delta"/> 이상으로, 데이터에 있는 모든 <InlineMath math="(s, a)"/>와 모든
                        반복 <InlineMath math="Q_k"/>에 대해 다음이 성립한다고 하자.
                    </p>}
                />
                <BlockMath math="\big| (\hat{\mathcal{B}}^\pi Q_k)(s, a) - (\mathcal{B}^\pi Q_k)(s, a) \big| \le \frac{c}{\sqrt{n(s, a)}}"/>
                <Terms items={[
                    ["\\hat{\\mathcal{B}}^\\pi, \\mathcal{B}^\\pi", t("Bellman operator computed from the data, and the exact one", "데이터로 계산한 Bellman operator와 정확한 Bellman operator")],
                    ["c", <T en={<><strong>new term</strong>: constant that grows with the largest reward, with <InlineMath math="1/(1-\gamma)"/>, and slowly with <InlineMath math="1/\delta"/></>} ko={<><strong>새로 추가된 항</strong>. 최대 보상과 <InlineMath math="1/(1-\gamma)"/>에 비례해 커지고 <InlineMath math="1/\delta"/>에 따라 천천히 커지는 상수</>}/>],
                    ["n(s, a)", t("number of transitions with this pair", "이 쌍이 나온 transition의 수")],
                    ["\\delta", t("probability that the bound fails", "이 bound가 틀릴 확률")],
                ]}/>
                <T
                    en={<p>
                        <strong>Step 1.</strong> Repeat the first two steps of the previous proof with{" "}
                        <InlineMath math="\hat{\mathcal{B}}^\pi"/>. The penalty is unchanged, and the average over{" "}
                        <InlineMath math="\pi"/> adds an error of at most{" "}
                        <InlineMath math="e(s) = \sum_a \pi(a \mid s)\, c / \sqrt{n(s,a)}"/>:
                    </p>}
                    ko={<p>
                        <strong>1단계.</strong> 앞 증명의 처음 두 단계를 <InlineMath math="\hat{\mathcal{B}}^\pi"/>로 되풀이한다. 벌점은 그대로이고,{" "}
                        <InlineMath math="\pi"/>로 평균하면 크기가{" "}
                        <InlineMath math="e(s) = \sum_a \pi(a \mid s)\, c / \sqrt{n(s,a)}"/> 이하인 오차가 더해진다.
                    </p>}
                />
                <BlockMath math="V_{k+1}(s) \le (\mathcal{T}^\pi V_k)(s) - \alpha D(s) + e(s)"/>
                <Terms items={[
                    ["V_k(s)", t("value of the policy after k iterations", "k번 반복한 뒤 정책의 value")],
                    ["\\mathcal{T}^\\pi", t("Bellman operator for state values", "state value의 Bellman operator")],
                    ["D(s)", t("expected penalty; it is ≥ 0", "벌점의 기댓값. 0 이상이다")],
                    ["e(s)", t("expected sampling error under the policy", "정책에 대한 sampling error의 기댓값")],
                    ["\\alpha", t("weight of the conservative term", "conservative 항의 비중")],
                ]}/>
                <T
                    en={<>
                        <p>
                            <strong>Step 2.</strong> <InlineMath math="\mathcal{T}^\pi"/> preserves inequalities, so iterating
                            gives <InlineMath math="\hat V \le V^\pi - (I - \gamma P^\pi)^{-1} (\alpha D - e)"/>. The inverse is
                            the series <InlineMath math="\sum_k (\gamma P^\pi)^k"/>, and all its entries are nonnegative.
                        </p>
                        <p>
                            <strong>Step 3.</strong> The estimate is a lower bound in every state if{" "}
                            <InlineMath math="\alpha D(s) \ge e(s)"/> for all <InlineMath math="s"/>, that is, if
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="\mathcal{T}^\pi"/>는 부등호를 보존하므로 반복하면{" "}
                            <InlineMath math="\hat V \le V^\pi - (I - \gamma P^\pi)^{-1} (\alpha D - e)"/>가 된다. 역행렬은 급수{" "}
                            <InlineMath math="\sum_k (\gamma P^\pi)^k"/>이고 모든 원소가 0 이상이다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 모든 <InlineMath math="s"/>에서 <InlineMath math="\alpha D(s) \ge e(s)"/>이면 추정값은
                            모든 상태에서 lower bound다. 즉 다음 조건이면 된다.
                        </p>
                    </>}
                />
                <BlockMath math="\alpha \;\ge\; \max_s \frac{e(s)}{D(s)}"/>
                <Terms items={[
                    ["\\alpha", t("weight of the conservative term", "conservative 항의 비중")],
                    ["e(s)", t("expected sampling error", "sampling error의 기댓값")],
                    ["D(s)", t("expected penalty", "벌점의 기댓값")],
                ]}/>
                <T
                    en={<p>
                        With 100 samples in the single state above, 80 and 20 per action, and <InlineMath math="c = 1"/>,
                        the error is <InlineMath math="e = 0.2/\sqrt{80} + 0.8/\sqrt{20} = 0.201"/>, and{" "}
                        <InlineMath math="\alpha \ge 0.201 / 2.25 = 0.089"/> suffices. The condition cannot be met where{" "}
                        <InlineMath math="\pi = \pi_\beta"/>, because <InlineMath math="D = 0"/> there and the sampling
                        error remains. It also says nothing about pairs that are absent from the data, for which{" "}
                        <InlineMath math="\pi"/> must be 0. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        위의 상태 하나에 sample이 100개 있고 행동별로 80개와 20개이며 <InlineMath math="c = 1"/>이라면, 오차는{" "}
                        <InlineMath math="e = 0.2/\sqrt{80} + 0.8/\sqrt{20} = 0.201"/>이고{" "}
                        <InlineMath math="\alpha \ge 0.201 / 2.25 = 0.089"/>이면 충분하다. <InlineMath math="\pi = \pi_\beta"/>인
                        상태에서는 이 조건을 만족할 수 없다. <InlineMath math="D = 0"/>인데 sampling error는 남기 때문이다. 데이터에 없는 쌍에 대해서도 아무것도 말해
                        주지 않는다. 그런 쌍에서는 <InlineMath math="\pi"/>가 0이어야 한다. <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The dataset holds 60 trajectories of a suboptimal behaviour policy, drawn in grey. Each one first visits a random spot, takes a random heading in 10%
                        of its steps, and only about half of them reach the goal. The reward is 1 at the goal and 0 otherwise, so no
                        return can exceed 1. With the default <code>alpha</code> the policy ends well above the behaviour policy it learned from. The predicted value stays below the return it really gets.
                    </p>
                    <p>
                        Now set <code>alpha</code> to 0. The same network, data, and targets remain, and the predicted value leaves the
                        chart. In our runs it passed 90 on every seed by the end while the policy never reached the goal. At 0.01 the values
                        look sensible but the success rate is unreliable.
                    </p>
                </>}
                ko={<>
                    <p>
                        데이터는 suboptimal한 behaviour policy의 trajectory 60개이고, 그림에 회색으로 그렸다. 이 정책은 매번 아무 데나 한 곳을 들렀다가 목표로 가고, 전체 스텝의 10%는
                        무작위 방향으로 움직인다. 절반 정도만 목표에 닿는다. 보상은 목표에서 1, 나머지는 0이므로 return은 1을 넘을 수 없다.
                        기본 <code>alpha</code>로 학습하면 정책은 데이터를 만든 behaviour policy보다 성공률이 훨씬 높다. 예측한 value는 실제로 받는 return보다
                        낮게 유지된다.
                    </p>
                    <p>
                        <code>alpha</code>를 0으로 바꾸면 신경망도 데이터도 target도 그대로인데 예측한 value가 그래프 밖으로 나간다.
                        직접 돌려 본 seed에서는 모두 끝에 90을 넘었고, 정책은 한 번도 목표에 닿지 못했다. 0.01이면 value는 그럴듯해 보여도 성공률이 일정하지 않다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="cql"
                label={t("Learning navigation from 60 logged trajectories", "기록된 trajectory 60개로 배우는 navigation")}
                xLabel={{en: "gradient steps", ko: "gradient step"}}
                controls={[
                    {name: "alpha", values: [0, 0.01, 0.1, 1]},
                    {name: "episodes", values: [30, 60, 200]},
                    {name: "noise", values: [0.1, 0.3]},
                ]}
                charts={[
                    {
                        title: {en: "Value at the start", ko: "출발 상태의 value"}, yRange: [-0.1, 1.5],
                        series: [
                            {metric: "predicted", label: {en: "predicted", ko: "예측"}},
                            {metric: "actual", label: {en: "actual return", ko: "실제 return"}},
                        ],
                        marks: [{y: 1, label: {en: "largest possible return", ko: "가능한 최대 return"}}],
                    },
                    {
                        title: {en: "Success rate over 20 starts", ko: "출발점 20곳의 성공률"}, yRange: [0, 1.05],
                        series: [
                            {metric: "success", label: {en: "learned policy", ko: "배운 정책"}},
                            {metric: "data_success", label: {en: "logged trajectories", ko: "기록된 trajectory"}, dashed: true},
                        ],
                    },
                ]}
                scene={(props) => <LoggedTrajectoriesScene {...props}/>}
            />

            <h2>Implementation</h2>
            <Source section="offline" slug="cql" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    A. Kumar, A. Zhou, G. Tucker, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/2006.04779" target="_blank" rel="noopener noreferrer">
                        <em>Conservative Q-Learning for Offline Reinforcement Learning</em></a>, NeurIPS 2020.
                </li>
                <li>
                    S. Fujimoto, D. Meger, D. Precup,{" "}
                    <a href="https://arxiv.org/abs/1812.02900" target="_blank" rel="noopener noreferrer">
                        <em>Off-Policy Deep Reinforcement Learning without Exploration</em></a>, ICML 2019.
                </li>
                <li>
                    S. Levine, A. Kumar, G. Tucker, J. Fu,{" "}
                    <a href="https://arxiv.org/abs/2005.01643" target="_blank" rel="noopener noreferrer">
                        <em>Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems</em></a>, 2020.
                </li>
            </ul>
        </>
    )
}

export default CqlPage
