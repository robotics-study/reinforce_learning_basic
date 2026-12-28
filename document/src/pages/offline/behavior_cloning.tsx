import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {ImitationScene} from "../../components/lab/scenes_offline";
import python from "../../../../python/rl/offline/behavior_cloning.py?raw";
import typescript from "../../libs/rl/algorithms/offline/behavior_cloning.ts?raw";

const PSEUDOCODE = `D = empty list of (state, expert action);  theta = random weights
for episode = 1 .. N:
    acting policy = expert    in behavior cloning, and in episode 1 of DAgger  # 1
                    learner   in every later episode of DAgger
    run one episode with the acting policy
    for every visited state s:  add (s, expert(s)) to D                       # 2
    repeat K times:                                                           # 3
        sample a minibatch from D
        one Adam step on the mean of || pi(s; theta) - expert(s) ||^2         # 4`

const J_BOUND = String.raw`J(\pi) \;\le\; J(\pi^*) + T^2 \varepsilon, \qquad \varepsilon = \frac{1}{T}\sum_{t=1}^{T} \Pr_{s \sim d^t_{\pi^*}}\big[\pi(s) \ne \pi^*(s)\big]`
const REGRET = String.raw`\frac{1}{N}\sum_{i=1}^{N} \ell_i(\pi_i) \;-\; \min_{\pi \in \Pi} \frac{1}{N}\sum_{i=1}^{N} \ell_i(\pi) \;\le\; \gamma_N, \qquad \ell_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}\big[\ell(s, \pi)\big]`

const BehaviorCloningPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    If somebody can already do the task, the most direct way to a policy is to imitate them. Behavior cloning records
                    what the expert does in each state and fits a policy to those pairs by supervised learning. ALVINN (Pomerleau,
                    1988) steered a van on a road this way. The method needs no reward and no value function. It has one
                    weakness, which this page derives and shows: the learner chooses the states it will see next, and the
                    expert's data does not cover the states that its mistakes lead to.
                </p>}
                ko={<p>
                    이미 그 일을 할 줄 아는 사람이 있다면, 정책을 얻는 가장 짧은 길은 따라 하는 것이다. Behavior cloning은 상태마다
                    expert가 한 행동을 기록하고, 그 쌍에 정책을 맞추는 supervised learning이다. ALVINN(Pomerleau, 1988)은 이 방법으로 도로에서
                    승합차를 몰았다. 보상도 value function도 필요 없다. 다만 약점이 하나 있다. 다음에 볼 상태는 학습한 정책이 스스로
                    정하는데, 그 정책이 실수해서 들어간 상태는 expert의 데이터에 없다. 이 페이지에서는 이 약점을 식으로 유도하고
                    데모로 확인한다.
                </p>}
            />

            <h2>{t("Imitation as Maximum Likelihood", "Maximum likelihood로 보는 imitation")}</h2>
            <T
                en={<p>
                    Given are trajectories of an expert <InlineMath math="\pi^*"/>, that is pairs of a state and the action
                    the expert took. A policy whose behaviour in the environment is as good as that of the expert is sought.
                    The rewards are unknown, and the environment cannot be used during training. The expert is assumed to
                    choose its action from the same state that the learner receives.
                </p>}
                ko={<p>
                    주어진 것은 expert <InlineMath math="\pi^*"/>의 trajectory, 즉 상태와 그때 expert가 한 행동의 쌍이다. 환경에서 expert만큼 잘 움직이는
                    정책을 찾으려고 한다. 보상은 모르고, 학습하는 동안 환경을 쓸 수 없다. Expert는 학습하는 정책이 받는 것과 똑같은 상태를 보고 행동을 고른다고 가정한다.
                </p>}
            />
            <T
                en={<>
                    <p>
                        Let the expert generate state-action pairs. We look for the policy that makes the recorded actions most
                        likely:
                    </p>
                    <BlockMath math="\max_\theta\; \mathbb{E}_{(s, a) \sim D}\big[\log \pi_\theta(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\theta", "weights of the policy network"],
                        ["\\pi_\\theta(a \\mid s)", "probability or density the policy gives to action a in state s"],
                        ["D", "recorded pairs of state and expert action"],
                    ]}/>
                    <p>
                        This is the same as minimizing the KL divergence between expert and policy, averaged over the states of the
                        expert, because the entropy of the expert does not depend on <InlineMath math="\theta"/>. For discrete
                        actions the objective is the cross-entropy of a classifier. For a velocity command, choose a Gaussian with
                        a fixed standard deviation around the network output. The logarithm of its density is a squared error:
                    </p>
                    <BlockMath math="-\log \mathcal{N}\big(a;\, \mu_\theta(s), \sigma^2 I\big) = \frac{1}{2\sigma^2}\,\lVert a - \mu_\theta(s) \rVert^2 + \text{const}"/>
                    <Terms items={[
                        ["a", "expert action, here a velocity command with two components"],
                        ["\\mu_\\theta(s)", "output of the policy network"],
                        ["\\sigma", "fixed standard deviation; it scales the loss and does not move the minimum"],
                        ["I", "identity matrix"],
                    ]}/>
                    <p>
                        A Gaussian has one peak. If the expert sometimes passes an obstacle on the left and sometimes on the
                        right, the best fit is the mean of both. Diffusion Policy addresses that case. The expert on this page is
                        deterministic, so the problem does not appear.
                    </p>
                </>}
                ko={<>
                    <p>
                        expert가 상태와 행동의 쌍을 만들어 낸다고 하자. 기록된 행동의 확률이 가장 커지는 정책을 찾는다.
                    </p>
                    <BlockMath math="\max_\theta\; \mathbb{E}_{(s, a) \sim D}\big[\log \pi_\theta(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\theta", "정책 신경망의 가중치"],
                        ["\\pi_\\theta(a \\mid s)", "상태 s에서 정책이 행동 a에 주는 확률 또는 확률 밀도"],
                        ["D", "상태와 expert 행동의 쌍을 모은 데이터"],
                    ]}/>
                    <p>
                        Expert의 entropy는 <InlineMath math="\theta"/>와 무관하다. 그래서 위 식은 expert가 지나간 상태에서 expert와 정책
                        사이의 KL divergence를 최소화하는 것과 같다. 행동이 이산이면 objective는 분류기의 cross-entropy다. 속도 명령처럼
                        연속이면 신경망의 출력을 평균으로 하고 표준편차를 고정한 Gaussian을 쓴다. 그러면 log 밀도가 제곱 오차가 된다.
                    </p>
                    <BlockMath math="-\log \mathcal{N}\big(a;\, \mu_\theta(s), \sigma^2 I\big) = \frac{1}{2\sigma^2}\,\lVert a - \mu_\theta(s) \rVert^2 + \text{const}"/>
                    <Terms items={[
                        ["a", "expert의 행동. 여기서는 성분이 두 개인 속도 명령"],
                        ["\\mu_\\theta(s)", "정책 신경망의 출력"],
                        ["\\sigma", "고정한 표준편차. 손실의 크기만 바꾸고 최솟값의 위치는 바꾸지 않는다"],
                        ["I", "identity matrix"],
                    ]}/>
                    <p>
                        Gaussian은 unimodal이다. Expert가 장애물을 어떤 때는 왼쪽으로, 어떤 때는 오른쪽으로 피한다면 가장 잘 맞는
                        답은 둘의 평균이 된다. 이 문제는 Diffusion Policy에서 다룬다. 이 페이지의 expert는 같은 상태에서 늘 같은
                        행동을 하므로 그런 일이 생기지 않는다.
                    </p>
                </>}
            />
            <T
                en={<p>
                    Maximum likelihood is the same as minimizing a divergence from the expert. In a fixed state, adding and
                    subtracting <InlineMath math="\log \pi^*(a \mid s)"/> gives
                </p>}
                ko={<p>
                    Maximum likelihood는 expert와의 divergence를 최소화하는 것과 같다. 상태를 고정하고{" "}
                    <InlineMath math="\log \pi^*(a \mid s)"/>를 더하고 빼면 다음과 같다.
                </p>}
            />
            <BlockMath math="-\,\mathbb{E}_{a \sim \pi^*}\big[\log \pi_\theta(a \mid s)\big] = D_{\mathrm{KL}}\big(\pi^*(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big) + \mathcal{H}\big(\pi^*(\cdot \mid s)\big)"/>
            <Terms items={[
                ["\\pi^*(a \\mid s)", t("distribution of the expert's actions", "expert 행동의 분포")],
                ["\\pi_\\theta(a \\mid s)", t("learned policy", "학습하는 정책")],
                ["D_{\\mathrm{KL}}", t("KL divergence; 0 only if both distributions agree", "KL divergence. 두 분포가 같을 때만 0이다")],
                ["\\mathcal{H}", t("entropy of the expert; it does not depend on θ", "expert의 entropy. θ와 무관하다")],
            ]}/>
            <T
                en={<p>
                    The smallest possible loss is thus the entropy of the expert, not 0. A Gaussian policy with fixed
                    variance can only match the mean. If the expert passes an obstacle on the left in half of the cases and
                    on the right in the other half, the mean leads into the obstacle. The Diffusion Policy page treats this
                    case. The minimum is taken state by state, and only over states in <InlineMath math="D"/>. In all other
                    states the loss says nothing about the policy.
                </p>}
                ko={<p>
                    따라서 손실의 최솟값은 0이 아니라 expert의 entropy다. 분산이 고정된 Gaussian 정책은 평균만 맞출 수 있다. Expert가 장애물을 절반은 왼쪽으로, 절반은 오른쪽으로
                    피한다면 평균은 장애물로 향한다. 이 경우는 Diffusion Policy 페이지에서 다룬다. 최솟값은 상태마다 따로 구하는 것이고, <InlineMath math="D"/>에 있는
                    상태에서만 의미가 있다. 다른 상태에서 정책이 어떻게 행동할지에 대해서는 손실이 아무것도 정하지 않는다.
                </p>}
            />

            <h2>{t("Compounding Error and DAgger", "Compounding error와 DAgger")}</h2>
            <T
                en={<>
                    <p>
                        Supervised learning assumes that training and test inputs come from the same distribution. Here they do
                        not. A small steering error puts the robot slightly off the recorded path. The network was never trained
                        there, so its next error is larger. Ross and Bagnell (2010) made this precise. With costs in [0, 1] and an
                        error rate <InlineMath math="\varepsilon"/> measured on the states of the expert,
                    </p>
                    <BlockMath math={J_BOUND}/>
                    <Terms items={[
                        ["J(\\pi)", "expected total cost of a policy over one episode"],
                        ["\\pi, \\pi^*", "learned policy and expert, both deterministic here"],
                        ["T", "length of the episode"],
                        ["\\varepsilon", "average probability of a mistake along the trajectory of the expert"],
                        ["d^t_{\\pi^*}", "distribution of the state at step t when the expert drives"],
                    ]}/>
                    <p>
                        In ordinary supervised learning, <InlineMath math="T"/> decisions with error rate{" "}
                        <InlineMath math="\varepsilon"/> would cost about <InlineMath math="T\varepsilon"/>. The additional factor{" "}
                        <InlineMath math="T"/> is the cost of the mismatch, and there are problems in which it is attained.
                    </p>
                    <p>
                        DAgger (dataset aggregation; Ross, Gordon &amp; Bagnell, 2011) removes the mismatch. The learner acts,
                        the expert labels the visited states with its own actions, and the pairs are added to
                        all earlier data. The training set then contains the states that the learner itself reaches. The analysis
                        treats each round as one step of online learning:
                    </p>
                    <BlockMath math={REGRET}/>
                    <Terms items={[
                        ["\\ell_i(\\pi)", <><strong>new term</strong>: imitation loss of a policy on the states visited in round i</>],
                        ["\\pi_i", "policy that acts in round i"],
                        ["d_{\\pi_i}", "distribution of the states it visits"],
                        ["\\ell(s, \\pi)", "disagreement with the expert in state s"],
                        ["\\Pi", "all policies the network can represent"],
                        ["N", "number of rounds"],
                        ["\\gamma_N", "average regret, which goes to 0 for a no-regret learner"],
                    ]}/>
                    <p>
                        Fitting all data collected so far is the Follow-the-Leader strategy, which has no regret when the losses
                        are strongly convex in the parameters. Then some policy in the sequence has a small imitation loss on{" "}
                        <em>its own</em> states, and its cost exceeds that of the expert by an amount linear in{" "}
                        <InlineMath math="T"/>. The loss of a neural network is not convex, so for the network below this is a
                        motivation and not a guarantee.
                    </p>
                </>}
                ko={<>
                    <p>
                        Supervised learning은 학습할 때의 입력과 시험할 때의 입력이 같은 분포에서 나온다고 가정한다. 여기서는 그 가정이 깨진다.
                        조향이 조금 틀리면 로봇은 기록된 경로에서 조금 벗어난다. 신경망은 그 자리를 배운 적이 없으므로 다음에는 더 크게
                        틀린다. Ross와 Bagnell(2010)은 이 현상을 식으로 나타냈다. 비용이 [0, 1] 안에 있고, expert가 지나간 상태에서 잰
                        오류율이 <InlineMath math="\varepsilon"/>이면 다음이 성립한다.
                    </p>
                    <BlockMath math={J_BOUND}/>
                    <Terms items={[
                        ["J(\\pi)", "정책이 episode 하나에서 치르는 비용의 기댓값"],
                        ["\\pi, \\pi^*", "학습한 정책과 expert. 여기서는 둘 다 deterministic하다"],
                        ["T", "episode의 길이"],
                        ["\\varepsilon", "expert의 trajectory 위에서 실수할 확률의 평균"],
                        ["d^t_{\\pi^*}", "expert를 따를 때 t번째 상태의 분포"],
                    ]}/>
                    <p>
                        보통의 supervised learning이라면 오류율이 <InlineMath math="\varepsilon"/>인 결정을 <InlineMath math="T"/>번 할 때 비용은{" "}
                        <InlineMath math="T\varepsilon"/> 정도다. 여기에 <InlineMath math="T"/>가 한 번 더 곱해진 것이 분포가 달라진
                        대가다. 실제로 이만큼 나빠지는 문제도 있다.
                    </p>
                    <p>
                        DAgger(dataset aggregation, Ross, Gordon &amp; Bagnell, 2011)는 두 분포를 맞춘다. 환경에서는 학습한 정책을 실행하고, expert는 그 정책이 들른 상태에서 자신이라면 <em>어떻게 했을지</em>를 적는다. 이 쌍을 지금까지의 데이터에
                        더한다. 그러면 정책이 스스로 들어가는 상태가 학습 데이터에 포함된다. 분석에서는 매 라운드를 online learning의 한
                        단계로 본다.
                    </p>
                    <BlockMath math={REGRET}/>
                    <Terms items={[
                        ["\\ell_i(\\pi)", <><strong>새로 추가된 항</strong>. i번째 라운드에 들른 상태에서 잰 imitation loss</>],
                        ["\\pi_i", "i번째 라운드에서 실행하는 정책"],
                        ["d_{\\pi_i}", "그 정책이 들르는 상태의 분포"],
                        ["\\ell(s, \\pi)", "상태 s에서 expert와 어긋난 정도"],
                        ["\\Pi", "신경망이 나타낼 수 있는 정책 전체"],
                        ["N", "라운드 수"],
                        ["\\gamma_N", "평균 regret. No-regret learner라면 0으로 간다"],
                    ]}/>
                    <p>
                        지금까지 모은 데이터 전체에 맞추는 것은 Follow-the-Leader 전략이다. 손실이 파라미터에 대해 strongly convex이면 이
                        전략은 no-regret이다. 그러면 정책들 가운데 <em>자기가 들르는 상태</em>에서 imitation loss가 작은 것이 반드시 있고,
                        그 정책의 비용은 expert보다 <InlineMath math="T"/>에 비례하는 만큼만 크다. 신경망의 손실은 convex가 아니다. 따라서
                        아래 데모에서 이 분석은 DAgger를 쓰는 이유가 되지만 성능을 보장하지는 않는다.
                    </p>
                </>}
            />

            <h2>{t("A Problem That Attains Quadratic Growth", "이차로 커지는 예제")}</h2>
            <T
                en={<p>
                    The factor <InlineMath math="T^2"/> is not an artefact of the proof. Consider a robot on a narrow path.
                    In every state on the path the learner agrees with the expert with probability{" "}
                    <InlineMath math="1 - \varepsilon"/>. After one wrong action it has left the path and cannot return, and
                    every later step costs 1. The expert never pays. The learner is off the path after{" "}
                    <InlineMath math="t"/> steps with probability <InlineMath math="1 - (1 - \varepsilon)^t"/>, so its
                    expected cost is
                </p>}
                ko={<p>
                    <InlineMath math="T^2"/>은 증명 방법 때문에 생긴 것이 아니다. 좁은 길을 가는 로봇을 생각하자. 길 위의 상태마다 학습한 정책은{" "}
                    <InlineMath math="1 - \varepsilon"/>의 확률로 expert와 같은 행동을 한다. 한 번 틀리면 길을 벗어나 돌아오지 못하고, 그때부터 스텝마다 비용 1을
                    낸다. Expert의 비용은 0이다. <InlineMath math="t"/>스텝 뒤에 길을 벗어나 있을 확률은{" "}
                    <InlineMath math="1 - (1 - \varepsilon)^t"/>이므로 비용의 기댓값은 다음과 같다.
                </p>}
            />
            <BlockMath math="J(\pi) = \sum_{t=1}^{T} \big( 1 - (1 - \varepsilon)^t \big) \;\approx\; \varepsilon\, \frac{T (T + 1)}{2} \quad \text{for } \varepsilon T \ll 1"/>
            <Terms items={[
                ["J(\\pi)", t("expected total cost of the learner", "학습한 정책의 총비용의 기댓값")],
                ["T", t("length of an episode", "episode의 길이")],
                ["\\varepsilon", t("probability of a mistake in a state on the path", "길 위의 상태에서 틀릴 확률")],
                ["(1 - \\varepsilon)^t", t("probability of no mistake in t steps", "t스텝 동안 한 번도 틀리지 않을 확률")],
            ]}/>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th><T en={<><InlineMath math="T"/>, with <InlineMath math="\varepsilon = 0.01"/></>} ko={<><InlineMath math="T"/> (<InlineMath math="\varepsilon = 0.01"/>)</>}/></th><th>{t("Cost, no way back", "돌아올 수 없을 때의 비용")}</th><th><T en={<>Bound <InlineMath math="T^2 \varepsilon"/></>} ko={<>상한 <InlineMath math="T^2 \varepsilon"/></>}/></th><th><T en={<>Cost if each mistake costs one step, <InlineMath math="T \varepsilon"/></>} ko={<>틀릴 때마다 한 스텝만 손해를 볼 때, <InlineMath math="T \varepsilon"/></>}/></th></tr></thead>
                    <tbody>
                    <tr><td>10</td><td>0.53</td><td>1</td><td>0.1</td></tr>
                    <tr><td>30</td><td>4.23</td><td>9</td><td>0.3</td></tr>
                    <tr><td>100</td><td>37.2</td><td>100</td><td>1</td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    An accuracy of 99% on the expert's states looks excellent and still loses 37 of 100 steps. The last
                    column is the cost if the policy knows how to return at once. The difference between the two columns
                    lies entirely in states that behavior cloning never sees. A validation error on held-out expert data
                    cannot detect it.
                </p>}
                ko={<p>
                    Expert가 들른 상태에서 99% 정확하면 아주 좋아 보이지만, 100스텝 가운데 37스텝에서 비용을 낸다. 마지막 열은 정책이 곧바로 돌아올 줄 알 때의 비용이다. 두 열의 차이는
                    모두 behavior cloning이 한 번도 보지 못하는 상태에서 생긴다. 따로 남겨 둔 expert 데이터로 validation error를 재도 이 차이는 드러나지 않는다.
                </p>}
            />

            <h2>{t("The Guarantee of DAgger", "DAgger의 보장")}</h2>
            <T
                en={<p>
                    Training on the learner's own states changes the bound from quadratic to linear, under a condition on
                    the task. Let <InlineMath math="Q^*_{k}(s, a)"/> be the expected cost of taking <InlineMath math="a"/>{" "}
                    in <InlineMath math="s"/> and then following the expert, with <InlineMath math="k"/> steps left in
                    total. Suppose that one wrong action costs at most <InlineMath math="u"/> in the long run:{" "}
                    <InlineMath math="Q^*_k(s, a) - Q^*_k(s, \pi^*(s)) \le u"/> for all <InlineMath math="s"/>,{" "}
                    <InlineMath math="a"/>, <InlineMath math="k"/>. If <InlineMath math="\bar\varepsilon"/> is the average
                    probability of a mistake on the states of the <strong>learner</strong>, then
                </p>}
                ko={<p>
                    학습한 정책이 직접 들른 상태에서 학습하면, 과제가 한 가지 조건을 만족할 때 상한이 이차에서 일차로 바뀐다. <InlineMath math="s"/>에서{" "}
                    <InlineMath math="a"/>를 하고 그 뒤로 expert를 따를 때, 남은 스텝이 모두 <InlineMath math="k"/>개이면 비용의 기댓값을{" "}
                    <InlineMath math="Q^*_{k}(s, a)"/>라고 하자. 잘못된 행동 하나가 끼치는 손해가 길게 보아 <InlineMath math="u"/> 이하라고 가정한다. 즉 모든{" "}
                    <InlineMath math="s"/>, <InlineMath math="a"/>, <InlineMath math="k"/>에서{" "}
                    <InlineMath math="Q^*_k(s, a) - Q^*_k(s, \pi^*(s)) \le u"/>다. <strong>학습한 정책</strong>이 들른 상태에서 틀릴 확률의
                    평균을 <InlineMath math="\bar\varepsilon"/>이라고 하면 다음이 성립한다.
                </p>}
            />
            <BlockMath math="J(\pi) \;\le\; J(\pi^*) + u\, T\, \bar\varepsilon, \qquad \bar\varepsilon = \frac1T \sum_{t=1}^{T} \Pr_{s \sim d^t_\pi}\big[\pi(s) \ne \pi^*(s)\big]"/>
            <Terms items={[
                ["J(\\pi), J(\\pi^*)", t("expected total cost of learner and expert", "학습한 정책과 expert의 총비용의 기댓값")],
                ["u", <T en={<><strong>new term</strong>: largest long-run cost of one deviation</>} ko={<><strong>새로 추가된 항</strong>. 한 번 벗어났을 때 길게 보아 생기는 최대 손해</>}/>],
                ["T", t("length of an episode", "episode의 길이")],
                ["\\bar\\varepsilon", <T en={<><strong>new term</strong>: rate of mistakes on the states that the learner visits</>} ko={<><strong>새로 추가된 항</strong>. 학습한 정책이 들르는 상태에서 틀리는 비율</>}/>],
                ["d^t_\\pi", t("distribution of the learner's state at step t", "t번째 스텝에서 학습한 정책의 상태 분포")],
            ]}/>

            <Proof title={t("The linear bound", "일차 상한의 증명")}>
                <T
                    en={<p>
                        <strong>Step 1.</strong> Let <InlineMath math="J_t"/> be the expected cost of following{" "}
                        <InlineMath math="\pi"/> for the first <InlineMath math="t"/> steps and the expert for the remaining
                        ones. Then <InlineMath math="J_0 = J(\pi^*)"/> and <InlineMath math="J_T = J(\pi)"/>, and the
                        difference telescopes:
                    </p>}
                    ko={<p>
                        <strong>1단계.</strong> 처음 <InlineMath math="t"/>스텝은 <InlineMath math="\pi"/>를, 나머지는 expert를 따를 때의 비용의
                        기댓값을 <InlineMath math="J_t"/>라고 하자. <InlineMath math="J_0 = J(\pi^*)"/>이고{" "}
                        <InlineMath math="J_T = J(\pi)"/>이므로 차이는 다음과 같이 이웃한 항의 합으로 쓸 수 있다.
                    </p>}
                />
                <BlockMath math="J(\pi) - J(\pi^*) = \sum_{t=1}^{T} (J_t - J_{t-1}) = \sum_{t=1}^{T} \mathbb{E}_{s \sim d^t_\pi}\big[ Q^*_{T-t+1}(s, \pi(s)) - Q^*_{T-t+1}(s, \pi^*(s)) \big]"/>
                <Terms items={[
                    ["J_t", t("cost when the expert takes over after t steps", "t스텝 뒤에 expert가 넘겨받을 때의 비용")],
                    ["Q^*_{T-t+1}", t("cost-to-go of the expert with T − t + 1 steps left", "남은 스텝이 T − t + 1개일 때 expert를 따르는 비용")],
                    ["d^t_\\pi", t("distribution of the learner's state at step t", "t번째 스텝에서 학습한 정책의 상태 분포")],
                    ["\\pi(s), \\pi^*(s)", t("actions of learner and expert", "학습한 정책의 행동과 expert의 행동")],
                ]}/>
                <T
                    en={<>
                        <p>
                            The two policies behind <InlineMath math="J_t"/> and <InlineMath math="J_{t-1}"/> agree in the first{" "}
                            <InlineMath math="t - 1"/> steps and after step <InlineMath math="t"/>. They differ only in the
                            action of step <InlineMath math="t"/>, which gives the second equality.
                        </p>
                        <p>
                            <strong>Step 2.</strong> The bracket is 0 where the actions agree and at most <InlineMath math="u"/>{" "}
                            elsewhere. Its expectation is at most{" "}
                            <InlineMath math="u \Pr_{s \sim d^t_\pi}[\pi(s) \ne \pi^*(s)]"/>. Summing over{" "}
                            <InlineMath math="t"/> gives <InlineMath math="u\, T\, \bar\varepsilon"/>.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="J_t"/>와 <InlineMath math="J_{t-1}"/>의 두 정책은 처음 <InlineMath math="t - 1"/>스텝과{" "}
                            <InlineMath math="t"/>번째 스텝 이후에 똑같이 행동한다. 다른 것은 <InlineMath math="t"/>번째 스텝의 행동 하나뿐이고, 여기에서 두 번째 등식이
                            나온다.
                        </p>
                        <p>
                            <strong>2단계.</strong> 괄호 안의 값은 두 행동이 같으면 0이고 다르면 <InlineMath math="u"/> 이하다. 따라서 기댓값은{" "}
                            <InlineMath math="u \Pr_{s \sim d^t_\pi}[\pi(s) \ne \pi^*(s)]"/> 이하이고, <InlineMath math="t"/>에 대해
                            더하면 <InlineMath math="u\, T\, \bar\varepsilon"/>이 된다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <T
                en={<>
                    <p>
                        In the example with the narrow path there is no way back, so <InlineMath math="u"/> is as large as{" "}
                        <InlineMath math="T"/> and the bound is quadratic again. DAgger does not help if a mistake cannot be
                        repaired. If the robot can return within a few steps, <InlineMath math="u"/> is a small constant.
                    </p>
                    <p>
                        It remains to bound <InlineMath math="\bar\varepsilon"/> for some policy that DAgger produces. This is
                        the role of the regret inequality above. The loss of the best round is at most the average loss over the
                        rounds, and the average is at most that of the best fixed policy plus the regret:
                    </p>
                </>}
                ko={<>
                    <p>
                        좁은 길의 예에서는 돌아올 방법이 없으므로 <InlineMath math="u"/>가 <InlineMath math="T"/>만큼 크고 상한은 다시 이차가 된다. 실수를 되돌릴 수 없는
                        과제에서는 DAgger도 도움이 되지 않는다. 로봇이 몇 스텝 안에 돌아올 수 있으면 <InlineMath math="u"/>는 작은 상수다.
                    </p>
                    <p>
                        이제 DAgger가 만든 정책 가운데 하나에 대해 <InlineMath math="\bar\varepsilon"/>의 상한을 구하면 된다. 여기에 위의 regret 부등식을 쓴다. 가장
                        좋은 round의 손실은 전체 round의 평균 이하이고, 그 평균은 고정된 정책 가운데 가장 좋은 것의 평균에 regret을 더한 값 이하다.
                    </p>
                </>}
            />
            <BlockMath math="\min_{i \le N} \ell_i(\pi_i) \;\le\; \frac1N \sum_{i=1}^{N} \ell_i(\pi_i) \;\le\; \varepsilon_N + \gamma_N, \qquad \varepsilon_N = \min_{\pi \in \Pi} \frac1N \sum_{i=1}^{N} \ell_i(\pi)"/>
            <Terms items={[
                ["\\ell_i(\\pi)", t("expected loss of π on the states visited by the policy of round i", "i번째 round의 정책이 들른 상태에서 π의 손실의 기댓값")],
                ["\\pi_i", t("policy that acts in round i", "i번째 round에서 행동하는 정책")],
                ["\\varepsilon_N", t("loss of the best single policy on all collected states", "모은 상태 전체에서 가장 좋은 정책 하나의 손실")],
                ["\\gamma_N", t("average regret, which goes to 0 as N grows", "평균 regret. N이 커지면 0으로 간다")],
                ["\\Pi", t("class of policies the network can represent", "신경망이 나타낼 수 있는 정책의 집합")],
            ]}/>
            <T
                en={<p>
                    The left side is measured on the states of <InlineMath math="\pi_i"/> itself. If the loss bounds the
                    probability of a mistake, the best of the policies satisfies{" "}
                    <InlineMath math="J(\pi) \le J(\pi^*) + u\, T\, (\varepsilon_N + \gamma_N)"/>. Two conditions deserve
                    attention. The network must be able to imitate the expert on all collected states, otherwise{" "}
                    <InlineMath math="\varepsilon_N"/> is large. The statement concerns the best policy, which has to be
                    found by evaluation, and not necessarily the last one.
                </p>}
                ko={<p>
                    왼쪽은 <InlineMath math="\pi_i"/> 자신이 들른 상태에서 잰 손실이다. 이 손실이 틀릴 확률의 상한이라면 가장 좋은 정책은{" "}
                    <InlineMath math="J(\pi) \le J(\pi^*) + u\, T\, (\varepsilon_N + \gamma_N)"/>을 만족한다. 주의할 조건이 두 가지 있다.
                    신경망이 모은 상태 전체에서 expert를 따라 할 수 있어야 하고, 그렇지 않으면 <InlineMath math="\varepsilon_N"/>이 크다. 그리고 이 결과는 마지막 정책이
                    아니라 가장 좋은 정책에 대한 것이므로, 평가를 해서 골라야 한다.
                </p>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Cannot beat the expert by design.</strong> There is no reward in the objective, so good and bad
                        demonstrations are copied alike. Offline RL starts from this limitation.</li>
                    <li><strong>DAgger needs an expert during training.</strong> It must label states chosen by the learner. This is easy
                        with a planner as the expert and hard with a human, who cannot feel the effect of the commands they
                        write down.</li>
                    <li><strong>DAgger runs an unfinished policy.</strong> On a real robot the early rounds need a human supervisor. The paper lets the expert act with a decreasing probability. Here the expert acts in the first episode and the learner in all others.</li>
                    <li><strong>Cost</strong>: supervised learning, one forward and backward pass per minibatch. The data grows
                        by one label per environment step, <InlineMath math="O(NT)"/> labels in total.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Expert를 넘어서도록 만들어지지 않았다.</strong> Objective에 보상이 없어서 좋은 demonstration과 나쁜 demonstration을 똑같이
                        따라 한다. Offline RL은 이 한계를 다룬다.</li>
                    <li><strong>DAgger에는 언제든 물어볼 수 있는 expert가 필요하다.</strong> 학습한 정책이 고른 상태마다 답을 적어야
                        한다. Planner가 expert라면 쉽지만 사람이라면 어렵다. 자기가 적은 명령의 결과를 몸으로 느낄 수 없기 때문이다.</li>
                    <li><strong>DAgger는 학습이 끝나지 않은 정책을 실행한다.</strong> 실제 로봇이라면 초반에 안전 요원이 있어야 한다. 원
                        논문은 expert가 행동하는 확률을 차츰 줄여 간다. 여기서는 첫 episode만 expert를 실행하고 나머지는 모두 학습한 정책을 실행한다.</li>
                    <li><strong>비용</strong>은 supervised learning과 같아서, minibatch마다 forward pass와 backward pass를 한 번씩 한다. Label은 한 스텝에
                        하나씩 늘어 모두 <InlineMath math="O(NT)"/>개다.</li>
                </ul>}
            />
            <h3>{t("Other remedies and causes of failure", "다른 해결책과 실패 원인")}</h3>
            <T
                en={<>
                    <p>
                        The mismatch can also be reduced without letting the learner drive. DART (Laskey et al., 2017) adds
                        noise to the commands of the expert while demonstrations are recorded. The expert then has to correct
                        small deviations, and the data contain states beside the path together with the recovery. In the bound
                        this lowers the error rate where the learner is likely to go. A robot that is steered by hand can be
                        treated the same way, by starting demonstrations from displaced positions.
                    </p>
                    <p>
                        Another failure is independent of the horizon. If the input contains a variable that is correlated with
                        the expert's action but does not cause it, the network may rely on it. De Haan et al. (2019) study this
                        effect and show that more input information can make the imitator worse. Past actions are a typical
                        example: the expert's last command predicts the next one well on recorded data, but at run time the
                        input is the learner's own last command. A low training loss together with poor driving is a sign of
                        this problem as well as of compounding error. Measuring the loss on the learner's states, as in the
                        demo, helps to find the cause.
                    </p>
                </>}
                ko={<>
                    <p>
                        학습한 정책이 직접 움직이게 하지 않고도 분포의 차이를 줄일 수 있다. DART(Laskey et al., 2017)는 demonstration을 기록하는 동안 expert의 명령에
                        noise를 더한다. 그러면 expert가 작은 이탈을 바로잡아야 하므로, 길옆의 상태와 거기서 돌아오는 행동이 데이터에 들어간다. 위의 상한으로 보면, 학습한 정책이 갈 만한 곳에서
                        틀릴 확률이 낮아진다. 사람이 손으로 로봇을 움직일 때는 조금 벗어난 위치에서 demonstration을 시작하면 같은 효과를 얻는다.
                    </p>
                    <p>
                        Horizon과 관계없는 실패도 있다. Expert의 행동과 상관은 있지만 원인은 아닌 변수가 입력에 들어 있으면 신경망이 그 변수에 의존할 수 있다. De Haan et
                        al.(2019)은 이 현상을 연구해, 입력에 정보를 더 넣었을 때 결과가 오히려 나빠질 수 있음을 보였다. 지난 행동이 대표적인 예다. 기록된 데이터에서는 expert의 직전 명령이
                        다음 명령을 잘 예측하지만, 실행할 때 입력으로 들어오는 것은 학습한 정책 자신의 직전 명령이다. 학습 손실은 낮은데 실제 주행이 나쁘다면 compounding error뿐 아니라 이
                        문제도 의심해야 한다. 데모에서처럼 학습한 정책이 들른 상태에서 손실을 재 보면 원인을 찾는 데 도움이 된다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Both methods share the same loop and use the same number of labelled episodes. They differ in which policy acts.
                </p>}
                ko={<p>
                    두 방법은 같은 루프를 쓰고, label을 붙이는 episode 수도 같다. 환경에서 실행하는 정책만 다르다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Choose the acting policy. An untrained learner visits nothing useful, so DAgger also starts with the expert.</li>
                    <li>The label is always the action of the expert, even when the learner acts. Storing the learner's own
                        action is a common bug: the policy then learns to repeat its mistakes.</li>
                    <li>Train on all data, old and new. Training on the newest episode alone forgets the earlier states and
                        loses the no-regret argument.</li>
                    <li>A squared error, the Gaussian likelihood from above. The step size decays over the run.</li>
                </ol>}
                ko={<ol>
                    <li>실행할 정책을 정한다. 학습하지 않은 정책은 쓸 만한 상태에 가지 못하므로 DAgger도 첫 episode에는 expert를 실행한다.</li>
                    <li>학습한 정책을 실행하더라도 label은 언제나 expert의 행동이다. 정책이 실제로 한 행동을 저장하는 버그가 흔하다.
                        그러면 자기 실수를 되풀이하도록 배운다.</li>
                    <li>예전 데이터와 새 데이터를 모두 써서 학습한다. 가장 최근 episode만 쓰면 앞에서 본 상태를 잊고, no-regret 논증도
                        성립하지 않는다.</li>
                    <li>위에서 본 Gaussian likelihood, 곧 제곱 오차를 쓴다. Step size는 학습이 진행될수록 줄인다.</li>
                </ol>}
            />

            <Proof title={t("The quadratic bound for behavior cloning", "Behavior cloning의 T² bound")}>
                <T
                    en={<>
                        <p>
                            Assume a deterministic expert, costs in [0, 1], and let <InlineMath math="\varepsilon_t"/> be the
                            probability that the learner disagrees with the expert at step <InlineMath math="t"/> when the state
                            comes from the expert's trajectory, so <InlineMath math="\varepsilon = \frac1T \sum_t \varepsilon_t"/>.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Let expert and learner start in the same state and share the randomness of
                            the environment. Until the learner's first mistake both are in the same state. A first mistake at step{" "}
                            <InlineMath math="i"/> therefore happens in a state of the expert, with probability at most{" "}
                            <InlineMath math="\varepsilon_i"/>. The union bound gives
                        </p>
                        <BlockMath math="\Pr[\text{a mistake happened by step } t] \;\le\; \sum_{i=1}^{t} \varepsilon_i"/>
                        <Terms items={[
                            ["t", "current step"],
                            ["\\varepsilon_i", "probability of a mistake at step i on the expert's trajectory"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Without a mistake, the learner pays exactly what the expert pays at step{" "}
                            <InlineMath math="t"/>. After one, it pays at most 1 more:
                        </p>
                        <BlockMath math="c_t(\pi) \;\le\; c_t(\pi^*) + \sum_{i=1}^{t} \varepsilon_i"/>
                        <Terms items={[
                            ["c_t(\\pi), c_t(\\pi^*)", "expected cost of learner and expert at step t"],
                            ["\\varepsilon_i", "probability of a mistake at step i on the expert's trajectory"],
                        ]}/>
                        <p><strong>Step 3.</strong> Sum over the episode. The error of step <InlineMath math="i"/> is counted in
                            every later step:</p>
                        <BlockMath math="J(\pi) \le J(\pi^*) + \sum_{t=1}^{T} \sum_{i=1}^{t} \varepsilon_i = J(\pi^*) + \sum_{i=1}^{T} (T - i + 1)\,\varepsilon_i \le J(\pi^*) + T^2 \varepsilon"/>
                        <Terms items={[
                            ["J", "total cost over the episode"],
                            ["T - i + 1", "number of steps that follow a mistake at step i, itself included"],
                            ["\\varepsilon", "average of the error probabilities"],
                            ["T", "length of the episode"],
                        ]}/>
                        <p>
                            If the learner can recover from a mistake within a few steps, the inner sum stops early and the bound
                            becomes linear in <InlineMath math="T"/>. DAgger supplies the data from which recovery can be
                            learned. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Expert는 deterministic하고 비용은 [0, 1] 안에 있다고 가정한다. expert의 trajectory에서 나온 상태에서 학습한
                            정책이 <InlineMath math="t"/>번째 스텝에 expert와 다르게 행동할 확률을 <InlineMath math="\varepsilon_t"/>라고
                            하자. 그러면 <InlineMath math="\varepsilon = \frac1T \sum_t \varepsilon_t"/>다.
                        </p>
                        <p>
                            <strong>1단계.</strong> Expert와 학습한 정책을 같은 상태에서 출발시키고 환경의 난수도 똑같이 준다. 처음
                            실수하기 전까지 둘은 같은 상태에 있다. 따라서 첫 실수가 <InlineMath math="i"/>번째 스텝에 일어난다면 그
                            상태는 expert의 상태이고, 확률은 <InlineMath math="\varepsilon_i"/>를 넘지 않는다. Union bound를 쓰면
                            다음과 같다.
                        </p>
                        <BlockMath math="\Pr[\text{a mistake happened by step } t] \;\le\; \sum_{i=1}^{t} \varepsilon_i"/>
                        <Terms items={[
                            ["\\Pr[\\cdot]", "t번째 스텝까지 한 번이라도 실수했을 확률"],
                            ["\\varepsilon_i", "expert의 trajectory 위에서 i번째 스텝에 실수할 확률"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 실수한 적이 없으면 <InlineMath math="t"/>번째 스텝의 비용은 expert와 같다. 실수한
                            뒤라면 많아야 1만큼 더 든다.
                        </p>
                        <BlockMath math="c_t(\pi) \;\le\; c_t(\pi^*) + \sum_{i=1}^{t} \varepsilon_i"/>
                        <Terms items={[
                            ["c_t(\\pi), c_t(\\pi^*)", "학습한 정책과 expert가 t번째 스텝에 치르는 비용의 기댓값"],
                            ["\\varepsilon_i", "expert의 trajectory 위에서 i번째 스텝에 실수할 확률"],
                        ]}/>
                        <p><strong>3단계.</strong> Episode 전체에 대해 더한다. <InlineMath math="i"/>번째 스텝의 오류는 그 뒤의 모든
                            스텝에서 다시 세어진다.</p>
                        <BlockMath math="J(\pi) \le J(\pi^*) + \sum_{t=1}^{T} \sum_{i=1}^{t} \varepsilon_i = J(\pi^*) + \sum_{i=1}^{T} (T - i + 1)\,\varepsilon_i \le J(\pi^*) + T^2 \varepsilon"/>
                        <Terms items={[
                            ["J", "episode 전체의 비용"],
                            ["T - i + 1", "i번째 스텝을 포함해 그 뒤에 남은 스텝 수"],
                            ["\\varepsilon", "실수할 확률의 평균"],
                            ["T", "episode의 길이"],
                        ]}/>
                        <p>
                            실수한 뒤 몇 스텝 안에 제자리로 돌아올 수 있다면 안쪽 합이 일찍 끊기고 bound는{" "}
                            <InlineMath math="T"/>에 비례한다. 돌아오는 법을 배우는 데 필요한 데이터를 DAgger가 모아 준다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        A robot leaves the dock in the lower left corner and has to reach the green circle. The expert is a script
                        that heads for the goal and slides along the tangent of any obstacle in its way, leaving a gap of 12 cm.
                        After each episode the policy starts from 40 fixed starting points, 12 of which are drawn. The right-hand chart shows the squared error to the expert's action on two sets of states: those the expert visits and those the policy visits itself.
                    </p>
                    <p>
                        With behavior cloning the second error is several times higher than the first for most of the run. This is the effect of the distribution mismatch. Turn on <code>dagger</code> to let the policy act. The first
                        few rounds are often worse, since a poor policy collects the data, and then the success rate usually climbs
                        above the old curve. Behavior cloning catches up partly as the number of demonstrations grows.
                        A larger <code>clearance</code> tolerates more error and makes the task easier for both.
                    </p>
                </>}
                ko={<>
                    <p>
                        로봇이 왼쪽 아래 구석을 떠나 초록색 원까지 가야 한다. Expert는 목표를 향해 가다가 장애물이 막으면 접선을 따라
                        비켜 가는 스크립트이고, 장애물과 12 cm만 떨어져 지나간다. Episode가 끝날 때마다 정책은 정해진 출발점 40곳에서
                        달린다. 그림에는 그중 12개를 그렸다. 오른쪽 그래프는 expert의 행동과의 제곱 오차를 두 종류의 상태에서 잰 것이다. 하나는
                        expert가 들르는 상태이고 다른 하나는 정책이 스스로 들르는 상태다.
                    </p>
                    <p>
                        Behavior cloning에서는 학습하는 동안 대체로 두 번째 오차가 첫 번째의 몇 배다. 분포가 어긋난 정도가 이 차이로 나타난다.
                        <code>dagger</code>를 켜면 학습한 정책을 직접 실행해 데이터를 모은다. 서툰 정책이 데이터를 모으는 초반 몇 라운드는 오히려
                        나쁠 때가 많다. 그 뒤로는 대체로 성공률이 이전 곡선보다 높아진다. Behavior cloning도 demonstration이 늘어나면 어느 정도
                        따라온다. <code>clearance</code>를 키우면 오차에 여유가 생겨 두 방법 모두 쉬워진다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="behavior_cloning" fps={2}
                label={t("Imitating a scripted expert", "스크립트로 짠 expert 따라 하기")}
                xLabel={{en: "labelled episodes", ko: "label을 붙인 episode"}}
                controls={[
                    {name: "dagger", values: [false, true]},
                    {name: "clearance", values: [0.12, 0.25, 0.4]},
                    {name: "updates", values: [100, 300]},
                ]}
                charts={[
                    {
                        title: {en: "Success rate over 40 starts", ko: "출발점 40곳의 성공률"}, smooth: 3, yRange: [0, 1.05],
                        series: [{metric: "success", label: {en: "success", ko: "성공률"}}],
                    },
                    {
                        title: {en: "Squared error to the expert", ko: "expert와의 제곱 오차"}, yRange: [0, 0.2],
                        series: [
                            {metric: "learner_state_error", label: {en: "states visited by the policy", ko: "정책이 들른 상태"}},
                            {metric: "expert_state_error", label: {en: "states visited by the expert", ko: "expert가 들른 상태"}},
                        ],
                    },
                ]}
                scene={(props) => <ImitationScene {...props}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The scripted expert, the evaluation rollouts, and the datasets used by the other pages are in{" "}
                    <code>offline/common</code>.
                </p>}
                ko={<p>
                    스크립트 expert와 evaluation rollout, 다른 페이지에서도 쓰는 데이터 생성 코드는 <code>offline/common</code>에 있다.
                </p>}
            />
            <Source section="offline" slug="behavior_cloning" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    D. A. Pomerleau,{" "}
                    <a href="https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html"
                       target="_blank" rel="noopener noreferrer">
                        <em>ALVINN: An Autonomous Land Vehicle in a Neural Network</em></a>, NeurIPS 1988.
                </li>
                <li>
                    S. Ross, J. A. Bagnell,{" "}
                    <a href="https://proceedings.mlr.press/v9/ross10a.html" target="_blank" rel="noopener noreferrer">
                        <em>Efficient Reductions for Imitation Learning</em></a>, AISTATS 2010.
                </li>
                <li>
                    S. Ross, G. J. Gordon, J. A. Bagnell,{" "}
                    <a href="https://arxiv.org/abs/1011.0686" target="_blank" rel="noopener noreferrer">
                        <em>A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning</em></a>,
                    AISTATS 2011.
                </li>
                <li>
                    M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg,{" "}
                    <a href="https://arxiv.org/abs/1703.09327" target="_blank" rel="noopener noreferrer">
                        <em>DART: Noise Injection for Robust Imitation Learning</em></a>, CoRL 2017.
                </li>
                <li>
                    P. de Haan, D. Jayaraman, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/1905.11979" target="_blank" rel="noopener noreferrer">
                        <em>Causal Confusion in Imitation Learning</em></a>, NeurIPS 2019.
                </li>
            </ul>
        </>
    )
}

export default BehaviorCloningPage
