import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {NarrowGapScene, ReturnDistribution} from "../../components/lab/scenes_value_based";
import python from "../../../../python/rl/value_based/qr_dqn.py?raw";
import typescript from "../../libs/rl/algorithms/value_based/qr_dqn.ts?raw";

const PSEUDOCODE = `the network outputs N quantiles for every action: theta[s, a, 1..N]
tau_i = (i - 0.5) / N
for each environment step:
    a = argmax of the mean over i of theta[s, a, i], or random with probability epsilon   # 1
    store the transition;  sample a minibatch
    for each sampled (s, a, r, s', terminated):
        a* = argmax of the mean over j of theta_target[s', a', j]                         # 2
        y_j = r + gamma * theta_target[s', a*, j]   (y_j = r if terminated)               # 3
        loss = sum over i, mean over j of
               |tau_i - 1{y_j < theta_i}| * Huber(y_j - theta_i) / kappa                  # 4
    one Adam step;  every C updates: theta_target = theta`

const QrDqnPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    DQN predicts the mean return of an action. A robot that reaches the goal nine times out of ten and falls into a
                    pit once has the same mean as one that always takes a slow route of equal average cost, but they are not equally
                    acceptable. Distributional reinforcement learning predicts the whole probability distribution of the return.
                    This page derives the distributional Bellman operator and QR-DQN (Dabney et al., 2018), which represents the
                    distribution by its quantiles.
                </p>}
                ko={<p>
                    DQN은 어떤 행동의 return을 평균 하나로 예측한다. 열 번 중 아홉 번은 목표에 도착하고 한 번은 구덩이에 빠지는 로봇과,
                    느리지만 안전한 길로만 다니는 로봇의 평균 return이 같을 수 있다. 그렇다고 둘을 똑같이 받아들일 수는 없다.
                    Distributional reinforcement learning은 return의 확률분포 전체를 예측한다. 이 페이지는 distributional Bellman
                    operator를 유도하고, 분포를 quantile로 나타내는 QR-DQN(Dabney et al., 2018)을 다룬다.
                </p>}
            />

            <h2>{t("Distributional Bellman Operator", "Distributional Bellman operator")}</h2>
            <T
                en={<>
                    <p>
                        Let <InlineMath math="Z^\pi(s, a)"/> be the return itself, a random variable. Its mean is the usual{" "}
                        <InlineMath math="Q^\pi(s, a)"/>. The return after one step is the reward plus the discounted return from the
                        next state, so the two sides below have the same distribution:
                    </p>
                    <BlockMath math="Z^\pi(s, a) \;\overset{D}{=}\; R + \gamma\, Z^\pi(S', A'), \qquad A' \sim \pi(\cdot \mid S')"/>
                    <Terms items={[
                        ["Z^\\pi(s, a)", <><strong>new term</strong>: random return after taking a in s and then following pi</>],
                        ["\\overset{D}{=}", "equal in distribution, not equal for each outcome"],
                        ["R, S', A'", "random reward, next state and next action"],
                        ["\\gamma", "discount factor"],
                        ["\\pi", "policy"],
                    ]}/>
                    <p>
                        Read as an assignment, the right side is an operator <InlineMath math="T^\pi"/> that maps one collection of
                        distributions to another. It scales each distribution by <InlineMath math="\gamma"/>, shifts it by the
                        reward, and mixes over the possible next states. To show that repeated application converges, we need a
                        distance between distributions. The <InlineMath math="p"/>-Wasserstein distance compares quantile functions,
                        and its maximal form takes the worst state and action:
                    </p>
                    <BlockMath math="\begin{gathered} W_p(U, V) = \Big(\int_0^1 \big|F_U^{-1}(\tau) - F_V^{-1}(\tau)\big|^p\, d\tau\Big)^{1/p} \\[4pt] \bar d_p(Z_1, Z_2) = \sup_{s, a} W_p\big(Z_1(s,a), Z_2(s,a)\big), \qquad \bar d_p(T^\pi Z_1, T^\pi Z_2) \le \gamma\, \bar d_p(Z_1, Z_2) \end{gathered}"/>
                    <Terms items={[
                        ["W_p", "p-Wasserstein distance, 1 ≤ p < ∞"],
                        ["F_U^{-1}(\\tau)", "quantile function: the value that U stays below with probability tau"],
                        ["\\bar d_p", <><strong>new term</strong>: largest distance over all states and actions</>],
                        ["Z_1, Z_2", "two arbitrary collections of return distributions with finite p-th moments"],
                        ["T^\\pi", "distributional Bellman operator of the policy pi"],
                        ["\\gamma", "discount factor, below 1"],
                    ]}/>
                    <p>
                        So <InlineMath math="T^\pi"/> is a contraction, and <InlineMath math="Z^\pi"/> is its only fixed point
                        (Bellemare et al., 2017). This holds for <strong>evaluating a fixed policy</strong>. The control operator,
                        which acts greedily with respect to the mean, is not a contraction in any metric between distributions. The means
                        still converge to <InlineMath math="Q^*"/>, but the distributions need not, for instance when two optimal actions
                        have equal means and different spreads.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="Z^\pi(s, a)"/>를 return 자체, 즉 확률변수라고 하자. 평균을 내면 늘 보던{" "}
                        <InlineMath math="Q^\pi(s, a)"/>가 된다. 한 스텝 뒤의 return은 보상에 다음 상태의 return을 discount해서 더한 것이므로 아래
                        두 변의 분포가 같다.
                    </p>
                    <BlockMath math="Z^\pi(s, a) \;\overset{D}{=}\; R + \gamma\, Z^\pi(S', A'), \qquad A' \sim \pi(\cdot \mid S')"/>
                    <Terms items={[
                        ["Z^\\pi(s, a)", <><strong>새로 추가된 항</strong>. s에서 a를 하고 그 뒤로 pi를 따를 때의 return(확률변수)</>],
                        ["\\overset{D}{=}", "분포가 같다는 뜻. 매번 같은 값이 나온다는 뜻이 아니다"],
                        ["R, S', A'", "보상, 다음 상태, 다음 행동(확률변수)"],
                        ["\\gamma", "discount factor"],
                        ["\\pi", "정책"],
                    ]}/>
                    <p>
                        우변을 대입으로 읽으면, 상태와 행동마다 하나씩 있는 분포들을 새 분포들로 바꾸는 operator{" "}
                        <InlineMath math="T^\pi"/>가 된다. 분포를 <InlineMath math="\gamma"/>배로 줄이고, 보상만큼 옮기고, 가능한 다음
                        상태들에 대해 섞는다. 되풀이하면 수렴한다는 것을 보이려면 분포 사이의 거리가 필요하다.{" "}
                        <InlineMath math="p"/>-Wasserstein 거리는 quantile function끼리 비교한다. 상태와 행동 중 가장 나쁜 경우를 택한
                        것이 아래의 <InlineMath math="\bar d_p"/>다.
                    </p>
                    <BlockMath math="\begin{gathered} W_p(U, V) = \Big(\int_0^1 \big|F_U^{-1}(\tau) - F_V^{-1}(\tau)\big|^p\, d\tau\Big)^{1/p} \\[4pt] \bar d_p(Z_1, Z_2) = \sup_{s, a} W_p\big(Z_1(s,a), Z_2(s,a)\big), \qquad \bar d_p(T^\pi Z_1, T^\pi Z_2) \le \gamma\, \bar d_p(Z_1, Z_2) \end{gathered}"/>
                    <Terms items={[
                        ["W_p", "p-Wasserstein 거리. 1 ≤ p < ∞"],
                        ["F_U^{-1}(\\tau)", "quantile function. U가 이 값 이하일 확률이 tau다"],
                        ["\\bar d_p", <><strong>새로 추가된 항</strong>. 모든 상태와 행동 중 가장 큰 거리</>],
                        ["Z_1, Z_2", "p-th moment가 유한한 임의의 return 분포들"],
                        ["T^\\pi", "정책 pi의 distributional Bellman operator"],
                        ["\\gamma", "discount factor. 1보다 작다"],
                    ]}/>
                    <p>
                        따라서 <InlineMath math="T^\pi"/>는 contraction이고 fixed point는 <InlineMath math="Z^\pi"/> 하나뿐이다(Bellemare
                        et al., 2017). 이 결과는 <strong>고정된 정책을 평가할 때</strong>만 성립한다. 평균이 가장 큰 행동을 고르는 control
                        operator는 분포 사이의 어떤 거리로도 contraction이 아니다. 평균은 여전히 <InlineMath math="Q^*"/>로 수렴하지만
                        분포는 수렴하지 않을 수 있다. 평균이 같고 퍼진 정도가 다른 optimal action이 둘 있는 경우가 그렇다.
                    </p>
                </>}
            />

            <h2>{t("Categorical and Quantile Representations", "Categorical 표현과 quantile 표현")}</h2>
            <T
                en={<>
                    <p>
                        A network cannot output an arbitrary distribution. <strong>C51</strong> (Bellemare et al., 2017) fixes 51
                        evenly spaced return values and learns their probabilities with a softmax. The Bellman target falls between
                        these values, so its mass is split between the two neighbours, and the loss is the cross-entropy. The range of
                        returns has to be chosen beforehand. The theory above is about the Wasserstein distance, but its gradient
                        estimated from samples is biased, so C51 minimizes a KL divergence instead.
                    </p>
                    <p>
                        <strong>QR-DQN</strong> turns this around. The probabilities are fixed at <InlineMath math="1/N"/>, and the
                        network learns the locations:
                    </p>
                    <BlockMath math="Z_\theta(s, a) = \frac{1}{N} \sum_{i=1}^{N} \delta_{\theta_i(s, a)}, \qquad \hat\tau_i = \frac{2i - 1}{2N}, \qquad Q(s, a) = \frac{1}{N} \sum_{i=1}^{N} \theta_i(s, a)"/>
                    <Terms items={[
                        ["\\theta_i(s, a)", <><strong>new term</strong>: i-th output for action a, an estimate of one quantile of the return</>],
                        ["\\delta_x", "distribution with all its mass at x"],
                        ["N", "number of quantiles"],
                        ["\\hat\\tau_i", "level of the i-th quantile, the middle of the i-th slice of [0, 1]"],
                        ["Q(s, a)", "mean, used to choose actions"],
                    ]}/>
                    <p>
                        Among all distributions with <InlineMath math="N"/> equal atoms, the one closest to a given distribution in{" "}
                        <InlineMath math="W_1"/> places them at the quantiles of the levels <InlineMath math="\hat\tau_i"/> (Dabney et
                        al., 2018, lemma 2). Quantiles can be learned from samples without bias, and that is what makes the approach
                        practical. No range has to be chosen.
                    </p>
                </>}
                ko={<>
                    <p>
                        신경망이 임의의 분포를 그대로 출력할 수는 없다. <strong>C51</strong>(Bellemare et al., 2017)은 일정한 간격으로 놓은
                        return 값 51개를 고정하고 각각의 확률을 softmax로 학습한다. Bellman target은 이 값들 사이에 떨어지므로 확률을 양쪽
                        이웃에 나눠 준 뒤 cross-entropy를 손실로 쓴다. Return의 범위는 미리 정해야 한다. 위의 이론은 Wasserstein 거리에
                        대한 것이지만, sample로 추정한 Wasserstein 거리의 기울기에는 편향이 있다. 그래서 C51은 KL divergence를 줄인다.
                    </p>
                    <p>
                        <strong>QR-DQN</strong>은 반대로 확률을 <InlineMath math="1/N"/>로 고정하고 위치를 학습한다.
                    </p>
                    <BlockMath math="Z_\theta(s, a) = \frac{1}{N} \sum_{i=1}^{N} \delta_{\theta_i(s, a)}, \qquad \hat\tau_i = \frac{2i - 1}{2N}, \qquad Q(s, a) = \frac{1}{N} \sum_{i=1}^{N} \theta_i(s, a)"/>
                    <Terms items={[
                        ["\\theta_i(s, a)", <><strong>새로 추가된 항</strong>. 행동 a에 대한 i번째 출력. Return의 quantile 하나를 추정한다</>],
                        ["\\delta_x", "확률이 모두 x에 모인 분포"],
                        ["N", "quantile의 개수"],
                        ["\\hat\\tau_i", "i번째 quantile의 수준. [0, 1]을 N등분한 i번째 구간의 가운데다"],
                        ["Q(s, a)", "평균. 행동을 고를 때 쓴다"],
                    ]}/>
                    <p>
                        확률이 같은 점 <InlineMath math="N"/>개로 만든 분포 중 주어진 분포와 <InlineMath math="W_1"/> 거리가 가장 가까운
                        것은 점들을 수준 <InlineMath math="\hat\tau_i"/>의 quantile에 놓은 분포다(Dabney et al., 2018, lemma 2).
                        Quantile은 sample만으로 편향 없이 학습할 수 있어서 이 방법이 실제로 쓸 만하다. Return의 범위를 정할 필요도 없다.
                    </p>
                </>}
            />

            <h2>{t("Quantile Regression and the Quantile Huber Loss", "Quantile regression과 quantile Huber loss")}</h2>
            <T
                en={<>
                    <p>
                        The mean minimizes the squared error. The <InlineMath math="\tau"/>-quantile minimizes an absolute error with
                        unequal weights for the two sides:
                    </p>
                    <BlockMath math="\rho_\tau(u) = u\,\big(\tau - \mathbf{1}\{u < 0\}\big), \qquad \frac{d}{d\theta}\, \mathbb{E}\big[\rho_\tau(Y - \theta)\big] = F_Y(\theta) - \tau"/>
                    <Terms items={[
                        ["\\rho_\\tau(u)", <><strong>new term</strong>: quantile regression loss for the error u</>],
                        ["\\tau", "quantile level between 0 and 1"],
                        ["Y", "random target with a continuous distribution"],
                        ["\\theta", "prediction"],
                        ["F_Y", "cumulative distribution function of Y"],
                        ["\\mathbf{1}\\{\\cdot\\}", "1 if the condition holds, otherwise 0"],
                    ]}/>
                    <p>
                        The derivative vanishes where <InlineMath math="F_Y(\theta) = \tau"/>. For{" "}
                        <InlineMath math="\tau = 0.9"/>, a target above the prediction pulls nine times as hard as one below, and the
                        prediction settles where 90% of the targets lie below it. The absolute value has a kink at zero, so the gradient
                        keeps its size however small the error is. The quantile Huber loss rounds the kink:
                    </p>
                    <BlockMath math="\begin{gathered} \rho_\tau^\kappa(u) = \big|\tau - \mathbf{1}\{u < 0\}\big|\, \frac{L_\kappa(u)}{\kappa}, \qquad L_\kappa(u) = \begin{cases} \tfrac12 u^2 & |u| \le \kappa \\ \kappa\,(|u| - \tfrac12 \kappa) & |u| > \kappa \end{cases} \\[4pt] \mathcal{L} = \sum_{i=1}^{N} \frac{1}{N} \sum_{j=1}^{N} \rho_{\hat\tau_i}^{\kappa}\big(r + \gamma\,(1-d)\, \theta_j^-(s', a^*) - \theta_i(s, a)\big) \end{gathered}"/>
                    <Terms items={[
                        ["\\rho_\\tau^\\kappa", <><strong>new term</strong>: quantile Huber loss</>],
                        ["L_\\kappa", "Huber loss, quadratic up to kappa and linear beyond"],
                        ["\\kappa", "width of the quadratic part"],
                        ["\\theta_i(s, a)", "i-th predicted quantile, at level tau_i"],
                        ["\\theta_j^-(s', a^*)", "j-th quantile from the target network, used as a sample of the next return"],
                        ["a^*", "action with the largest mean in s' under the target network"],
                        ["r, \\gamma, d", "reward, discount factor, and 1 if the episode ended at s'"],
                        ["N, u", "number of quantiles and the error"],
                    ]}/>
                    <p>
                        Every prediction is compared with every target, <InlineMath math="N^2"/> pairs per transition. Inside{" "}
                        <InlineMath math="|u| \le \kappa"/> the loss is an asymmetric square, whose minimizer is an expectile and not a
                        quantile. If <InlineMath math="\kappa"/> is as large as the spread of the returns, the learned points are pulled
                        toward the mean. It should be small on the scale of the returns. The paper omits the division by{" "}
                        <InlineMath math="\kappa"/>, which makes no difference at its setting{" "}
                        <InlineMath math="\kappa = 1"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        제곱 오차를 가장 작게 만드는 값은 평균이다. 절대 오차의 양쪽에 서로 다른 가중치를 주면{" "}
                        <InlineMath math="\tau"/>-quantile이 최솟값이 된다.
                    </p>
                    <BlockMath math="\rho_\tau(u) = u\,\big(\tau - \mathbf{1}\{u < 0\}\big), \qquad \frac{d}{d\theta}\, \mathbb{E}\big[\rho_\tau(Y - \theta)\big] = F_Y(\theta) - \tau"/>
                    <Terms items={[
                        ["\\rho_\\tau(u)", <><strong>새로 추가된 항</strong>. 오차 u에 대한 quantile regression 손실</>],
                        ["\\tau", "0과 1 사이의 quantile 수준"],
                        ["Y", "분포가 연속인 target(확률변수)"],
                        ["\\theta", "예측값"],
                        ["F_Y", "Y의 누적분포함수"],
                        ["\\mathbf{1}\\{\\cdot\\}", "조건이 참이면 1, 아니면 0"],
                    ]}/>
                    <p>
                        도함수는 <InlineMath math="F_Y(\theta) = \tau"/>인 곳에서 0이 된다. <InlineMath math="\tau = 0.9"/>이면 예측보다
                        큰 target이 작은 target보다 아홉 배 세게 당긴다. 그래서 예측은 target의 90%가 자기보다 작은 자리에서 멈춘다.
                        절댓값은 0에서 꺾여 있어서 오차가 아무리 작아도 기울기의 크기가 줄지 않는다. Quantile Huber loss는 이 꺾인 자리를
                        둥글게 만든다.
                    </p>
                    <BlockMath math="\begin{gathered} \rho_\tau^\kappa(u) = \big|\tau - \mathbf{1}\{u < 0\}\big|\, \frac{L_\kappa(u)}{\kappa}, \qquad L_\kappa(u) = \begin{cases} \tfrac12 u^2 & |u| \le \kappa \\ \kappa\,(|u| - \tfrac12 \kappa) & |u| > \kappa \end{cases} \\[4pt] \mathcal{L} = \sum_{i=1}^{N} \frac{1}{N} \sum_{j=1}^{N} \rho_{\hat\tau_i}^{\kappa}\big(r + \gamma\,(1-d)\, \theta_j^-(s', a^*) - \theta_i(s, a)\big) \end{gathered}"/>
                    <Terms items={[
                        ["\\rho_\\tau^\\kappa", <><strong>새로 추가된 항</strong>. quantile Huber loss</>],
                        ["L_\\kappa", "Huber 손실. kappa까지는 이차식, 그 밖에서는 일차식이다"],
                        ["\\kappa", "이차식 구간의 폭"],
                        ["\\theta_i(s, a)", "수준 tau_i에서 예측한 i번째 quantile"],
                        ["\\theta_j^-(s', a^*)", "target network의 j번째 quantile. 다음 return의 sample로 쓴다"],
                        ["a^*", "target network로 볼 때 s'에서 평균이 가장 큰 행동"],
                        ["r, \\gamma, d", "보상, discount factor, s'에서 episode가 끝났으면 1"],
                        ["N, u", "quantile의 개수와 오차"],
                    ]}/>
                    <p>
                        예측 하나하나를 모든 target과 비교하므로 transition마다 <InlineMath math="N^2"/>쌍을 계산한다.{" "}
                        <InlineMath math="|u| \le \kappa"/>에서는 손실이 비대칭 이차식이고, 이 손실의 최솟값은 quantile이 아니라 expectile이다.{" "}
                        <InlineMath math="\kappa"/>가 return이 퍼진 폭만큼 크면 학습한 점들이 평균 쪽으로 끌려간다. 그러므로 return의 크기에
                        비해 작게 잡아야 한다. 논문의 식에는 <InlineMath math="\kappa"/>로 나누는 부분이 없다. 논문이 쓴{" "}
                        <InlineMath math="\kappa = 1"/>에서는 결과가 같다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Evaluation</strong>: projecting onto <InlineMath math="N"/> quantiles after each application of{" "}
                        <InlineMath math="T^\pi"/> still gives a contraction, in the maximal <InlineMath math="W_\infty"/> metric (Dabney
                        et al., 2018, proposition 2). This is a statement about exact tabular updates. With a neural network and
                        off-policy control there is no guarantee, as for DQN.</li>
                    <li><strong>Only randomness of the environment and the policy</strong> is represented. The distribution says nothing
                        about how uncertain the network is because of limited data.</li>
                    <li><strong>Quantiles can cross.</strong> Nothing forces <InlineMath math="\theta_1 \le \theta_2 \le \dots"/>. The
                        mean is not affected, but quantities computed from the lowest outputs are.</li>
                    <li><strong>Cost</strong>: <InlineMath math="N"/> outputs per action and <InlineMath math="O(N^2)"/> pairs per
                        transition in the loss. Acting costs about the same as in DQN.</li>
                </ul>}
                ko={<ul>
                    <li><strong>정책 평가</strong>: <InlineMath math="T^\pi"/>를 적용할 때마다 quantile <InlineMath math="N"/>개로 projection해도
                        contraction이 유지된다. 이때 거리는 최대 <InlineMath math="W_\infty"/>다(Dabney et al., 2018, 명제 2). Tabular
                        갱신을 정확히 계산할 때의 이야기다. 신경망으로 off-policy control을 하면 DQN과 마찬가지로 보장이 없다.</li>
                    <li><strong>환경과 정책의 무작위성만</strong> 나타낸다. 데이터가 적어서 신경망이 얼마나 확신하지 못하는지는 이 분포에
                        들어 있지 않다.</li>
                    <li><strong>Quantile의 순서가 뒤바뀔 수 있다.</strong> <InlineMath math="\theta_1 \le \theta_2 \le \dots"/>를
                        강제하는 장치가 없다. 평균에는 영향이 없지만, 낮은 쪽 출력만으로 계산하는 값은 영향을 받는다.</li>
                    <li><strong>비용</strong>: 행동마다 출력이 <InlineMath math="N"/>개이고, 손실에서는 transition마다{" "}
                        <InlineMath math="O(N^2)"/>쌍을 계산한다. 행동을 고르는 비용은 DQN과 거의 같다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The replay buffer, the target network and the exploration are those of DQN. The output layer, the target and the loss
                    change.
                </p>}
                ko={<p>
                    Replay buffer, target network, exploration은 DQN과 같다. 출력층과 target, 손실이 달라진다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Averaging the quantiles gives the Q-value, so the policy is the same kind of greedy policy as in DQN. The demo
                        can also average only the lowest share of them, called <code>risk</code>. That average estimates the
                        conditional value at risk (CVaR), and the policy becomes cautious.</li>
                    <li>Choose one next action from the means, then use all quantiles of that action. Taking the maximum separately for
                        each quantile is a common mistake. It mixes several actions into a distribution that no policy has.</li>
                    <li>Shift and scale every quantile. After a real termination the target is a single point at{" "}
                        <InlineMath math="r"/>.</li>
                    <li>Sum over the predictions <InlineMath math="i"/> and average over the targets <InlineMath math="j"/>. The weight
                        belongs to the level of the <em>prediction</em>. Swapping the two indices still trains but learns the wrong
                        thing.</li>
                </ol>}
                ko={<ol>
                    <li>Quantile을 평균하면 Q-value가 되므로 DQN과 같은 greedy 정책이다. 데모에서는 낮은 쪽 일부만 평균할 수도 있고, 그
                        비율이 <code>risk</code>다. 이 평균은 CVaR(conditional value at risk)의 추정값이고, 이렇게 고르면 정책이
                        조심스러워진다.</li>
                    <li>평균으로 다음 행동을 하나 고른 뒤 그 행동의 quantile을 모두 쓴다. Quantile마다 따로 최댓값을 구하는 실수가 흔하다.
                        그러면 여러 행동이 섞여 어떤 정책의 분포도 아닌 것이 나온다.</li>
                    <li>모든 quantile에 같은 이동과 축소를 적용한다. 진짜 종료 뒤의 target은 <InlineMath math="r"/> 한 점이다.</li>
                    <li>예측 <InlineMath math="i"/>에 대해서는 더하고 target <InlineMath math="j"/>에 대해서는 평균한다. 가중치는{" "}
                        <em>예측</em>의 수준으로 정한다. 두 첨자를 바꿔도 학습은 돌아가지만 엉뚱한 것을 배운다.</li>
                </ol>}
            />

            <Proof title={t("Contraction of the distributional operator (evaluation)", "Distributional operator의 contraction (정책 평가)")}>
                <T
                    en={<>
                        <p>
                            Assume <InlineMath math="\gamma < 1"/>, a fixed policy <InlineMath math="\pi"/>, and finite{" "}
                            <InlineMath math="p"/>-th moments with <InlineMath math="1 \le p < \infty"/>.
                        </p>
                        <p>
                            <strong>Step 1.</strong> The Wasserstein distance is the smallest expected gap over all ways of drawing the two
                            variables together (couplings), and the minimum is attained:
                        </p>
                        <BlockMath math="W_p^p(U, V) = \min_{(U, V)\ \text{coupled}} \mathbb{E}\big[\,|U - V|^p\,\big]"/>
                        <Terms items={[
                            ["W_p", "p-Wasserstein distance"],
                            ["U, V", "two random variables; a coupling fixes their joint distribution but not the marginals"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Fix <InlineMath math="(s, a)"/>. Build a coupling of{" "}
                            <InlineMath math="T^\pi Z_1(s, a)"/> and <InlineMath math="T^\pi Z_2(s, a)"/> by using the same{" "}
                            <InlineMath math="(R, S', A')"/> for both and, given <InlineMath math="(S', A')"/>, the best coupling of{" "}
                            <InlineMath math="Z_1(S', A')"/> and <InlineMath math="Z_2(S', A')"/>. The reward cancels:
                        </p>
                        <BlockMath math="\begin{gathered} W_p^p\big(T^\pi Z_1(s,a), T^\pi Z_2(s,a)\big) \le \mathbb{E}\big[\,|\gamma Z_1(S', A') - \gamma Z_2(S', A')|^p\,\big] \\[4pt] = \gamma^p\, \mathbb{E}\big[\,W_p^p\big(Z_1(S', A'), Z_2(S', A')\big)\,\big] \le \gamma^p\, \bar d_p(Z_1, Z_2)^p \end{gathered}"/>
                        <Terms items={[
                            ["T^\\pi", "distributional Bellman operator"],
                            ["Z_1, Z_2", "two arbitrary collections of return distributions"],
                            ["S', A'", "next state and an action of the policy there"],
                            ["\\bar d_p", "largest p-Wasserstein distance over states and actions"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> The bound does not depend on <InlineMath math="(s, a)"/>. Take the supremum and the{" "}
                            <InlineMath math="p"/>-th root to get{" "}
                            <InlineMath math="\bar d_p(T^\pi Z_1, T^\pi Z_2) \le \gamma\, \bar d_p(Z_1, Z_2)"/>. The space is complete
                            under this metric, so the Banach theorem gives a unique fixed point, which is{" "}
                            <InlineMath math="Z^\pi"/>. Step 2 used the same <InlineMath math="A'"/> on both sides. A greedy policy
                            depends on <InlineMath math="Z"/> itself, so this step is not available for control.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="\gamma < 1"/>이고 정책 <InlineMath math="\pi"/>는 고정되어 있으며,{" "}
                            <InlineMath math="1 \le p < \infty"/>에 대해 <InlineMath math="p"/>-th moment가 유한하다고 가정한다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 두 확률변수를 함께 뽑는 방법을 coupling이라 한다. Wasserstein 거리는 모든 coupling 중에서
                            기대 차이가 가장 작은 값이고, 그 최솟값을 주는 coupling이 실제로 있다.
                        </p>
                        <BlockMath math="W_p^p(U, V) = \min_{(U, V)\ \text{coupled}} \mathbb{E}\big[\,|U - V|^p\,\big]"/>
                        <Terms items={[
                            ["W_p", "p-Wasserstein 거리"],
                            ["U, V", "두 확률변수. Coupling은 각각의 분포를 그대로 두고 joint distribution만 정한다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="(s, a)"/>를 고정한다. <InlineMath math="T^\pi Z_1(s, a)"/>와{" "}
                            <InlineMath math="T^\pi Z_2(s, a)"/>에 같은 <InlineMath math="(R, S', A')"/>을 쓰고,{" "}
                            <InlineMath math="(S', A')"/>이 주어지면 <InlineMath math="Z_1(S', A')"/>과{" "}
                            <InlineMath math="Z_2(S', A')"/>은 가장 좋은 coupling으로 뽑는다. 그러면 보상이 상쇄된다.
                        </p>
                        <BlockMath math="\begin{gathered} W_p^p\big(T^\pi Z_1(s,a), T^\pi Z_2(s,a)\big) \le \mathbb{E}\big[\,|\gamma Z_1(S', A') - \gamma Z_2(S', A')|^p\,\big] \\[4pt] = \gamma^p\, \mathbb{E}\big[\,W_p^p\big(Z_1(S', A'), Z_2(S', A')\big)\,\big] \le \gamma^p\, \bar d_p(Z_1, Z_2)^p \end{gathered}"/>
                        <Terms items={[
                            ["T^\\pi", "distributional Bellman operator"],
                            ["Z_1, Z_2", "임의의 return 분포들"],
                            ["S', A'", "다음 상태와 그곳에서 정책이 고르는 행동"],
                            ["\\bar d_p", "모든 상태와 행동 중 가장 큰 p-Wasserstein 거리"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 이 한계는 <InlineMath math="(s, a)"/>와 상관없다. 상한을 취하고{" "}
                            <InlineMath math="p"/>제곱근을 구하면{" "}
                            <InlineMath math="\bar d_p(T^\pi Z_1, T^\pi Z_2) \le \gamma\, \bar d_p(Z_1, Z_2)"/>를 얻는다. 이 거리에서 공간이
                            완비이므로 Banach 정리에 따라 fixed point가 하나뿐이고, 그것이 <InlineMath math="Z^\pi"/>다. 2단계에서는 양쪽에 같은{" "}
                            <InlineMath math="A'"/>을 썼다. Greedy 정책은 <InlineMath math="Z"/>에 따라 달라지므로 control에서는 이렇게 할
                            수 없다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        A robot moves in steps of 1 m, and each step is disturbed by random noise. The short route to the green goal
                        passes between two pits. Every step costs 1, and falling into a pit costs 15 more and ends the episode. The
                        long route goes around a pit. Every 1000 training steps the lab runs 256 episodes with the current greedy policy and
                        draws the first 12. Below them, the upper histogram shows the 32 quantiles that the network predicts at the start,
                        and the lower one the discounted returns of those 256 episodes.
                    </p>
                    <ul>
                        <li><strong>risk = 1</strong> maximizes the mean, as QR-DQN does. All five seeds took the gap and ended near a mean
                            return of −11.6, falling in about a third of the episodes. The returns form two groups, one for the runs that reach the goal
                            and one for the falls. A mean-only network would report a value between them that hardly any episode has.</li>
                        <li><strong>risk = 0.25</strong> maximizes the mean of the lowest quarter of the quantiles. It first
                            takes the gap too, and after 8000 to 14 000 steps moves to the detour. Falls ended at 2% on average, the
                            mean return at −14.8, and the CVaR at level 0.25, the mean of the lowest quarter of the returns, improved to −17.6 from −18.8.</li>
                        <li><strong>The prediction is not exact.</strong> With <code>risk</code> = 1 both groups are found, but the learned
                            distribution stays more pessimistic than the real one: its mean ended near −13.7 and the measured one
                            at −11.6. A low quantile moves up slowly, because a target above it counts only with weight{" "}
                            <InlineMath math="\hat\tau_i"/>, so early pessimistic values fade slowly.</li>
                        <li><strong>noise = 0</strong> makes every return equal. The quantiles should then collapse to one point at
                            −7.7. They approach it, but after 20 000 steps the predicted mean was still about 3 too low.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        로봇은 한 번에 1m씩 움직이고, 움직일 때마다 무작위 noise가 더해진다. 초록색 목표로 가는 짧은 길은 두 구덩이 사이를
                        지난다. 스텝마다 비용이 1이고, 구덩이에 빠지면 15를 더 잃고 episode가 끝난다. 먼 길은 구덩이를 돌아서 간다. 학습
                        1,000스텝마다 그때의 greedy policy로 episode 256개를 돌리고 그중 12개를 그린다. 아래쪽 그림에서 위 막대는
                        신경망이 출발점에서 예측한 quantile 32개이고, 아래 막대는 실제로 돌린 episode 256개의 discounted return이다.
                    </p>
                    <ul>
                        <li><strong>risk = 1</strong>은 QR-DQN처럼 평균을 최대로 한다. Seed 다섯 개가 모두 틈을 지나갔고 평균 return은
                            −11.6 정도로 끝났다. 전체 episode의 약 1/3은 구덩이에 빠졌다. Return은 목표에 도착한 쪽과 빠진 쪽, 두 무리로
                            나뉜다. 평균만 배우는 신경망이라면 실제로는 거의 나오지 않는 중간값 하나를 내놓는다.</li>
                        <li><strong>risk = 0.25</strong>는 가장 낮은 1/4 quantile의 평균을 최대로 한다. 처음에는
                            역시 틈으로 가다가 8,000~14,000스텝쯤에 우회로로 바꾼다. 빠지는 비율은 평균 2%로 끝났고 평균 return은
                            −14.8로 낮아졌다. 가장 낮은 1/4 return의 평균인 CVaR(수준 0.25)는 −18.8에서 −17.6으로 좋아졌다.</li>
                        <li><strong>예측이 정확하지는 않다.</strong> <code>risk</code>가 1일 때 두 무리를 모두 찾아내지만 실제보다 비관적이다.
                            예측한 평균은 −13.7, 실제 평균은 −11.6 근처에서 끝났다. 낮은 quantile은 자기보다 큰 target을 가중치{" "}
                            <InlineMath math="\hat\tau_i"/>만큼만 반영하므로 천천히 올라간다. 학습 초기의 비관적인 값이 그래서
                            오래 남는다.</li>
                        <li><strong>noise = 0</strong>이면 모든 return이 같아진다. Quantile도 −7.7 한 점에 모여야 한다. 그쪽으로 다가가지만 20,000스텝 뒤에도
                            예측한 평균은 3 정도 낮았다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="qr_dqn" fps={4}
                label={t("QR-DQN choosing between a risky gap and a detour", "위험한 틈과 우회로 중에서 고르는 QR-DQN")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "risk", values: [0.25, 1]},
                    {name: "noise", values: [0, 0.4]},
                    {name: "kappa", values: [1, 10]},
                ]}
                charts={[
                    {
                        title: {en: "Return from the start", ko: "출발점에서 잰 return"},
                        series: [
                            {metric: "return", label: {en: "measured mean", ko: "실제 평균"}},
                            {metric: "predicted", label: {en: "predicted mean", ko: "예측한 평균"}, dashed: true},
                            {metric: "cvar_25", label: {en: "CVaR at level 0.25", ko: "CVaR (수준 0.25)"}},
                        ],
                    },
                    {
                        title: {en: "Share of episodes that fall", ko: "구덩이에 빠진 episode의 비율"}, yRange: [0, 1],
                        series: [{metric: "falls", label: {en: "falls", ko: "빠진 비율"}}],
                    },
                ]}
                scene={({frame}) => (
                    <>
                        <NarrowGapScene paths={frame.arrays.paths} sizes={frame.arrays.path_sizes}/>
                        <ReturnDistribution quantiles={frame.arrays.quantiles} returns={frame.arrays.returns}/>
                    </>
                )}
            />
            <T
                en={<p>
                    With <code>kappa</code> = 10 the quadratic part is as wide as the gap between the two groups, and the predicted
                    quantiles crowd toward the mean. The distance <InlineMath math="W_1"/> to the measured returns rose from 2.6 to
                    4.4. The paper trained on Atari with 200 quantiles and always acted on the mean. Acting on the lower quantiles follows
                    the risk-sensitive policies studied with IQN (Dabney et al., 2018). Training toward the greedy action of that measure,
                    as done here, does not in general maximize the CVaR of the whole return, because the measure is applied again at every
                    step. The step size decreases linearly to 0. With a constant one, on a
                    similar layout, the policy still switched routes late in training.
                </p>}
                ko={<p>
                    <code>kappa</code>를 10으로 두면 이차식 구간이 두 무리 사이의 간격만큼 넓어져 예측한 quantile이 평균 쪽으로 몰린다. 실제
                    return과의 거리 <InlineMath math="W_1"/>은 2.6에서 4.4로 커졌다. 논문은 quantile 200개로 Atari를 학습했고 언제나 평균으로 행동을 골랐다. 낮은 quantile로 고르는 방식은 IQN 논문(Dabney
                    et al., 2018)이 실험한 risk-sensitive policy를 따른 것이다. 여기서는 스텝마다 이 기준을 다시 적용하므로 전체 return의
                    CVaR를 최대로 한다는 보장은 없다. Step size는 0까지 일정하게 줄인다. 비슷한 지도에서 상수로 두고 돌렸을 때는 학습
                    후반에도 두 길 사이를 오갔다.
                </p>}
            />

            <h2>Implementation</h2>
            <Source section="value_based" slug="qr_dqn" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    M. G. Bellemare, W. Dabney, R. Munos,{" "}
                    <a href="https://arxiv.org/abs/1707.06887" target="_blank" rel="noopener noreferrer">
                        <em>A Distributional Perspective on Reinforcement Learning</em></a>, ICML 2017.
                </li>
                <li>
                    W. Dabney, M. Rowland, M. G. Bellemare, R. Munos,{" "}
                    <a href="https://doi.org/10.1609/aaai.v32i1.11791" target="_blank" rel="noopener noreferrer">
                        <em>Distributional Reinforcement Learning with Quantile Regression</em></a>, AAAI 2018.
                </li>
                <li>
                    W. Dabney, G. Ostrovski, D. Silver, R. Munos,{" "}
                    <a href="https://arxiv.org/abs/1806.06923" target="_blank" rel="noopener noreferrer">
                        <em>Implicit Quantile Networks for Distributional Reinforcement Learning</em></a>, ICML 2018.
                </li>
                <li>
                    M. G. Bellemare, W. Dabney, M. Rowland,{" "}
                    <a href="https://doi.org/10.7551/mitpress/14207.001.0001" target="_blank" rel="noopener noreferrer">
                        <em>Distributional Reinforcement Learning</em></a>, MIT Press, 2023.
                </li>
            </ul>
        </>
    )
}

export default QrDqnPage
