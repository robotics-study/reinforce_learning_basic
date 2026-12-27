import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene} from "../../components/lab/scenes";
import python from "../../../../python/rl/value_based/dqn_extensions.py?raw";
import typescript from "../../libs/rl/algorithms/value_based/dqn_extensions.ts?raw";

const PSEUDOCODE = `Q(s, a) = V(s) + A(s, a) - mean of A(s, .)      # 1
for each environment step:
    act epsilon-greedily, keep the last n transitions
    g = r_t + gamma r_{t+1} + ... + gamma^(n-1) r_{t+n-1}           # 2
    store (s_t, a_t, g, s_{t+n}, gamma^n) with the largest priority so far
    sample i with probability P(i) = p_i^alpha / sum_k p_k^alpha    # 3
    w_i = (N P(i))^(-beta) / max_j w_j                              # 4
    a* = argmax_a Q(s_{t+n}, a; theta)                              # 5
    y = g + gamma^n * Q(s_{t+n}, a*; theta_target)   (y = g if terminated)
    one Adam step on the mean of w_i * Huber(Q(s_t, a_t; theta) - y)
    p_i = |Q(s_t, a_t; theta) - y| + small constant                 # 6
    every C updates: theta_target = theta`

// seed 1~5의 평균. return은 구간 안의 episode 평균이고, 표의 열과 순서가 같다.
const RESULTS: Array<[{en: string; ko: string}, number, number, number, number]> = [
    [{en: "nothing (DQN)", ko: "없음(DQN)"}, 131, 158, 186, 0.32],
    [{en: "Double", ko: "Double"}, 124, 184, 200, 0.20],
    [{en: "Dueling", ko: "Dueling"}, 132, 183, 184, 0.70],
    [{en: "Prioritized", ko: "Prioritized"}, 131, 176, 195, 0.24],
    [{en: "3-step", ko: "3-step"}, 170, 200, 200, -0.06],
    [{en: "all four", ko: "네 가지 모두"}, 166, 198, 200, -0.05],
]

const DqnExtensionsPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    DQN left several weaknesses open. The maximum in its target overestimates values, all transitions are replayed
                    equally often, and a reward moves back only one step per target. Between 2015 and 2017 separate papers addressed
                    these points one at a time. This page derives four of the changes, Double DQN, dueling networks, prioritized
                    replay and n-step returns, and puts each behind a switch so that you can measure it.
                </p>}
                ko={<p>
                    DQN에는 약점이 몇 가지 남아 있었다. target의 최댓값이 value를 실제보다 높게 추정하고, 모든 transition을 똑같은 빈도로 다시 쓰고,
                    보상은 target마다 한 스텝씩만 앞으로 전해진다. 2015년에서 2017년 사이에 이 문제들을 하나씩 다룬 논문이 나왔다. 이
                    페이지는 그중 Double DQN, dueling network, prioritized replay, n-step return을 유도한다. 데모에서는 스위치로 하나씩
                    켜고 끄면서 효과를 잴 수 있다.
                </p>}
            />

            <h2>Double DQN</h2>
            <T
                en={<>
                    <p>
                        The DQN target uses the same network to select the next action and to evaluate it. Estimates that are too high by
                        chance are the ones chosen, so errors turn into a positive bias (see Q-learning). Double DQN (van Hasselt et
                        al., 2016) uses the two networks that DQN already has. The online network chooses and the target network
                        scores:
                    </p>
                    <BlockMath math="y = r + \gamma\,(1 - d)\, Q\big(s', \arg\max_{a'} Q(s', a'; \theta);\, \theta^-\big)"/>
                    <Terms items={[
                        ["y", "regression target, treated as a constant"],
                        ["\\arg\\max_{a'} Q(s', a'; \\theta)", <><strong>new term</strong>: next action chosen by the online network</>],
                        ["\\theta, \\theta^-", "weights of the online network and of the target network"],
                        ["r, \\gamma", "reward and discount factor"],
                        ["d", "1 if the episode truly ended at s', otherwise 0"],
                    ]}/>
                    <p>
                        The target network is an older copy of the online network, so their errors are correlated. The bias becomes
                        smaller and does not disappear. In Double Q-learning the two tables see different samples and are closer to
                        independent.
                    </p>
                </>}
                ko={<>
                    <p>
                        DQN의 target은 다음 행동의 선택(selection)과 평가(evaluation)에 같은 신경망을 쓴다. 우연히 높게 추정된 행동이 뽑히므로
                        오차가 양의 편향으로 바뀐다(Q-learning 페이지 참고). Double DQN(van Hasselt et al., 2016)은 DQN이 이미 가지고 있는
                        두 신경망을 나눠 쓴다. online network가 선택하고 target network가 평가한다.
                    </p>
                    <BlockMath math="y = r + \gamma\,(1 - d)\, Q\big(s', \arg\max_{a'} Q(s', a'; \theta);\, \theta^-\big)"/>
                    <Terms items={[
                        ["y", "회귀의 target. 상수로 본다"],
                        ["\\arg\\max_{a'} Q(s', a'; \\theta)", <><strong>새로 추가된 항</strong>. online network가 고른 다음 행동</>],
                        ["\\theta, \\theta^-", "online network의 가중치와 target network의 가중치"],
                        ["r, \\gamma", "보상과 discount factor"],
                        ["d", "s'에서 episode가 정말로 끝났으면 1, 아니면 0"],
                    ]}/>
                    <p>
                        target network는 online network의 예전 사본이라 둘의 오차는 서로 상관이 있다. 그래서 편향이 줄어들 뿐 없어지지는
                        않는다. Double Q-learning의 두 표는 서로 다른 sample을 보므로 이보다 독립에 가깝다.
                    </p>
                </>}
            />

            <h2>{t("Dueling Networks", "Dueling network")}</h2>
            <T
                en={<>
                    <p>
                        In many states the choice of action hardly matters. On an empty road a car may keep left or right without
                        any consequence. The
                        dueling architecture (Wang et al., 2016) learns the value of the state once and the differences between actions
                        separately:
                    </p>
                    <BlockMath math="Q(s, a) = V(s) + \Big(A(s, a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s, a')\Big)"/>
                    <Terms items={[
                        ["V(s)", <><strong>new term</strong>: scalar output of the value stream</>],
                        ["A(s, a)", <><strong>new term</strong>: output of the advantage stream, one per action</>],
                        ["|\\mathcal{A}|", "number of actions"],
                        ["Q(s, a)", "Q-value passed to the usual DQN loss"],
                    ]}/>
                    <p>
                        Without the subtraction, a constant could move freely between <InlineMath math="V"/> and{" "}
                        <InlineMath math="A"/> and the split would be undefined. With it, <InlineMath math="V(s)"/> equals the mean of
                        the Q-values over the actions. This is not the state value of the greedy policy, but the ranking of the actions
                        is unchanged. Every update of any action now trains the shared <InlineMath math="V"/>, which helps most when
                        there are many similar actions.
                    </p>
                </>}
                ko={<>
                    <p>
                        어떤 행동을 하든 거의 차이가 없는 상태가 많다. 빈 도로를 달리는 차는 왼쪽으로 붙든 오른쪽으로 붙든 별 차이가 없다. dueling network(Wang et
                        al., 2016)는 상태의 value를 한 번만 배우고 행동 사이의 차이를 따로 배운다.
                    </p>
                    <BlockMath math="Q(s, a) = V(s) + \Big(A(s, a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s, a')\Big)"/>
                    <Terms items={[
                        ["V(s)", <><strong>새로 추가된 항</strong>. value stream의 스칼라 출력</>],
                        ["A(s, a)", <><strong>새로 추가된 항</strong>. advantage stream의 출력. 행동마다 하나씩 있다</>],
                        ["|\\mathcal{A}|", "행동의 개수"],
                        ["Q(s, a)", "DQN의 손실에 그대로 들어가는 Q-value"],
                    ]}/>
                    <p>
                        평균을 빼지 않으면 <InlineMath math="V"/>와 <InlineMath math="A"/>가 상수를 마음대로 주고받을 수 있어 둘로 나누는
                        방법이 정해지지 않는다. 평균을 빼면 <InlineMath math="V(s)"/>는 모든 행동의 Q-value 평균이 된다. greedy policy의
                        state value와는 다르지만 행동의 순위는 바뀌지 않는다. 이제 어느 행동을 갱신하든 공유하는{" "}
                        <InlineMath math="V"/>가 함께 학습된다. 비슷한 행동이 많을수록 도움이 된다.
                    </p>
                </>}
            />

            <h2>Prioritized Experience Replay</h2>
            <T
                en={<>
                    <p>
                        Uniform replay spends most updates on transitions the network already predicts well. Prioritized replay (Schaul
                        et al., 2016) samples in proportion to the last TD error of each transition:
                    </p>
                    <BlockMath math="P(i) = \frac{p_i^{\,\alpha}}{\sum_k p_k^{\,\alpha}}, \quad p_i = |\delta_i| + \epsilon, \qquad w_i = \frac{\big(N\, P(i)\big)^{-\beta}}{\max_j w_j}"/>
                    <Terms items={[
                        ["P(i)", <><strong>new term</strong>: probability of sampling transition i</>],
                        ["p_i", "priority of transition i"],
                        ["\\delta_i", "TD error of transition i when it was last replayed"],
                        ["\\epsilon", "small constant, so that no transition is lost for good"],
                        ["\\alpha", "strength of the prioritization, 0 gives uniform sampling"],
                        ["w_i", <><strong>new term</strong>: importance weight that multiplies the loss of transition i</>],
                        ["\\beta", "strength of the correction, raised to 1 during training"],
                        ["N", "number of stored transitions"],
                    ]}/>
                    <p>
                        The weights are needed because the sampling distribution is part of the loss. With random rewards or random
                        transitions, replaying surprising outcomes more often shifts the average of the targets. For{" "}
                        <InlineMath math="\beta = 1"/> and before the division by the maximum, the expected gradient is again that of
                        uniform sampling, since{" "}
                        <InlineMath math="\sum_i P(i) \cdot \tfrac{1}{N P(i)}\, g_i = \tfrac1N \sum_i g_i"/> for the gradients{" "}
                        <InlineMath math="g_i"/>. Dividing by the maximum only makes the step smaller. A sum tree, a binary tree whose
                        nodes store the sums of their children, draws a sample and updates a priority in{" "}
                        <InlineMath math="O(\log N)"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        균등하게 뽑으면 신경망이 이미 잘 맞히는 transition에 갱신을 대부분 쓰게 된다. prioritized replay(Schaul et al., 2016)는
                        transition마다 마지막으로 계산한 TD error에 비례해 뽑는다.
                    </p>
                    <BlockMath math="P(i) = \frac{p_i^{\,\alpha}}{\sum_k p_k^{\,\alpha}}, \quad p_i = |\delta_i| + \epsilon, \qquad w_i = \frac{\big(N\, P(i)\big)^{-\beta}}{\max_j w_j}"/>
                    <Terms items={[
                        ["P(i)", <><strong>새로 추가된 항</strong>. transition i를 뽑을 확률</>],
                        ["p_i", "transition i의 priority"],
                        ["\\delta_i", "transition i를 마지막으로 썼을 때의 TD error"],
                        ["\\epsilon", "작은 상수. 다시는 뽑히지 않는 transition이 생기지 않게 한다"],
                        ["\\alpha", "priority를 반영하는 정도. 0이면 균등하게 뽑는다"],
                        ["w_i", <><strong>새로 추가된 항</strong>. transition i의 손실에 곱하는 importance weight</>],
                        ["\\beta", "보정하는 정도. 학습하는 동안 1까지 올린다"],
                        ["N", "저장된 transition의 개수"],
                    ]}/>
                    <p>
                        손실은 sample을 뽑는 분포에 따라 달라지므로 가중치로 보정해야 한다. 보상이나 transition에 무작위성이 있을 때 뜻밖의 결과를 더
                        자주 뽑으면 target의 평균이 한쪽으로 치우친다. <InlineMath math="\beta = 1"/>이고 최댓값으로 나누기 전이면 기울기{" "}
                        <InlineMath math="g_i"/>에 대해{" "}
                        <InlineMath math="\sum_i P(i) \cdot \tfrac{1}{N P(i)}\, g_i = \tfrac1N \sum_i g_i"/>이므로 기댓값이 균등하게 뽑을
                        때와 같아진다. 최댓값으로 나누는 것은 step을 줄이기만 한다. sampling과 priority 갱신은 sum tree로 한다. 자식의
                        합을 노드에 적어 둔 이진 트리이고, 두 연산 모두 <InlineMath math="O(\log N)"/>에 끝난다.
                    </p>
                </>}
            />

            <h2>{t("N-Step Returns and Rainbow", "N-step return과 Rainbow")}</h2>
            <T
                en={<>
                    <p>
                        A one-step target passes information back by one transition each time the target network is copied. An{" "}
                        <InlineMath math="n"/>-step target sums the observed rewards first and bootstraps later:
                    </p>
                    <BlockMath math="y^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n \max_{a'} Q(s_{t+n}, a'; \theta^-)"/>
                    <Terms items={[
                        ["y^{(n)}", "target for Q at (s_t, a_t); the bootstrap term is dropped if the episode terminated within n steps"],
                        ["n", <><strong>new term</strong>: number of observed rewards before bootstrapping</>],
                        ["r_{t+k}", "observed rewards"],
                        ["\\gamma^n", "discount of the bootstrap term, so an error in Q counts less"],
                        ["\\theta^-", "weights of the target network"],
                    ]}/>
                    <p>
                        The target relies less on wrong early values, and in exchange it has more variance. It is also slightly wrong
                        for off-policy data. The intermediate actions were chosen by an old, exploring policy, and the sum credits their
                        rewards to <InlineMath math="a_t"/> without correction. In practice a small <InlineMath math="n"/> such as 3 is
                        used and the bias is ignored.
                    </p>
                    <p>
                        <strong>Rainbow</strong> (Hessel et al., 2018) combined these four changes with C51 (see Distributional RL) and
                        with noisy linear layers for exploration. Its ablation over 57 Atari games found prioritized replay and
                        multi-step learning to be the two most crucial components. Taking out Double DQN or the dueling architecture made
                        little difference to the median score.
                    </p>
                </>}
                ko={<>
                    <p>
                        One-step target에서는 target network를 복사할 때마다 정보가 transition 하나만큼만 앞으로 전해진다.{" "}
                        <InlineMath math="n"/>-step target은 관측한 보상을 먼저 더하고 나중에 bootstrap한다.
                    </p>
                    <BlockMath math="y^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n \max_{a'} Q(s_{t+n}, a'; \theta^-)"/>
                    <Terms items={[
                        ["y^{(n)}", "(s_t, a_t)에서 Q의 target. n스텝 안에 episode가 종료되면 bootstrap 항이 없다"],
                        ["n", <><strong>새로 추가된 항</strong>. bootstrap하기 전에 더하는 보상의 개수</>],
                        ["r_{t+k}", "관측한 보상"],
                        ["\\gamma^n", "bootstrap 항에 곱하는 discount. Q의 오차가 그만큼 덜 반영된다"],
                        ["\\theta^-", "target network의 가중치"],
                    ]}/>
                    <p>
                        학습 초기의 틀린 value에 덜 의존하는 대신 분산이 커진다. off-policy 데이터에서는 약간 틀린 target이기도 하다. 중간의
                        행동은 예전의 behaviour policy가 골랐는데, 그 보상을 보정 없이 <InlineMath math="a_t"/>의 몫으로 더하기 때문이다. 실제로는{" "}
                        <InlineMath math="n"/>을 3 정도로 작게 두고 이 편향을 무시한다.
                    </p>
                    <p>
                        <strong>Rainbow</strong>(Hessel et al., 2018)는 이 네 가지에 C51(Distributional RL 페이지 참고)과 exploration용 noisy
                        layer를 합쳤다. Atari 게임 57개에서 하나씩 빼 보았더니 prioritized replay와 multi-step 학습의 영향이 가장 컸다.
                        Double DQN이나 dueling 구조를 뺐을 때는 점수의 중앙값이 거의 달라지지 않았다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No new guarantee.</strong> Each change keeps function approximation, bootstrapping and off-policy data, so
                        divergence is still possible.</li>
                    <li><strong>Double DQN</strong> adds one forward pass of the online network on the next states.</li>
                    <li><strong>Dueling</strong> costs nothing extra when the two streams share the width of the old layer, as in our
                        implementation.</li>
                    <li><strong>Prioritized replay</strong> adds <InlineMath math="O(B \log N)"/> per update for a minibatch of size{" "}
                        <InlineMath math="B"/>, and two exponents to tune. Priorities are stale, because an error is recomputed only when
                        its transition is drawn.</li>
                    <li><strong>N-step returns</strong> cost almost nothing, but a large <InlineMath math="n"/> makes the off-policy bias
                        worse.</li>
                </ul>}
                ko={<ul>
                    <li><strong>새로 생기는 보장은 없다.</strong> 무엇을 켜도 function approximation, bootstrap, off-policy 데이터를 함께
                        쓰는 것은 그대로다. 발산할 가능성도 그대로 남는다.</li>
                    <li><strong>Double DQN</strong>은 다음 상태에 대한 online network의 forward pass가 한 번 더 든다.</li>
                    <li><strong>Dueling</strong>은 두 stream이 원래 layer의 폭을 나눠 쓰면 추가 비용이 거의 없다. 우리 구현이 그렇다.</li>
                    <li><strong>Prioritized replay</strong>는 크기 <InlineMath math="B"/>인 minibatch마다{" "}
                        <InlineMath math="O(B \log N)"/>이 더 들고, 맞춰야 할 지수가 두 개 생긴다. transition의 오차는 뽑혔을 때만 다시
                        계산하므로 priority는 늘 조금 낡은 값이다.</li>
                    <li><strong>N-step return</strong>은 비용이 거의 없지만 <InlineMath math="n"/>이 크면 off-policy 편향이 심해진다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The loop of DQN with all four changes. Each can be removed without touching the others.
                </p>}
                ko={<p>
                    DQN의 루프에 네 가지를 모두 넣은 것이다. 하나를 빼도 나머지는 그대로 동작한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Two streams after a shared hidden layer. The paper also scales the gradient entering the shared layers, which we
                        leave out.</li>
                    <li>At the end of an episode, store the shorter sums too. If they are dropped, the last{" "}
                        <InlineMath math="n - 1"/> states before a fall are never learned. Keep the discount with each sample, because its
                        exponent varies.</li>
                    <li>Draw one sample from each of <InlineMath math="B"/> equal slices of the total priority. A new transition has no
                        error yet, so it enters with the largest priority seen so far.</li>
                    <li>Multiply the loss by the weight, not the error inside the Huber loss.</li>
                    <li>Choose with <InlineMath math="\theta"/> and score with <InlineMath math="\theta^-"/>. Swapping the two is a common
                        mistake that still runs.</li>
                    <li>Write the new error back to the same slot. In our code <InlineMath math="p_i^\alpha"/> is stored in the tree, so the
                        sum is available directly.</li>
                </ol>}
                ko={<ol>
                    <li>공유하는 hidden layer 뒤에 stream이 둘 있다. 논문은 공유하는 layer로 들어가는 기울기의 크기도 조절하는데 여기서는 뺐다.</li>
                    <li>episode 끝에서는 n보다 짧은 합도 저장한다. 버리면 넘어지기 직전의 상태 <InlineMath math="n - 1"/>개를 배우지 못한다.
                        discount의 지수가 sample마다 다르므로 함께 저장해 둔다.</li>
                    <li>전체 priority를 똑같은 크기의 <InlineMath math="B"/>개 구간으로 나누고 구간마다 하나씩 뽑는다. 새 transition은 아직 오차를
                        모르므로 지금까지 나온 가장 큰 priority로 넣는다.</li>
                    <li>가중치는 손실에 곱한다. Huber 손실 안의 오차에 곱하면 안 된다.</li>
                    <li><InlineMath math="\theta"/>로 선택하고 <InlineMath math="\theta^-"/>로 평가한다. 둘을 바꿔도 프로그램은 돌아가서 놓치기
                        쉬운 실수다.</li>
                    <li>새 오차를 같은 자리에 다시 적는다. 트리에는 <InlineMath math="p_i^\alpha"/>를 저장하므로 합을 바로 읽을 수 있다.</li>
                </ol>}
            />

            <Proof title={t("A lower bound on the overestimation", "Overestimation의 하한")}>
                <T
                    en={<>
                        <p>
                            This is theorem 1 of van Hasselt et al. (2016). Take a state with <InlineMath math="m \ge 2"/> actions whose
                            true optimal values are all equal to <InlineMath math="V_*(s)"/>. Let the errors{" "}
                            <InlineMath math="e_a = Q(s, a) - V_*(s)"/> sum to zero, so the estimates are unbiased as a whole, and let their
                            mean square be <InlineMath math="C > 0"/>. Then
                        </p>
                        <BlockMath math="\max_a Q(s, a) \;\ge\; V_*(s) + \sqrt{\frac{C}{m - 1}}"/>
                        <Terms items={[
                            ["Q(s, a)", "estimated value of action a"],
                            ["V_*(s)", "true optimal value, equal for all actions here"],
                            ["m", "number of actions"],
                            ["C", "mean squared error, the sum of the squared errors divided by m"],
                        ]}/>
                        <p>
                            <strong>Step 1.</strong> Suppose instead that <InlineMath math="\max_a e_a < c"/> with{" "}
                            <InlineMath math="c = \sqrt{C/(m-1)}"/>. Let <InlineMath math="k"/> be the number of positive errors. The errors
                            sum to zero and are not all zero, so <InlineMath math="1 \le k \le m - 1"/>.
                        </p>
                        <p>
                            <strong>Step 2.</strong> The positive errors sum to less than <InlineMath math="kc"/>. The negative ones have the
                            same total size, so each of them is smaller than <InlineMath math="kc"/> in size too. Hence
                        </p>
                        <BlockMath math="\sum_a e_a^2 \;<\; k c^2 + (kc)(kc) = k(k+1)\, c^2 \;\le\; (m-1)\, m\, \frac{C}{m-1} = mC"/>
                        <Terms items={[
                            ["e_a", "error of the estimate for action a"],
                            ["k", "number of positive errors, at most m - 1"],
                            ["c", "the assumed upper limit of the errors"],
                            ["m, C", "number of actions and mean squared error"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> This contradicts <InlineMath math="\sum_a e_a^2 = mC"/>. So the maximum is too high by
                            at least <InlineMath math="c"/> for any error of this kind, random or not.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            van Hasselt et al.(2016)의 정리 1이다. 행동이 <InlineMath math="m \ge 2"/>개이고 참 optimal value가 모두{" "}
                            <InlineMath math="V_*(s)"/>로 같은 상태를 생각한다. 오차 <InlineMath math="e_a = Q(s, a) - V_*(s)"/>를 모두
                            더하면 0이고, 즉 전체로는 치우치지 않았고, 제곱의 평균은 <InlineMath math="C > 0"/>이라고 하자. 그러면 다음이
                            성립한다.
                        </p>
                        <BlockMath math="\max_a Q(s, a) \;\ge\; V_*(s) + \sqrt{\frac{C}{m - 1}}"/>
                        <Terms items={[
                            ["Q(s, a)", "행동 a의 value를 추정한 값"],
                            ["V_*(s)", "참 optimal value. 여기서는 모든 행동이 같다"],
                            ["m", "행동의 개수"],
                            ["C", "오차 제곱의 평균. 제곱합을 m으로 나눈 값이다"],
                        ]}/>
                        <p>
                            <strong>1단계.</strong> 반대로 <InlineMath math="c = \sqrt{C/(m-1)}"/>에 대해{" "}
                            <InlineMath math="\max_a e_a < c"/>라고 가정한다. 양수인 오차의 개수를 <InlineMath math="k"/>라 하자. 오차의 합이
                            0이고 전부 0은 아니므로 <InlineMath math="1 \le k \le m - 1"/>이다.
                        </p>
                        <p>
                            <strong>2단계.</strong> 양수인 오차의 합은 <InlineMath math="kc"/>보다 작다. 음수인 오차의 크기를 모두 더해도 이와
                            같으므로, 하나하나의 크기도 <InlineMath math="kc"/>보다 작다. 따라서 다음과 같다.
                        </p>
                        <BlockMath math="\sum_a e_a^2 \;<\; k c^2 + (kc)(kc) = k(k+1)\, c^2 \;\le\; (m-1)\, m\, \frac{C}{m-1} = mC"/>
                        <Terms items={[
                            ["e_a", "행동 a의 추정 오차"],
                            ["k", "양수인 오차의 개수. 많아야 m - 1이다"],
                            ["c", "오차의 상한이라고 가정한 값"],
                            ["m, C", "행동의 개수와 오차 제곱의 평균"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 이 결과는 <InlineMath math="\sum_a e_a^2 = mC"/>와 모순이다. 그러므로 위 조건을 만족하는
                            오차라면 무작위든 아니든 최댓값은 적어도 <InlineMath math="c"/>만큼 높다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The task and the learning signal are those of the DQN page: cart-pole, −1 for a fall and 0 otherwise. The run is
                        shorter, 20 000 steps, so that differences in speed remain visible. With this reward no true value is above 0,
                        and every positive prediction is an overestimate. The table gives means over five seeds.
                    </p>
                </>}
                ko={<>
                    <p>
                        과제와 학습 신호는 DQN 페이지와 같다. cart-pole에서 넘어지면 −1, 나머지는 모두 0이다. 학습 속도의 차이가 보이도록 전체
                        스텝은 20,000으로 줄였다. 이 보상에서는 true value가 0보다 클 수 없으므로, 예측이 양수이면 모두 overestimation이다.
                        표의 값은 seed 다섯 개의 평균이다.
                    </p>
                </>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead>
                    <tr>
                        <th>{t("Switched on", "켠 것")}</th>
                        <th>{t("Return, steps 2k–4k", "return, 2천~4천 스텝")}</th>
                        <th>{t("Return, steps 8k–10k", "return, 8천~1만 스텝")}</th>
                        <th>{t("Return, last 2k steps", "return, 마지막 2천 스텝")}</th>
                        <th>{t("Mean Q, last 2k steps", "Q 평균, 마지막 2천 스텝")}</th>
                    </tr>
                    </thead>
                    <tbody>
                    {RESULTS.map(([name, early, middle, late, meanQ]) => (
                        <tr key={name.en}>
                            <td>{t(name.en, name.ko)}</td><td>{early}</td><td>{middle}</td><td>{late}</td><td>{meanQ.toFixed(2)}</td>
                        </tr>
                    ))}
                    </tbody>
                </table>
            </div>
            <T
                en={<>
                    <ul>
                        <li><strong>3-step returns</strong> helped most on this task. A fall is the only signal, and it reaches earlier
                            states sooner. The mean prediction is also the only one of the single changes that ends below 0.</li>
                        <li><strong>Double DQN</strong> lowered the mean prediction and all five seeds ended at 200. Plain DQN ended lower on
                            two of the five. The prediction is still above 0, as expected from two correlated networks.</li>
                        <li><strong>Prioritized replay</strong> was a little better than plain DQN from the middle of the run on. In the last
                            2000 steps one seed fell back to 177.</li>
                        <li><strong>Dueling networks</strong> did not help. One seed ended at 120, and the mean prediction rose to 0.70.
                            A likely reason is that cart-pole has only two actions, so there is little to share. Each stream also has only half the units.</li>
                        <li><strong>All four</strong> together were no better than 3-step returns alone, and slower to compute.</li>
                    </ul>
                    <p>
                        Five seeds on one small task separate large effects only. The order of Double DQN and prioritized replay could
                        change with other seeds, and none of this ranks the methods on harder problems. The switches are independent, so try
                        other combinations with the <code>seed</code> button.
                    </p>
                </>}
                ko={<>
                    <ul>
                        <li><strong>3-step return</strong>의 효과가 이 과제에서 가장 컸다. 신호는 넘어질 때 받는 −1뿐인데 그 신호가 앞쪽
                            상태까지 더 빨리 전해진다. 하나만 켠 경우 중 예측 평균이 0 아래에서 끝난 것도 이것뿐이다.</li>
                        <li><strong>Double DQN</strong>은 예측 평균을 낮췄고, seed 다섯 개가 모두 200에서 끝났다. DQN은 다섯 중 둘이 그보다
                            낮게 끝났다. 예측은 여전히 0보다 크다. 두 신경망의 오차가 서로 상관이 있으니 예상한 결과다.</li>
                        <li><strong>Prioritized replay</strong>는 학습 중반 이후로 DQN보다 조금 나았다. 마지막 2천 스텝에서 seed 하나가
                            177로 떨어졌다.</li>
                        <li><strong>Dueling network</strong>는 도움이 되지 않았다. seed 하나는 120에서 끝났고 예측 평균은 0.70까지 올랐다.
                            cart-pole은 행동이 둘뿐이어서 공유할 것이 별로 없기 때문으로 보인다. stream마다 유닛이 절반인 것도 원인일 수 있다.</li>
                        <li><strong>네 가지를 모두 켜도</strong> 3-step return만 켠 것보다 낫지 않았고 계산은 더 오래 걸렸다.</li>
                    </ul>
                    <p>
                        작은 과제 하나를 seed 다섯 개로 돌린 결과라 큰 차이만 믿을 수 있다. Double DQN과 prioritized replay의 순서는 다른
                        seed에서 바뀔 수 있고, 더 어려운 문제에서의 순위도 알 수 없다. 스위치는 서로 독립이므로 <code>seed</code> 버튼과
                        함께 다른 조합도 실행할 수 있다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="dqn_extensions"
                label={t("DQN with four extensions on cart-pole", "네 가지 확장을 켜고 끄는 cart-pole DQN")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "double", values: [true, false]},
                    {name: "dueling", values: [true, false]},
                    {name: "prioritized", values: [true, false]},
                    {name: "n_step", values: [1, 3, 10]},
                ]}
                charts={[
                    {
                        title: {en: "Return per episode", ko: "episode별 return"}, smooth: 10, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Predicted Q (true values are at most 0)", ko: "예측한 Q (true value는 0 이하)"}, smooth: 5,
                        series: [
                            {metric: "mean_q", label: {en: "minibatch mean", ko: "minibatch 평균"}},
                            {metric: "max_q", label: {en: "minibatch maximum", ko: "minibatch 최댓값"}, dashed: true},
                        ],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />
            <T
                en={<p>
                    Compared with the papers, the network is a small fully connected one, the dueling gradient rescaling is left out, and the
                    importance weights are normalized within the minibatch. The step size decreases linearly to 0 as on the DQN page.
                </p>}
                ko={<p>
                    논문과 다른 점은 다음과 같다. 신경망이 작은 fully connected network이고, dueling에서 기울기 크기를 조절하는 단계가 없고,
                    importance weight는 minibatch 안에서 정규화한다. step size는 DQN 페이지처럼 0까지 일정하게 줄인다.
                </p>}
            />

            <h2>Implementation</h2>
            <Source section="value_based" slug="dqn_extensions" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    H. van Hasselt, A. Guez, D. Silver,{" "}
                    <a href="https://doi.org/10.1609/aaai.v30i1.10295" target="_blank" rel="noopener noreferrer">
                        <em>Deep Reinforcement Learning with Double Q-Learning</em></a>, AAAI 2016.
                </li>
                <li>
                    Z. Wang, T. Schaul, M. Hessel, H. van Hasselt, M. Lanctot, N. de Freitas,{" "}
                    <a href="https://arxiv.org/abs/1511.06581" target="_blank" rel="noopener noreferrer">
                        <em>Dueling Network Architectures for Deep Reinforcement Learning</em></a>, ICML 2016.
                </li>
                <li>
                    T. Schaul, J. Quan, I. Antonoglou, D. Silver,{" "}
                    <a href="https://arxiv.org/abs/1511.05952" target="_blank" rel="noopener noreferrer">
                        <em>Prioritized Experience Replay</em></a>, ICLR 2016.
                </li>
                <li>
                    M. Hessel et al.,{" "}
                    <a href="https://doi.org/10.1609/aaai.v32i1.11796" target="_blank" rel="noopener noreferrer">
                        <em>Rainbow: Combining Improvements in Deep Reinforcement Learning</em></a>, AAAI 2018.
                </li>
            </ul>
        </>
    )
}

export default DqnExtensionsPage
