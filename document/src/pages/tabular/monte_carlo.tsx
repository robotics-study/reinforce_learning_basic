import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {RobotGridScene} from "../../components/lab/scenes";
import {EstimatesScene} from "../../components/lab/scenes_tabular";
import python from "../../../../python/rl/tabular/monte_carlo.py?raw";
import typescript from "../../libs/rl/algorithms/tabular/monte_carlo.ts?raw";

const PSEUDOCODE = `Q[s, a] = 0, N[s, a] = 0 for every state and action
for each episode:
    follow the epsilon-greedy policy of Q until the episode ends       # 1
    G = 0
    for t = T-1, T-2, ..., 0:                                          # 2
        G = R[t+1] + gamma * G
        if (S[t], A[t]) also occurs before time t: continue            # 3
        N[S[t], A[t]] += 1
        Q[S[t], A[t]] += (G - Q[S[t], A[t]]) / N[S[t], A[t]]           # 4`

const MonteCarloPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The value of a state is an expected return, and an expectation can be estimated by averaging samples. Monte
                    Carlo methods play complete episodes, record the return that followed each visit, and average. They use no
                    transition model and no estimate of any other state. The price is that nothing is learned before the episode
                    ends, and that a single return depends on every random event along the way.
                </p>}
                ko={<p>
                    상태의 value는 return의 기댓값이고, 기댓값은 sample을 평균해서 추정할 수 있다. Monte Carlo 방법은 episode를 끝까지
                    진행한 다음, 방문한 상태마다 그 뒤에 받은 return을 기록해 평균을 낸다. transition 모델도, 다른 상태의 추정값도 쓰지
                    않는다. 대신 episode가 끝나기 전에는 아무것도 배우지 못하고, return 하나하나가 도중에 일어난 모든 우연의 영향을
                    받는다.
                </p>}
            />

            <h2>{t("Averaging Returns", "return의 평균으로 value 추정하기")}</h2>
            <T
                en={<>
                    <p>
                        Follow a fixed policy and look at the return after each visit to a state. Its mean is the value of the
                        state by definition, so the sample average is a natural estimate. It can be kept up to date without storing
                        old returns:
                    </p>
                    <BlockMath math="\begin{gathered} G_t = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{T-t-1} R_T \\[4pt] V(S_t) \leftarrow V(S_t) + \frac{1}{N(S_t)}\big[\,G_t - V(S_t)\,\big] \end{gathered}"/>
                    <Terms items={[
                        ["G_t", "return: the discounted sum of the rewards after time t"],
                        ["R_{t+1}, \\dots, R_T", "rewards of the episode, which ends at time T"],
                        ["\\gamma", "discount factor in [0, 1]"],
                        ["S_t", "state visited at time t"],
                        ["V(S_t)", "current estimate of the value of that state"],
                        ["N(S_t)", "number of returns averaged for that state, this one included"],
                    ]}/>
                    <p>
                        A state can occur several times in one episode. <strong>First-visit</strong> Monte Carlo uses only the
                        return after the first occurrence. These returns are independent and have the right mean, so their average
                        is unbiased, and its standard error falls as <InlineMath math="1/\sqrt{N}"/>.{" "}
                        <strong>Every-visit</strong> Monte Carlo uses all occurrences. Returns from the same episode overlap, and
                        long episodes contribute more of them, so the average is biased for a finite number of episodes. The bias
                        vanishes in the limit (Singh &amp; Sutton, 1996).
                    </p>
                </>}
                ko={<>
                    <p>
                        정책을 고정하고 어떤 상태를 방문할 때마다 그 뒤의 return을 본다. 이 값의 평균이 곧 state value의 정의이므로
                        sample mean을 추정값으로 쓰면 된다. 지난 return을 저장하지 않고도 평균을 갱신할 수 있다.
                    </p>
                    <BlockMath math="\begin{gathered} G_t = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{T-t-1} R_T \\[4pt] V(S_t) \leftarrow V(S_t) + \frac{1}{N(S_t)}\big[\,G_t - V(S_t)\,\big] \end{gathered}"/>
                    <Terms items={[
                        ["G_t", "return. 시각 t 이후에 받은 보상의 discounted sum"],
                        ["R_{t+1}, \\dots, R_T", "시각 T에 끝나는 episode의 보상들"],
                        ["\\gamma", "0과 1 사이의 discount factor"],
                        ["S_t", "시각 t에 방문한 상태"],
                        ["V(S_t)", "그 상태의 value를 추정한 현재 값"],
                        ["N(S_t)", "이번 것을 포함해 그 상태에서 평균한 return의 개수"],
                    ]}/>
                    <p>
                        한 episode 안에서 같은 상태를 여러 번 지날 수 있다. <strong>first-visit</strong> Monte Carlo는 처음 방문한
                        뒤의 return만 쓴다. 이 값들은 서로 독립이고 평균이 참값과 같으므로 편향이 없고, 표준오차는{" "}
                        <InlineMath math="1/\sqrt{N}"/>에 비례해 줄어든다. <strong>every-visit</strong> Monte Carlo는 방문할 때마다
                        return을 쓴다. 같은 episode에서 나온 return은 서로 겹치고, 긴 episode일수록 sample을 많이 내놓는다. 그래서
                        episode 수가 유한하면 편향이 있다. 이 편향은 episode가 늘면 사라진다(Singh &amp; Sutton, 1996).
                    </p>
                </>}
            />

            <h2>{t("Control with ε-Soft Policies", "ε-soft 정책을 쓰는 control")}</h2>
            <T
                en={<>
                    <p>
                        To choose actions without a model we need action values, so the average is taken per state-action pair. A
                        deterministic policy would then never try most of the pairs. The usual remedy is to keep every action
                        possible: a policy is <strong><InlineMath math="\varepsilon"/>-soft</strong> if each action has probability
                        at least <InlineMath math="\varepsilon/|A|"/>. After every episode the policy becomes{" "}
                        <InlineMath math="\varepsilon"/>-greedy for the new averages:
                    </p>
                    <BlockMath math="\pi(a \mid s) = \begin{cases} 1 - \varepsilon + \varepsilon/|A| & a = \arg\max_{a'} Q(s, a') \\ \varepsilon/|A| & \text{otherwise} \end{cases}"/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", "probability of action a in state s"],
                        ["Q(s, a')", "average return observed after taking action a' in s"],
                        ["\\varepsilon", <><strong>new term</strong>: share of the decisions made uniformly at random</>],
                        ["|A|", "number of actions"],
                    ]}/>
                    <p>
                        Evaluation and improvement alternate, as in policy iteration, but evaluation is cut short after one
                        episode. Because the policy keeps exploring, the best it can become is the best{" "}
                        <InlineMath math="\varepsilon"/>-soft policy. Its values include the cost of its own random moves, so they
                        lie below <InlineMath math="q_*"/>.
                    </p>
                    <p>
                        The average with weight <InlineMath math="1/N"/> also remembers returns from early, poor policies. A constant
                        step size <InlineMath math="\alpha"/> forgets them exponentially, at the price of an estimate that keeps
                        fluctuating.
                    </p>
                </>}
                ko={<>
                    <p>
                        모델 없이 행동을 고르려면 action value가 필요하다. 그래서 평균을 상태-행동 쌍마다 따로 낸다. 그런데 정책이
                        deterministic하면 대부분의 쌍을 한 번도 시도하지 않는다. 흔한 해결책은 모든 행동의 확률을 0보다 크게 두는 것이다. 모든
                        행동의 확률이 <InlineMath math="\varepsilon/|A|"/> 이상인 정책을{" "}
                        <strong><InlineMath math="\varepsilon"/>-soft</strong> 정책이라고 한다. episode가 끝날 때마다 새 평균에 대한{" "}
                        <InlineMath math="\varepsilon"/>-greedy 정책으로 바꾼다.
                    </p>
                    <BlockMath math="\pi(a \mid s) = \begin{cases} 1 - \varepsilon + \varepsilon/|A| & a = \arg\max_{a'} Q(s, a') \\ \varepsilon/|A| & \text{otherwise} \end{cases}"/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", "상태 s에서 행동 a를 할 확률"],
                        ["Q(s, a')", "s에서 a'를 한 뒤에 관측한 return의 평균"],
                        ["\\varepsilon", <><strong>새로 추가된 항</strong>. 행동을 균일하게 무작위로 고르는 비율</>],
                        ["|A|", "행동의 수"],
                    ]}/>
                    <p>
                        policy iteration처럼 평가와 개선을 번갈아 하되, 평가를 episode 하나만에 끊는다. 정책이 exploration을 멈추지 않으므로
                        도달할 수 있는 최선은 <InlineMath math="\varepsilon"/>-soft 정책 가운데 가장 좋은 것이다. 스스로 섞는 무작위
                        행동의 손해가 value에 들어 있어서 이 값은 <InlineMath math="q_*"/>보다 낮다.
                    </p>
                    <p>
                        가중치가 <InlineMath math="1/N"/>인 평균에는 초기의 나쁜 정책이 받은 return도 계속 남아 있다. step size{" "}
                        <InlineMath math="\alpha"/>를 상수로 두면 오래된 return은 지수적으로 잊히지만 추정값이 계속 흔들린다.
                    </p>
                </>}
            />

            <h2>{t("Off-Policy Evaluation by Importance Sampling", "Importance sampling을 쓰는 off-policy evaluation")}</h2>
            <T
                en={<>
                    <p>
                        Suppose the episodes come from a behaviour policy <InlineMath math="b"/>, but we want the value of another
                        policy <InlineMath math="\pi"/>. The returns then have the wrong distribution. The probability of a
                        trajectory is a product of policy and transition probabilities, and the transition part cancels in the
                        ratio:
                    </p>
                    <BlockMath math="\rho_t = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)\, p(S_{k+1} \mid S_k, A_k)}{b(A_k \mid S_k)\, p(S_{k+1} \mid S_k, A_k)} = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}"/>
                    <Terms items={[
                        ["\\rho_t", <><strong>new term</strong>: importance sampling ratio of the trajectory after time t</>],
                        ["\\pi", "target policy, the one to be evaluated"],
                        ["b", "behaviour policy that generated the episode; it must give positive probability to every action that π can take"],
                        ["p(S_{k+1} \\mid S_k, A_k)", "transition probability, unknown but the same in both products"],
                        ["S_k, A_k", "state and action at time k"],
                        ["T", "end of the episode"],
                    ]}/>
                    <p>
                        Weighting by this ratio corrects the mean:{" "}
                        <InlineMath math="\mathbb{E}_b[\rho_t G_t \mid S_t = s] = v_\pi(s)"/>. There are two ways to average the
                        weighted returns of <InlineMath math="n"/> episodes:
                    </p>
                    <BlockMath math="V_{\text{ord}}(s) = \frac{1}{n}\sum_{i=1}^{n} \rho_i G_i \qquad\qquad V_{\text{wgt}}(s) = \frac{\sum_{i=1}^{n} \rho_i G_i}{\sum_{i=1}^{n} \rho_i}"/>
                    <Terms items={[
                        ["V_{\\text{ord}}", "ordinary importance sampling: divide by the number of returns"],
                        ["V_{\\text{wgt}}", <><strong>new term</strong>: weighted importance sampling, which divides by the sum of the ratios</>],
                        ["G_i", "return after the first visit to s in episode i"],
                        ["\\rho_i", "ratio of that part of the episode"],
                        ["n", "number of episodes that visited s"],
                    ]}/>
                    <p>
                        <strong>Ordinary</strong> importance sampling is unbiased. A ratio is a product with one factor per step, so
                        it can be enormous, and the variance can be infinite even when all returns are bounded (second proof
                        below). <strong>Weighted</strong> importance sampling is a weighted mean of observed returns, so it never
                        leaves their range. It is biased. After one episode it equals the return of that episode whatever the ratio
                        is. The bias goes to zero as <InlineMath math="n"/> grows, and in practice its error is usually much
                        smaller.
                    </p>
                    <p>
                        If <InlineMath math="\pi"/> is deterministic, one deviating action makes the ratio zero and the return is
                        lost. The longer the episode, the rarer the survivors. That is the reason why off-policy Monte Carlo is
                        slow, and why the one-step methods on the following pages are preferred for off-policy control.
                    </p>
                </>}
                ko={<>
                    <p>
                        behaviour policy <InlineMath math="b"/>로 모은 episode를 가지고 다른 정책 <InlineMath math="\pi"/>의 value를
                        알고 싶다고 하자. 그대로 평균하면 return의 분포가 맞지 않는다. trajectory의 확률은 정책의 확률과 transition probability를 곱한
                        값인데, 두 정책의 비를 구하면 transition probability는 약분된다.
                    </p>
                    <BlockMath math="\rho_t = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)\, p(S_{k+1} \mid S_k, A_k)}{b(A_k \mid S_k)\, p(S_{k+1} \mid S_k, A_k)} = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}"/>
                    <Terms items={[
                        ["\\rho_t", <><strong>새로 추가된 항</strong>. 시각 t 이후 trajectory의 importance sampling ratio</>],
                        ["\\pi", "평가하려는 target policy"],
                        ["b", "episode를 만든 behaviour policy. π가 할 수 있는 행동에는 모두 양의 확률을 주어야 한다"],
                        ["p(S_{k+1} \\mid S_k, A_k)", "transition probability. 값은 모르지만 분자와 분모에서 같다"],
                        ["S_k, A_k", "시각 k의 상태와 행동"],
                        ["T", "episode가 끝나는 시각"],
                    ]}/>
                    <p>
                        이 비를 곱하면 평균이 맞는다. 즉 <InlineMath math="\mathbb{E}_b[\rho_t G_t \mid S_t = s] = v_\pi(s)"/>이다.
                        episode <InlineMath math="n"/>개의 return을 평균하는 방법은 두 가지다.
                    </p>
                    <BlockMath math="V_{\text{ord}}(s) = \frac{1}{n}\sum_{i=1}^{n} \rho_i G_i \qquad\qquad V_{\text{wgt}}(s) = \frac{\sum_{i=1}^{n} \rho_i G_i}{\sum_{i=1}^{n} \rho_i}"/>
                    <Terms items={[
                        ["V_{\\text{ord}}", "ordinary importance sampling. return의 개수로 나눈다"],
                        ["V_{\\text{wgt}}", <><strong>새로 추가된 항</strong>. weighted importance sampling. 비의 합으로 나눈다</>],
                        ["G_i", "episode i에서 s를 처음 방문한 뒤의 return"],
                        ["\\rho_i", "그 구간의 importance sampling ratio"],
                        ["n", "s를 방문한 episode의 수"],
                    ]}/>
                    <p>
                        <strong>Ordinary</strong> importance sampling은 편향이 없다. 하지만 비는 스텝마다 하나씩 곱해 만든 값이라 아주
                        커질 수 있다. return이 모두 유한한 범위 안에 있어도 분산이 무한대일 수 있다(아래 두 번째 증명).{" "}
                        <strong>Weighted</strong> importance sampling은 관측한 return의 가중평균이므로 그 범위를 벗어나지 않는다. 대신
                        편향이 있다. episode가 하나뿐이면 비가 얼마든 그 episode의 return이 그대로 추정값이 된다. 편향은{" "}
                        <InlineMath math="n"/>이 커지면 0으로 가고, 실제 오차는 대개 이쪽이 훨씬 작다.
                    </p>
                    <p>
                        <InlineMath math="\pi"/>가 deterministic하면 행동이 한 번만 달라도 비가 0이 되어 그 return은 버려진다. episode가
                        길수록 살아남는 것이 드물다. off-policy Monte Carlo가 느린 이유이고, off-policy control에 뒤에서 다룰 한 스텝
                        방법을 주로 쓰는 이유이기도 하다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No bootstrapping.</strong> First-visit estimates are unbiased for a fixed policy, and an error in one
                        state does not spread to others. The variance is high because it accumulates over the whole episode.</li>
                    <li><strong>Prediction converges</strong> to <InlineMath math="v_\pi"/> by the law of large numbers when every
                        state keeps being visited and returns have finite mean.</li>
                    <li><strong>Control</strong> improves the policy in every step of the exact version (first proof below). The
                        version in the demo changes the policy after a single episode, and the proof does not cover that.</li>
                    <li><strong>Episodes must end.</strong> A policy that walks in circles produces no return. The demo stops an
                        episode after 1,000 steps and uses the truncated sum as if it were complete. This underestimates the
                        cost of endless wandering, most of all for visits shortly before the cut.</li>
                    <li><strong>Cost</strong>: <InlineMath math="O(1)"/> per step to update, plus <InlineMath math="O(|A|)"/> to act.
                        The memory is <InlineMath math="O(|S||A|)"/> for the table and <InlineMath math="O(T)"/> for the current
                        episode.</li>
                </ul>}
                ko={<ul>
                    <li><strong>bootstrap을 하지 않는다.</strong> 정책이 고정되어 있으면 first-visit 추정에는 편향이 없고, 한 상태의
                        오차가 다른 상태로 번지지도 않는다. 대신 episode 전체의 우연이 쌓이므로 분산이 크다.</li>
                    <li><strong>Prediction은 수렴한다.</strong> 모든 상태를 계속 방문하고 return의 평균이 유한하면 큰 수의 법칙에 따라{" "}
                        <InlineMath math="v_\pi"/>로 간다.</li>
                    <li><strong>Control</strong>은 평가를 정확히 할 때 단계마다 정책이 나빠지지 않는다(아래 첫 번째 증명). 데모는 episode
                        하나마다 정책을 바꾸는데, 이 증명은 그 경우를 다루지 않는다.</li>
                    <li><strong>episode가 끝나야 한다.</strong> 제자리를 맴도는 정책에서는 return이 나오지 않는다. 데모는 1,000스텝에서
                        episode를 끊고 그때까지의 합을 온전한 return처럼 쓴다. 그래서 끝없이 헤매는 행동의 손해를 실제보다 작게
                        본다. 끊기기 직전에 방문한 상태일수록 그 차이가 크다.</li>
                    <li><strong>비용</strong>: 갱신에는 스텝마다 <InlineMath math="O(1)"/>, 행동을 고르는 데는{" "}
                        <InlineMath math="O(|A|)"/>가 든다. 메모리는 표에 <InlineMath math="O(|S||A|)"/>, 진행 중인 episode를
                        저장하는 데 <InlineMath math="O(T)"/>이다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    First-visit Monte Carlo control. The policy is never stored, because it is implied by <InlineMath math="Q"/>.
                </p>}
                ko={<p>
                    first-visit Monte Carlo control다. 정책은 <InlineMath math="Q"/>에서 바로 나오므로 따로 저장하지 않는다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Play a whole episode with the current table. Ties are broken at random, otherwise the first policy runs into
                        the same wall until the step limit.</li>
                    <li>Go through the episode backwards. Each return then follows from the next one with a single addition.</li>
                    <li>Skip the pair unless this is its first occurrence. The test looks at earlier times, although the loop runs
                        backwards. Checking the pairs already processed by the loop would keep the last visit instead, a common
                        mistake. The code below computes the returns backwards and then updates in forward order.</li>
                    <li>Update the running average. The new table defines the policy of the next episode.</li>
                </ol>}
                ko={<ol>
                    <li>지금의 표로 episode 하나를 끝까지 진행한다. 동점은 무작위로 고른다. 그러지 않으면 첫 정책이 스텝 제한에 걸릴
                        때까지 같은 벽에 부딪힌다.</li>
                    <li>episode를 뒤에서 앞으로 훑는다. 그러면 바로 뒤의 return에 덧셈 한 번만 하면 된다.</li>
                    <li>이번이 첫 방문이 아니면 건너뛴다. 루프는 거꾸로 돌지만 확인할 것은 더 이른 시각이다. 루프가 이미 처리한 쌍인지를
                        확인하면 첫 방문이 아니라 마지막 방문이 남는다. 흔한 실수다. 아래 코드는 return만 거꾸로 계산하고 갱신은
                        시간 순서대로 한다.</li>
                    <li>평균을 갱신한다. 새 표가 다음 episode의 정책을 정한다.</li>
                </ol>}
            />

            <Proof title={t("ε-greedy improvement does not make an ε-soft policy worse", "ε-greedy 개선은 ε-soft 정책을 나쁘게 만들지 않는다")}>
                <T
                    en={<>
                        <p>
                            Assume that <InlineMath math="\pi"/> is <InlineMath math="\varepsilon"/>-soft with{" "}
                            <InlineMath math="\varepsilon < 1"/>, that <InlineMath math="q_\pi"/> is known exactly, and that{" "}
                            <InlineMath math="\pi'"/> is <InlineMath math="\varepsilon"/>-greedy with respect to{" "}
                            <InlineMath math="q_\pi"/>.
                        </p>
                        <p>
                            <strong>Step 1.</strong> A maximum is at least as large as any weighted average. Use the weights{" "}
                            <InlineMath math="w(a) = \frac{\pi(a \mid s) - \varepsilon/|A|}{1 - \varepsilon}"/>. They are
                            nonnegative because <InlineMath math="\pi"/> is <InlineMath math="\varepsilon"/>-soft, and they sum to 1.
                        </p>
                        <BlockMath math="\begin{gathered} \sum_a \pi'(a \mid s)\, q_\pi(s,a) = \frac{\varepsilon}{|A|}\sum_a q_\pi(s,a) + (1 - \varepsilon)\max_a q_\pi(s,a) \\[4pt] \ge \frac{\varepsilon}{|A|}\sum_a q_\pi(s,a) + (1 - \varepsilon)\sum_a w(a)\, q_\pi(s,a) \\[4pt] = \sum_a \pi(a \mid s)\, q_\pi(s,a) = v_\pi(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\pi, \\pi'", "policy before and after the improvement"],
                            ["q_\\pi(s,a), v_\\pi(s)", "action value and state value of the old policy"],
                            ["w(a)", "the weights defined above"],
                            ["\\varepsilon, |A|", "exploration rate and number of actions"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> One step of <InlineMath math="\pi'"/> followed by <InlineMath math="\pi"/> is
                            therefore at least as good as <InlineMath math="\pi"/> in every state. Applying this again at the next
                            state, and so on, gives <InlineMath math="v_{\pi'}(s) \ge v_\pi(s)"/> for all{" "}
                            <InlineMath math="s"/> (policy improvement theorem). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="\pi"/>는 <InlineMath math="\varepsilon < 1"/>인 <InlineMath math="\varepsilon"/>-soft
                            정책이고, <InlineMath math="q_\pi"/>를 정확히 안다고 가정한다. <InlineMath math="\pi'"/>는{" "}
                            <InlineMath math="q_\pi"/>에 대한 <InlineMath math="\varepsilon"/>-greedy 정책이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 최댓값은 어떤 가중평균보다도 작지 않다. 가중치로{" "}
                            <InlineMath math="w(a) = \frac{\pi(a \mid s) - \varepsilon/|A|}{1 - \varepsilon}"/>를 쓴다.{" "}
                            <InlineMath math="\pi"/>가 <InlineMath math="\varepsilon"/>-soft이므로 음수가 아니고, 모두 더하면 1이다.
                        </p>
                        <BlockMath math="\begin{gathered} \sum_a \pi'(a \mid s)\, q_\pi(s,a) = \frac{\varepsilon}{|A|}\sum_a q_\pi(s,a) + (1 - \varepsilon)\max_a q_\pi(s,a) \\[4pt] \ge \frac{\varepsilon}{|A|}\sum_a q_\pi(s,a) + (1 - \varepsilon)\sum_a w(a)\, q_\pi(s,a) \\[4pt] = \sum_a \pi(a \mid s)\, q_\pi(s,a) = v_\pi(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\pi, \\pi'", "개선하기 전과 후의 정책"],
                            ["q_\\pi(s,a), v_\\pi(s)", "이전 정책의 action value와 state value"],
                            ["w(a)", "위에서 정한 가중치"],
                            ["\\varepsilon, |A|", "exploration 비율과 행동의 수"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 따라서 어느 상태에서든 한 스텝만 <InlineMath math="\pi'"/>를 따르고 그 뒤로{" "}
                            <InlineMath math="\pi"/>를 따르는 편이 <InlineMath math="\pi"/>만 따르는 것보다 나쁘지 않다. 다음 상태에도
                            같은 논리를 되풀이해 적용하면 모든 <InlineMath math="s"/>에서{" "}
                            <InlineMath math="v_{\pi'}(s) \ge v_\pi(s)"/>이다(policy improvement theorem). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <Proof title={t("Ordinary importance sampling can have infinite variance", "Ordinary importance sampling의 분산은 무한대일 수 있다")}>
                <T
                    en={<>
                        <p>
                            Take one state and two actions (Sutton &amp; Barto, example 5.5). <em>Right</em> ends the episode with
                            reward 0. <em>Left</em> returns to the same state with probability 0.9 and reward 0, and ends with
                            probability 0.1 and reward 1. The target policy always goes left, the behaviour policy picks either
                            action with probability <InlineMath math="1/2"/>, and <InlineMath math="\gamma = 1"/>. Then{" "}
                            <InlineMath math="v_\pi = 1"/> and every return is 0 or 1.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Only episodes of <InlineMath math="k"/> left moves that end with reward 1
                            contribute. Such an episode has probability{" "}
                            <InlineMath math="(\tfrac12)^k\, 0.9^{k-1}\, 0.1"/> and ratio <InlineMath math="2^k"/>.
                        </p>
                        <p><strong>Step 2.</strong> The second moment of one weighted return is</p>
                        <BlockMath math="\mathbb{E}_b\big[(\rho G)^2\big] = \sum_{k=1}^{\infty} \Big(\frac12\Big)^{k} 0.9^{k-1}\, 0.1\, \big(2^k\big)^2 = 0.2 \sum_{k=1}^{\infty} 1.8^{\,k-1} = \infty"/>
                        <Terms items={[
                            ["\\rho", "importance sampling ratio of the episode"],
                            ["G", "its return, 0 or 1"],
                            ["k", "number of left moves before the episode ends"],
                            ["\\mathbb{E}_b", "expectation over episodes of the behaviour policy"],
                        ]}/>
                        <p>
                            The mean is 1, so the variance is infinite, and averaging more episodes never gives a finite standard
                            error. The weighted estimate is a mean of returns with nonzero ratio, all of which equal 1. It is exact
                            from the first such episode on. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            상태 하나와 행동 두 개가 있다(Sutton &amp; Barto, 예제 5.5). <em>오른쪽</em>은 보상 0으로 episode를 끝낸다.{" "}
                            <em>왼쪽</em>은 확률 0.9로 보상 0을 받고 같은 상태로 돌아오며, 확률 0.1로 보상 1을 받고 끝난다. target
                            policy는 늘 왼쪽으로 가고 behaviour policy는 두 행동을 <InlineMath math="1/2"/>씩 고른다.{" "}
                            <InlineMath math="\gamma = 1"/>이면 <InlineMath math="v_\pi = 1"/>이고, return은 항상 0 또는 1이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 왼쪽으로만 <InlineMath math="k"/>번 가서 보상 1로 끝난 episode만 합에 기여한다. 이런
                            episode의 확률은 <InlineMath math="(\tfrac12)^k\, 0.9^{k-1}\, 0.1"/>이고 비는{" "}
                            <InlineMath math="2^k"/>이다.
                        </p>
                        <p><strong>2단계.</strong> 가중한 return 하나의 second moment를 구한다.</p>
                        <BlockMath math="\mathbb{E}_b\big[(\rho G)^2\big] = \sum_{k=1}^{\infty} \Big(\frac12\Big)^{k} 0.9^{k-1}\, 0.1\, \big(2^k\big)^2 = 0.2 \sum_{k=1}^{\infty} 1.8^{\,k-1} = \infty"/>
                        <Terms items={[
                            ["\\rho", "episode의 importance sampling ratio"],
                            ["G", "그 episode의 return. 0 또는 1이다"],
                            ["k", "episode가 끝날 때까지 왼쪽으로 간 횟수"],
                            ["\\mathbb{E}_b", "behaviour policy가 만드는 episode에 대한 기댓값"],
                        ]}/>
                        <p>
                            평균이 1이므로 분산은 무한대다. episode를 아무리 많이 평균해도 표준오차가 유한해지지 않는다. weighted 추정은
                            비가 0이 아닌 return들의 평균이고, 그 return은 모두 1이다. 그런 episode가 처음 나온 순간부터 정확한 값을
                            낸다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        <strong>Control.</strong> The first episodes are random walks that often reach the limit of 1,000 steps. In ten runs with different seeds the shortest path appeared after 10 to 53 episodes nine times, and once only after 175. All colored cells change
                        at once when an episode ends. Set <code>epsilon</code> to 0 and the greedy policy
                        walks in circles: at least 499 of 500 episodes ran into the limit in each of six runs.
                    </p>
                    <p>
                        With <code>first_visit</code> off, four of the six runs had no path to the goal after 500 episodes. The
                        step limit is to blame. In an episode that wanders until the cut, the later visits see only a small part
                        of the cost, and every-visit averaging counts all of them. Raise <code>max_steps</code> to 10,000 and all
                        six runs find the shortest path, after 17 to 252 episodes.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>Control.</strong> 처음 몇 episode는 무작위로 헤매다가 1,000스텝 제한에 걸리는 일이 많다. seed를 바꿔 열 번 돌렸을 때 최단 경로는 아홉 번은 10~53번째 episode에서, 한 번은 175번째에서야 나왔다. episode가 끝나는 순간 지나온 칸의 색이 한꺼번에 바뀐다.{" "}
                        <code>epsilon</code>을 0으로 두면 greedy 정책이 같은 자리를 맴돈다. 여섯 번 돌려 보니 모두 500 episode 가운데
                        499개 이상이 스텝 제한에 걸렸다.
                    </p>
                    <p>
                        <code>first_visit</code>을 끄면 여섯 번 중 네 번은 500 episode 뒤에도 목표로 가는 경로가 없었다. 원인은
                        스텝 제한이다. 끊길 때까지 헤맨 episode에서 나중에 방문한 상태는 손해의 일부만 보는데, every-visit은 그런
                        방문까지 모두 평균에 넣는다. <code>max_steps</code>를 10,000으로 올리면 여섯 번 모두 17~252번째 episode에서
                        최단 경로를 찾는다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="monte_carlo" fps={12} editableGrid
                label={t("Monte Carlo control on a grid world", "grid world의 Monte Carlo control")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "grid", values: ["maze", "open", "classic"]},
                    {name: "epsilon", values: [0, 0.1, 0.3]},
                    {name: "first_visit", values: [true, false]},
                    {name: "alpha", values: [0, 0.1]},
                    {name: "max_steps", values: [1000, 10000]},
                ]}
                charts={[
                    {
                        title: {en: "Return per episode", ko: "episode별 return"}, smooth: 10,
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Estimated value of the start", ko: "출발 상태의 추정한 value"},
                        series: [{metric: "start_value", label: {en: "max Q(start)", ko: "max Q(start)"}}],
                    },
                ]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <RobotGridScene grid={grid} q={frame.arrays.q} walks={[{states: frame.arrays.path}]}
                                    onToggleWall={onToggleWall}/>
                )}
            />
            <T
                en={<p>
                    <strong>Off-policy evaluation.</strong> The target is the optimal deterministic policy of the 4×3 world with
                    slipping. Its true value comes from value iteration on the known model. Each dot is the estimate of one of 100
                    independent runs. On-policy Monte Carlo is shown for reference and uses its own episodes of the target policy.
                    With <code>epsilon</code> at 0.5 the RMS error after 100 episodes was 0.36 to 0.41 for ordinary, 0.09 to 0.16 for
                    weighted, and about 0.02 for on-policy sampling (four seeds). At <code>epsilon</code> = 1 hardly any episode follows
                    the target to the end. Most estimates then stay at 0, where a run without a usable return is placed, and a
                    few ordinary estimates fly out of the plot (hollow dots at the edge).
                </p>}
                ko={<p>
                    <strong>Off-policy evaluation.</strong> 평가 대상은 미끄러지는 4×3 세계의 deterministic optimal policy이고, 참값은 알려진 모델에 value
                    iteration을 돌려 구한다. 점 하나가 독립 실행 100개 가운데 하나의 추정값이다. on-policy Monte Carlo는 비교용이며 target
                    policy로 따로 모은 episode를 쓴다. <code>epsilon</code>이 0.5일 때 100 episode 뒤의 RMS 오차는 seed 네 개에서 ordinary가
                    0.36~0.41, weighted가 0.09~0.16, on-policy가 약 0.02였다. <code>epsilon</code>을 1로 하면 끝까지 target policy와 같은
                    행동을 하는 episode가 거의 없다. 쓸 수 있는 return이 없는 실행은 0으로 표시하므로 대부분의 점이 0에 머물고, ordinary
                    추정값 몇 개는 그림 밖으로 튀어 나간다(가장자리의 속이 빈 점).
                </p>}
            />
            <TrainingLab
                slug="monte_carlo" fps={12} overrides={{task: "evaluate", grid: "classic", epsilon: 0.5}}
                label={t("Ordinary and weighted importance sampling", "ordinary와 weighted importance sampling")}
                xLabel={{en: "episodes per run", ko: "실행마다 쓴 episode 수"}}
                controls={[
                    {name: "epsilon", label: {en: "epsilon of the behaviour policy", ko: "behaviour policy의 epsilon"}, values: [0.1, 0.3, 0.5, 1]},
                    {name: "first_visit", values: [true, false]},
                ]}
                charts={[{
                    title: {en: "RMS error over 100 runs", ko: "실행 100개의 RMS 오차"}, yRange: [0, 1.5],
                    series: [
                        {metric: "rms_ordinary", label: {en: "ordinary", ko: "ordinary"}},
                        {metric: "rms_weighted", label: {en: "weighted", ko: "weighted"}},
                        {metric: "rms_on_policy", label: {en: "on-policy", ko: "on-policy"}},
                    ],
                }]}
                scene={({frame}) => (
                    <EstimatesScene range={[-1, 4]} truth={frame.arrays.truth[0]}
                                    truthLabel={t("true value", "참값")}
                                    rows={[
                                        {label: "ordinary", color: "var(--accent)", values: frame.arrays.ordinary},
                                        {label: "weighted", color: "var(--accent-2)", values: frame.arrays.weighted},
                                        {label: "on-policy", color: "#f59e0b", values: frame.arrays.on_policy},
                                    ]}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="tabular" slug="monte_carlo" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    S. P. Singh, R. S. Sutton,{" "}
                    <a href="https://doi.org/10.1007/BF00114726" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning with Replacing Eligibility Traces</em></a>, Machine Learning 22, 1996.
                </li>
                <li>
                    D. Precup, R. S. Sutton, S. P. Singh,{" "}
                    <a href="https://mlanthology.org/icml/2000/precup2000icml-eligibility/" target="_blank" rel="noopener noreferrer">
                        <em>Eligibility Traces for Off-Policy Policy Evaluation</em></a>, ICML 2000.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Chapter 5.
                </li>
            </ul>
        </>
    )
}

export default MonteCarloPage
