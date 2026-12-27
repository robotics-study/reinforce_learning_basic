import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene} from "../../components/lab/scenes";
import {GaeWeights} from "../../components/lab/scenes_policy_gradient";
import python from "../../../../python/rl/policy_gradient/a2c.py?raw";
import typescript from "../../libs/rl/algorithms/policy_gradient/a2c.ts?raw";

const PSEUDOCODE = `theta = actor weights;  w = critic weights;  start N copies of the environment
repeat:
    step every copy T times with a ~ pi(. | s; theta)                        # 1
    for each copy, for t = T-1 down to 0:
        delta = r + gamma * V(s'; w) * (1 - terminated) - V(s; w)            # 2
        A[t] = delta + gamma * lambda * A[t+1]    (A[t+1] = 0 if s' ended)   # 3
        target[t] = A[t] + V(s; w)
    actor:  ascend mean(A * log pi(a | s; theta)) + c * mean(entropy)        # 4
    critic: descend mean((V(s; w) - target)^2) / 2                           # 5`

const A2cPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    REINFORCE waits for the end of an episode and weights each action with everything that happened afterwards.
                    Actor-critic methods replace part of that sampled future with a learned value function. The <em>actor</em> is
                    the policy, the <em>critic</em> estimates how good a state is, and learning can start after a few steps. The estimate is biased, since the critic is wrong at first. Generalized advantage estimation (GAE) has one parameter
                    that sets the weight of the critic.
                </p>}
                ko={<p>
                    REINFORCE는 episode가 끝나기를 기다렸다가, 행동마다 그 뒤에 일어난 일 전체를 가중치로 쓴다. Actor-critic은 sample로
                    얻은 미래의 일부를 학습한 value function으로 대신한다. <em>Actor</em>는 정책이고 <em>critic</em>은 상태가 얼마나 좋은지
                    추정한다. 몇 스텝만 모아도 바로 갱신할 수 있다. 대신 편향이 생긴다. 처음에는 critic이 틀리기 때문이다. Generalized
                    advantage estimation(GAE)은 critic을 얼마나 믿을지 파라미터 하나로 정한다.
                </p>}
            />

            <h2>{t("Advantage and the TD Error", "Advantage와 TD error")}</h2>
            <T
                en={<>
                    <p>
                        With the value function as baseline, the weight of an action in the policy gradient becomes, on average,
                        its <em>advantage</em>: how much better it is than what the policy does on average in that state.
                    </p>
                    <BlockMath math="\begin{gathered} \nabla_\theta J \propto \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\, A^\pi(s, a)\big] \\[4pt] A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s) \end{gathered}"/>
                    <Terms items={[
                        ["A^\\pi(s, a)", <><strong>new term</strong>: advantage of action a in state s</>],
                        ["Q^\\pi(s, a)", "expected return of taking a in s and following the policy afterwards"],
                        ["V^\\pi(s)", "expected return of following the policy from s"],
                        ["\\pi_\\theta, \\theta", "policy and its weights"],
                        ["J", "expected return; the omitted factor is the discount weighting of the states"],
                    ]}/>
                    <p>
                        Learning <InlineMath math="Q"/> as well would need a second network. It is not necessary, because one step
                        of experience and <InlineMath math="V"/> already give an estimate, the TD error:
                    </p>
                    <BlockMath math="\delta_t = r_t + \gamma\,(1 - d_t)\, V_w(s_{t+1}) - V_w(s_t)"/>
                    <Terms items={[
                        ["\\delta_t", "TD error at step t, used here as a one-step estimate of the advantage"],
                        ["r_t", "reward"],
                        ["\\gamma", "discount factor"],
                        ["d_t", "1 if the episode truly ended at this step, 0 otherwise (also 0 at a time limit)"],
                        ["V_w", "critic network with weights w"],
                    ]}/>
                    <p>
                        If the critic were exact, the average of <InlineMath math="\delta_t"/> given{" "}
                        <InlineMath math="(s_t, a_t)"/> would be exactly{" "}
                        <InlineMath math="Q^\pi(s_t, a_t) - V^\pi(s_t)"/>. It contains the randomness of a single step, so its
                        variance is small. A wrong critic makes it wrong in a systematic way, and more samples do not help.
                    </p>
                </>}
                ko={<>
                    <p>
                        Value function을 baseline으로 쓰면, policy gradient에서 행동에 붙는 가중치는 평균적으로 <em>advantage</em>가 된다. 그
                        상태에서 정책이 평균적으로 하는 행동보다 얼마나 나은지를 나타내는 값이다.
                    </p>
                    <BlockMath math="\begin{gathered} \nabla_\theta J \propto \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\, A^\pi(s, a)\big] \\[4pt] A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s) \end{gathered}"/>
                    <Terms items={[
                        ["A^\\pi(s, a)", <><strong>새로 추가된 항</strong>. 상태 s에서 행동 a의 advantage</>],
                        ["Q^\\pi(s, a)", "s에서 a를 하고 그 뒤로 정책을 따를 때의 기대 return"],
                        ["V^\\pi(s)", "s에서 계속 정책을 따를 때의 기대 return"],
                        ["\\pi_\\theta, \\theta", "정책과 그 가중치"],
                        ["J", "기대 return. 생략한 비례 인자는 상태에 붙는 discount 가중치다"],
                    ]}/>
                    <p>
                        <InlineMath math="Q"/>까지 배우려면 신경망이 하나 더 필요하다. 하지만 한 스텝의 경험과{" "}
                        <InlineMath math="V"/>만 있으면 advantage를 추정할 수 있다. TD error가 그 추정값이다.
                    </p>
                    <BlockMath math="\delta_t = r_t + \gamma\,(1 - d_t)\, V_w(s_{t+1}) - V_w(s_t)"/>
                    <Terms items={[
                        ["\\delta_t", "t번째 스텝의 TD error. 여기서는 advantage의 한 스텝 추정값으로 쓴다"],
                        ["r_t", "보상"],
                        ["\\gamma", "discount factor"],
                        ["d_t", "이 스텝에서 episode가 정말로 끝났으면 1, 아니면 0. 시간 제한으로 끊겼을 때도 0이다"],
                        ["V_w", "가중치 w를 쓰는 critic 신경망"],
                    ]}/>
                    <p>
                        Critic이 정확하다면 <InlineMath math="(s_t, a_t)"/>가 주어졌을 때 <InlineMath math="\delta_t"/>의 평균은
                        정확히 <InlineMath math="Q^\pi(s_t, a_t) - V^\pi(s_t)"/>이다. 한 스텝의 무작위성만 들어 있어서 분산도 작다.
                        Critic이 틀리면 이 값도 한쪽으로 치우쳐 틀리고, sample을 늘려도 나아지지 않는다.
                    </p>
                </>}
            />

            <h2>{t("Generalized Advantage Estimation", "Generalized Advantage Estimation")}</h2>
            <T
                en={<>
                    <p>
                        One can also use <InlineMath math="n"/> real rewards before switching to the critic. Larger{" "}
                        <InlineMath math="n"/> relies less on the critic and collects more noise. Written with TD errors, the values
                        in between cancel:
                    </p>
                    <BlockMath math="\hat A_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V_w(s_{t+n}) - V_w(s_t) = \sum_{k=0}^{n-1} \gamma^k \delta_{t+k}"/>
                    <Terms items={[
                        ["\\hat A_t^{(n)}", "advantage estimated from n real rewards and the critic"],
                        ["r_{t+k}", "reward k steps later"],
                        ["V_w", "critic"],
                        ["\\delta_{t+k}", "TD error k steps later"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        Instead of choosing one <InlineMath math="n"/>, GAE (Schulman et al., 2016) averages all of them with
                        geometrically decreasing weights, as TD(λ) does for values. The average has a simple form:
                    </p>
                    <BlockMath math="\hat A_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat A_t^{(n)} = \sum_{k=0}^{\infty} (\gamma\lambda)^k\, \delta_{t+k}"/>
                    <Terms items={[
                        ["\\hat A_t", "GAE estimate of the advantage"],
                        ["\\lambda", <><strong>new term</strong>: parameter in [0, 1] that sets how fast the weights decrease</>],
                        ["\\hat A_t^{(n)}", "n-step estimate"],
                        ["\\delta_{t+k}", "TD error k steps later"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <GaeWeights/>
                    <p>
                        At <InlineMath math="\lambda = 0"/> the estimate is the TD error alone. At{" "}
                        <InlineMath math="\lambda = 1"/> the sum telescopes into the sampled return minus{" "}
                        <InlineMath math="V_w(s_t)"/>, the REINFORCE weight with a baseline. In between, a TD error far in the
                        future counts little, which limits the noise, while the critic is trusted only in part. Values around 0.95
                        are common.
                    </p>
                </>}
                ko={<>
                    <p>
                        실제 보상을 <InlineMath math="n"/>개 쓰고 그다음부터 critic에 맡기는 방법도 있다. <InlineMath math="n"/>이
                        크면 critic에 덜 의존하는 대신 noise가 더 쌓인다. TD error로 쓰면 중간의 value는 서로 지워진다.
                    </p>
                    <BlockMath math="\hat A_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V_w(s_{t+n}) - V_w(s_t) = \sum_{k=0}^{n-1} \gamma^k \delta_{t+k}"/>
                    <Terms items={[
                        ["\\hat A_t^{(n)}", "실제 보상 n개와 critic으로 추정한 advantage"],
                        ["r_{t+k}", "k스텝 뒤의 보상"],
                        ["V_w", "critic"],
                        ["\\delta_{t+k}", "k스텝 뒤의 TD error"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        GAE(Schulman et al., 2016)는 <InlineMath math="n"/>을 하나 고르지 않는다. TD(λ)가 value에 대해 하듯이 모든{" "}
                        <InlineMath math="n"/>의 추정값을 기하급수로 줄어드는 가중치로 평균한다. 이 평균은 간단한 꼴로 정리된다.
                    </p>
                    <BlockMath math="\hat A_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat A_t^{(n)} = \sum_{k=0}^{\infty} (\gamma\lambda)^k\, \delta_{t+k}"/>
                    <Terms items={[
                        ["\\hat A_t", "GAE로 추정한 advantage"],
                        ["\\lambda", <><strong>새로 추가된 항</strong>. 가중치가 줄어드는 속도를 정하는 0과 1 사이의 파라미터</>],
                        ["\\hat A_t^{(n)}", "n스텝 추정값"],
                        ["\\delta_{t+k}", "k스텝 뒤의 TD error"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <GaeWeights/>
                    <p>
                        <InlineMath math="\lambda = 0"/>이면 TD error 하나만 남는다. <InlineMath math="\lambda = 1"/>이면 합이 정리되어
                        sampled return에서 <InlineMath math="V_w(s_t)"/>를 뺀 값이 된다. Baseline을 쓰는 REINFORCE의 가중치와 같다. 그
                        사이에서는 먼 미래의 TD error가 작게 반영되어 noise가 제한되고, critic은 일부만 믿는다. 보통 0.95 근처의 값을
                        쓴다.
                    </p>
                </>}
            />

            <h2>{t("Entropy Bonus and Parallel Environments", "Entropy bonus와 병렬 환경")}</h2>
            <T
                en={<>
                    <p>
                        A policy gradient method explores only through the randomness of its own policy. If the probabilities reach
                        0 or 1 too early, the other actions are never tried again. Adding the entropy of the policy to the
                        objective slows this down:
                    </p>
                    <BlockMath math="\begin{gathered} L(\theta) = \mathbb{E}\big[\log \pi_\theta(a \mid s)\, \hat A + c\, H\big(\pi_\theta(\cdot \mid s)\big)\big] \\[4pt] H(\pi) = -\sum_a \pi(a) \log \pi(a) \end{gathered}"/>
                    <Terms items={[
                        ["L(\\theta)", "objective of the actor, to be maximized"],
                        ["\\hat A", "estimated advantage, treated as a constant"],
                        ["H", <><strong>new term</strong>: entropy, largest for a uniform policy (0.693 with two actions)</>],
                        ["c", <><strong>new term</strong>: weight of the entropy bonus</>],
                        ["\\pi_\\theta(a \\mid s)", "probability of action a"],
                    ]}/>
                    <p>
                        Consecutive steps of one environment are nearly identical, and an on-policy method cannot use a replay
                        buffer to mix them. A3C (Mnih et al., 2016) runs many copies of the environment in separate threads, each
                        updating the shared weights whenever it finishes. A2C is the synchronous version: all copies advance
                        together and their steps form one batch. It is easier to reproduce and needs only one forward pass of the
                        network for all copies. This page implements A2C with 8 copies.
                    </p>
                </>}
                ko={<>
                    <p>
                        Policy gradient 방법은 정책 자신의 무작위성으로만 exploration을 한다. 확률이 너무 일찍 0이나 1에 가까워지면 다른 행동은 다시
                        시도하지 않는다. Objective에 정책의 entropy를 더하면 이 과정이 늦춰진다.
                    </p>
                    <BlockMath math="\begin{gathered} L(\theta) = \mathbb{E}\big[\log \pi_\theta(a \mid s)\, \hat A + c\, H\big(\pi_\theta(\cdot \mid s)\big)\big] \\[4pt] H(\pi) = -\sum_a \pi(a) \log \pi(a) \end{gathered}"/>
                    <Terms items={[
                        ["L(\\theta)", "actor가 최대화하는 objective"],
                        ["\\hat A", "추정한 advantage. 상수로 취급한다"],
                        ["H", <><strong>새로 추가된 항</strong>. entropy. 균등한 정책에서 가장 크다(행동이 둘이면 0.693)</>],
                        ["c", <><strong>새로 추가된 항</strong>. entropy bonus의 가중치</>],
                        ["\\pi_\\theta(a \\mid s)", "행동 a의 확률"],
                    ]}/>
                    <p>
                        환경 하나에서 이어지는 스텝은 서로 거의 같은데, on-policy 방법은 replay buffer로 이를 섞을 수도 없다. A3C(Mnih
                        et al., 2016)는 environment instance 여러 개를 각각 다른 thread에서 돌리고, 먼저 끝난 thread가 공유 가중치를 바로
                        갱신한다. A2C는 이를 동기화한 방법이다. 모든 환경이 함께 나아가고 그 스텝을 묶어 batch 하나를 만든다. 결과를
                        재현하기 쉽고, forward pass 한 번으로 모든 환경의 행동을 정할 수 있다. 이 페이지는 병렬 환경 8개를 쓰는 A2C를 구현한다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Biased unless the critic is exact or <InlineMath math="\lambda = 1"/>.</strong> The proof below
                        bounds the bias by the largest error of the critic.</li>
                    <li><strong>No convergence guarantee here.</strong> Two networks learn at the same time, and each one changes
                        the problem of the other. Results for actor-critic methods assume a critic that learns faster than the
                        actor and restricted forms of approximation.</li>
                    <li><strong>On-policy</strong>: each batch is used for one update and thrown away.</li>
                    <li><strong>Cost per update</strong>: one forward and one backward pass of both networks over{" "}
                        <InlineMath math="N T"/> steps. GAE itself is one backward sweep,{" "}
                        <InlineMath math="O(N T)"/>.</li>
                    <li><strong>Works without episode ends.</strong> A rollout may stop in mid-episode, since the critic supplies
                        the rest.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Critic이 정확하거나 <InlineMath math="\lambda = 1"/>일 때만 편향이 없다.</strong> 아래 증명은 편향의
                        크기를 critic의 최대 오차로 제한한다.</li>
                    <li><strong>여기서는 수렴이 보장되지 않는다.</strong> 두 신경망이 동시에 배우면서 서로의 문제를 바꾼다. 알려진
                        actor-critic 수렴 결과는 critic이 actor보다 빨리 배우고 function approximation의 꼴이 제한된 경우를 다룬다.</li>
                    <li><strong>On-policy다.</strong> Batch는 한 번 갱신에 쓰고 버린다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 <InlineMath math="N T"/>스텝에 대한 두 신경망의 forward pass와 backward pass 한 번씩이다.
                        GAE 계산은 뒤에서 앞으로 한 번 훑는 <InlineMath math="O(N T)"/>이다.</li>
                    <li><strong>Episode가 끝나지 않아도 배운다.</strong> 나머지를 critic이 채우므로 rollout을 episode 중간에서 끊어도
                        된다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Short rollouts from all copies alternate with one update of each network.
                </p>}
                ko={<p>
                    모든 환경에서 짧은 rollout을 모으고 두 신경망을 한 번씩 갱신하는 일을 되풀이한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>All copies use the same weights. A copy whose episode ends is reset at once and keeps going, so the batch
                        always has <InlineMath math="N T"/> rows.</li>
                    <li>Remove the value of the next state only at a true termination. When the time limit stops an episode, use
                        the value of the state that was reached, not the value of the state after the reset. Mixing these two up
                        is a common bug.</li>
                    <li>The sum must stop at every end of an episode and at the end of each copy's block. Otherwise TD errors leak
                        between unrelated episodes.</li>
                    <li>The advantage is a constant for the actor. The code uses a separate network for the critic, so the
                        two losses do not need to be balanced.</li>
                    <li>The target contains the critic itself. It is held fixed during the step, as in TD learning.</li>
                </ol>}
                ko={<ol>
                    <li>모든 환경이 같은 가중치를 쓴다. Episode가 끝난 환경은 바로 초기화하고 계속 진행한다. 그래서 batch는 언제나{" "}
                        <InlineMath math="N T"/>행이다.</li>
                    <li>다음 상태의 value를 없애는 것은 진짜 종료일 때뿐이다. 시간 제한으로 끊겼을 때는 마지막에 도달한 상태의 value를
                        쓴다. 초기화한 뒤의 첫 상태의 value를 쓰면 안 된다. 둘을 혼동하는 버그가 흔하다.</li>
                    <li>Episode가 끝날 때마다, 그리고 환경마다 자기 구간이 끝날 때 합을 끊어야 한다. 그러지 않으면 관계없는 episode의
                        TD error가 섞여 들어온다.</li>
                    <li>Actor에게 advantage는 상수다. 코드는 critic에 별도의 신경망을 쓴다. 그래서 두 손실의 크기를 맞출 필요가
                        없다.</li>
                    <li>Target에는 critic 자신이 들어 있다. TD 학습처럼 갱신하는 동안에는 고정된 값으로 본다.</li>
                </ol>}
            />

            <Proof title={t("GAE as a sum of TD errors", "GAE가 TD error의 합이 되는 이유")}>
                <T
                    en={<>
                        <p>Assume <InlineMath math="0 \le \lambda < 1"/> and bounded TD errors, so that the sums converge
                            absolutely and can be reordered.</p>
                        <p><strong>Step 1.</strong> Insert the definition of <InlineMath math="\delta"/> into the sum of{" "}
                            <InlineMath math="n"/> TD errors. Each value except the first and the last appears once with a plus and
                            once with a minus sign:</p>
                        <BlockMath math="\sum_{k=0}^{n-1} \gamma^k \big(r_{t+k} + \gamma V_w(s_{t+k+1}) - V_w(s_{t+k})\big) = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V_w(s_{t+n}) - V_w(s_t)"/>
                        <Terms items={[
                            ["r_{t+k}", "reward k steps after t"],
                            ["V_w", "critic"],
                            ["\\gamma", "discount factor"],
                            ["n", "number of real rewards used"],
                        ]}/>
                        <p><strong>Step 2.</strong> Put this into the weighted average and swap the two sums. The TD error with index{" "}
                            <InlineMath math="k"/> appears in every estimate with <InlineMath math="n \ge k + 1"/>:</p>
                        <BlockMath math="(1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \sum_{k=0}^{n-1} \gamma^k \delta_{t+k} = (1-\lambda) \sum_{k=0}^{\infty} \gamma^k \delta_{t+k} \sum_{n=k+1}^{\infty} \lambda^{n-1}"/>
                        <Terms items={[
                            ["\\lambda", "GAE parameter"],
                            ["\\delta_{t+k}", "TD error k steps after t"],
                            ["\\gamma", "discount factor"],
                            ["n, k", "indices of the estimate and of the TD error"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> The inner sum is <InlineMath math="\lambda^k / (1 - \lambda)"/>, which cancels
                            the factor in front and leaves <InlineMath math="\sum_k (\gamma\lambda)^k \delta_{t+k}"/>. Splitting
                            off the first term gives the recursion used in the code,{" "}
                            <InlineMath math="\hat A_t = \delta_t + \gamma\lambda \hat A_{t+1}"/>. The value at{" "}
                            <InlineMath math="\lambda = 1"/> is defined by the same recursion.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p><InlineMath math="0 \le \lambda < 1"/>이고 TD error가 유계라고 가정한다. 그러면 합이 절대수렴하므로 순서를 바꿀 수
                            있다.</p>
                        <p><strong>1단계.</strong> TD error <InlineMath math="n"/>개의 합에 <InlineMath math="\delta"/>의 정의를 넣는다.
                            처음과 마지막을 뺀 모든 value는 더하기로 한 번, 빼기로 한 번 나온다.</p>
                        <BlockMath math="\sum_{k=0}^{n-1} \gamma^k \big(r_{t+k} + \gamma V_w(s_{t+k+1}) - V_w(s_{t+k})\big) = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V_w(s_{t+n}) - V_w(s_t)"/>
                        <Terms items={[
                            ["r_{t+k}", "t에서 k스텝 뒤의 보상"],
                            ["V_w", "critic"],
                            ["\\gamma", "discount factor"],
                            ["n", "실제 보상을 쓰는 스텝 수"],
                        ]}/>
                        <p><strong>2단계.</strong> 이것을 가중 평균에 넣고 두 합의 순서를 바꾼다. <InlineMath math="k"/>번째 TD error는{" "}
                            <InlineMath math="n \ge k + 1"/>인 모든 추정값에 들어 있다.</p>
                        <BlockMath math="(1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \sum_{k=0}^{n-1} \gamma^k \delta_{t+k} = (1-\lambda) \sum_{k=0}^{\infty} \gamma^k \delta_{t+k} \sum_{n=k+1}^{\infty} \lambda^{n-1}"/>
                        <Terms items={[
                            ["\\lambda", "GAE 파라미터"],
                            ["\\delta_{t+k}", "t에서 k스텝 뒤의 TD error"],
                            ["\\gamma", "discount factor"],
                            ["n, k", "추정값의 번호와 TD error의 번호"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 안쪽 합은 <InlineMath math="\lambda^k / (1 - \lambda)"/>이다. 앞의 인자와 약분되어{" "}
                            <InlineMath math="\sum_k (\gamma\lambda)^k \delta_{t+k}"/>가 남는다. 첫 항을 떼어 내면 코드에서 쓰는
                            점화식 <InlineMath math="\hat A_t = \delta_t + \gamma\lambda \hat A_{t+1}"/>이 나온다.{" "}
                            <InlineMath math="\lambda = 1"/>일 때의 값은 같은 점화식으로 정의한다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>
            <Proof title={t("Bias caused by an inaccurate critic", "부정확한 critic이 만드는 편향")}>
                <T
                    en={<>
                        <p>
                            Let <InlineMath math="e(s) = V_w(s) - V^\pi(s)"/> be the error of the critic, with{" "}
                            <InlineMath math="|e(s)| \le \epsilon"/> everywhere. Terminal states have value and error 0, and the
                            rollout is long enough that nothing is cut off.
                        </p>
                        <p><strong>Step 1.</strong> Replace <InlineMath math="V_w"/> by <InlineMath math="V^\pi + e"/> in the{" "}
                            <InlineMath math="n"/>-step estimate. The part with <InlineMath math="V^\pi"/> has expectation{" "}
                            <InlineMath math="A^\pi"/>, so</p>
                        <BlockMath math="\mathbb{E}\big[\hat A_t^{(n)} \mid s_t, a_t\big] - A^\pi(s_t, a_t) = \gamma^n\, \mathbb{E}\big[e(s_{t+n}) \mid s_t, a_t\big] - e(s_t)"/>
                        <Terms items={[
                            ["\\hat A_t^{(n)}", "n-step estimate"],
                            ["A^\\pi", "true advantage"],
                            ["e(s)", "error of the critic in state s"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The term <InlineMath math="e(s_t)"/> does not depend on the action. It acts as
                            a baseline and has no effect on the expected gradient. Only the first term matters, and its size is at
                            most <InlineMath math="\gamma^n \epsilon"/>.
                        </p>
                        <p><strong>Step 3.</strong> Average with the GAE weights:</p>
                        <BlockMath math="(1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \gamma^n \epsilon = \frac{\gamma (1 - \lambda)}{1 - \gamma\lambda}\, \epsilon"/>
                        <Terms items={[
                            ["\\epsilon", "largest absolute error of the critic"],
                            ["\\lambda, \\gamma", "GAE parameter and discount factor"],
                            ["n", "number of real rewards in one estimate"],
                        ]}/>
                        <p>
                            The bound is <InlineMath math="\gamma\epsilon"/> at <InlineMath math="\lambda = 0"/> and decreases to 0
                            as <InlineMath math="\lambda"/> approaches 1. It is a worst case for errors that all point the same
                            way. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            critic의 오차를 <InlineMath math="e(s) = V_w(s) - V^\pi(s)"/>라 하고, 모든 상태에서{" "}
                            <InlineMath math="|e(s)| \le \epsilon"/>이라고 하자. Terminal state의 value와 오차는 0이고, rollout은 중간에 끊기지
                            않을 만큼 길다고 가정한다.
                        </p>
                        <p><strong>1단계.</strong> <InlineMath math="n"/>스텝 추정값에서 <InlineMath math="V_w"/>를{" "}
                            <InlineMath math="V^\pi + e"/>로 바꾼다. <InlineMath math="V^\pi"/>가 든 부분의 기댓값은{" "}
                            <InlineMath math="A^\pi"/>이므로 다음이 남는다.</p>
                        <BlockMath math="\mathbb{E}\big[\hat A_t^{(n)} \mid s_t, a_t\big] - A^\pi(s_t, a_t) = \gamma^n\, \mathbb{E}\big[e(s_{t+n}) \mid s_t, a_t\big] - e(s_t)"/>
                        <Terms items={[
                            ["\\hat A_t^{(n)}", "n스텝 추정값"],
                            ["A^\\pi", "실제 advantage"],
                            ["e(s)", "상태 s에서 critic의 오차"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="e(s_t)"/>는 행동과 무관하다. Baseline과 같은 역할을 하므로 기울기의
                            기댓값에 영향을 주지 않는다. 첫 번째 항만 문제가 되고, 그 크기는{" "}
                            <InlineMath math="\gamma^n \epsilon"/>을 넘지 않는다.
                        </p>
                        <p><strong>3단계.</strong> GAE의 가중치로 평균한다.</p>
                        <BlockMath math="(1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \gamma^n \epsilon = \frac{\gamma (1 - \lambda)}{1 - \gamma\lambda}\, \epsilon"/>
                        <Terms items={[
                            ["\\epsilon", "critic 오차의 최대 절댓값"],
                            ["\\lambda, \\gamma", "GAE 파라미터와 discount factor"],
                            ["n", "추정값 하나에 쓰는 실제 보상의 수"],
                        ]}/>
                        <p>
                            이 상한은 <InlineMath math="\lambda = 0"/>에서 <InlineMath math="\gamma\epsilon"/>이고{" "}
                            <InlineMath math="\lambda"/>가 1에 가까워지면 0으로 줄어든다. 모든 오차가 같은 방향일 때를 가정한 최악의
                            값이다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The run takes 150,000 steps, all copies together, and finishes within seconds. The right chart shows the
                        standard deviation of the advantage estimates in each batch, in units of the scaled reward. With the
                        default settings all ten seeds we tried ended near a return of 200, though some lost part of it for a while
                        in mid-run. Nothing in A2C limits how far one update moves the policy.
                    </p>
                    <p>
                        Compare values of <code>lam</code>. Early in the run the standard deviation grows with it, about 0.08 at 0, 0.19
                        at 0.95, and 0.25 at 1. The estimate with the smallest standard deviation learns worst. At 0, where the critic's errors enter directly,
                        five seeds ended between 80 and 145, and at 0.5 the results varied from about 30 to 200. With 0.95 and 1
                        every seed ended near 200. Cart-pole has no randomness of its own and episodes are short, so a full return is not very
                        noisy here, and this task does not show a disadvantage of 1.
                    </p>
                    <p>
                        Set <code>entropy_coef</code> to 0.1. The policy stays close to uniform and the return stops
                        between roughly 130 and 170. With <code>envs</code> at 1 the curve rises after fewer steps, since the same number of
                        steps now gives eight times as many updates. The policy of three of the five seeds got
                        worse again for a while later in the run, and all recovered. Correlated batches do little harm on a task
                        this small. The
                        benefit of parallel copies is computational: one forward pass serves all of them.
                    </p>
                </>}
                ko={<>
                    <p>
                        모든 환경을 합쳐 15만 스텝을 학습하고 몇 초면 끝난다. 오른쪽 그래프는 batch마다 advantage 추정값의 표준편차를
                        보여 준다. 단위는 크기를 줄인 보상이다. 기본 설정에서는 seed 열 개가 모두 return 200 근처로 끝났다. 다만 일부는
                        중간에 return이 한동안 떨어졌다. A2C에는 갱신 한 번에 정책이 움직이는 양을 제한하는 장치가 없다.
                    </p>
                    <p>
                        <code>lam</code>을 바꿔 비교해 본다. 학습 초기에 표준편차는 <code>lam</code>이 클수록 크다. 0일 때 약 0.08,
                        0.95일 때 0.19, 1일 때 0.25다. 그런데 noise가 가장 작은 추정값이 가장 못 배운다. 0에서는 critic의 오차가 그대로
                        들어가서 seed 다섯 개가 return 80~145로 끝났다. 0.5에서는 결과가 30과 200 사이로 들쭉날쭉했다. 0.95와 1에서는
                        모든 seed가 200 근처로 끝났다. Cart-pole은 환경 자체에 무작위성이 없고 episode도 짧아서 return 전체를 써도 noise가 크지
                        않다. 그래서 이 과제에서는 1의 단점이 드러나지 않는다.
                    </p>
                    <p>
                        <code>entropy_coef</code>를 0.1로 올리면 정책이 uniform에 가까운 상태에 머물고 return은 대략
                        130과 170 사이에서 멈춘다. <code>envs</code>를 1로 두면 오히려 더 적은 스텝에서 곡선이 올라간다. 같은 스텝 수로 갱신을 여덟
                        배 많이 하기 때문이다. Seed 다섯 개 중 셋은 나중에 정책이 한동안 나빠졌다가 회복했다. 이렇게 작은 과제에서는 batch 안의
                        상관이 별로 해롭지 않다. 여기서 병렬 환경의 이점은
                        계산에 있다. Forward pass 한 번으로 모든 환경의 행동을 구한다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="a2c"
                label={t("A2C on cart-pole", "cart-pole을 배우는 A2C")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "lam", values: [0, 0.5, 0.95, 1]},
                    {name: "entropy_coef", values: [0, 0.001, 0.1]},
                    {name: "envs", values: [1, 8]},
                ]}
                charts={[
                    {
                        title: {en: "Return of finished episodes", ko: "끝난 episode의 return"}, smooth: 15, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Standard deviation of the advantages", ko: "Advantage의 표준편차"}, smooth: 15,
                        series: [{metric: "adv_std", label: {en: "standard deviation", ko: "표준편차"}}],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The rollout collector and the GAE call are in <code>common.py</code> and <code>common.ts</code>, shared with
                    TRPO and PPO. Differences from the A3C paper: updates are synchronous, actor and critic have separate networks,
                    the optimizer is Adam and not RMSProp, and GAE replaces the <InlineMath math="n"/>-step return. Rewards are
                    multiplied by 0.02, because a small tanh critic has trouble producing values near 100.
                </p>}
                ko={<p>
                    Rollout 수집과 GAE 호출은 <code>common.py</code>와 <code>common.ts</code>에 있고 TRPO, PPO와 함께 쓴다. A3C 논문과
                    다른 점은 다음과 같다. 갱신을 동기화했고, actor와 critic에 신경망을 따로 쓰며, RMSProp 대신 Adam을 쓰고,{" "}
                    <InlineMath math="n"/>스텝 return 대신 GAE를 쓴다. 보상에는 0.02를 곱했다. 작은 tanh critic은 100 근처의 값을 내는
                    데 애를 먹기 때문이다.
                </p>}
            />
            <Source section="policy_gradient" slug="a2c" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    V. Mnih et al.,{" "}
                    <a href="https://arxiv.org/abs/1602.01783" target="_blank" rel="noopener noreferrer">
                        <em>Asynchronous Methods for Deep Reinforcement Learning</em></a>, ICML 2016.
                </li>
                <li>
                    J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel,{" "}
                    <a href="https://arxiv.org/abs/1506.02438" target="_blank" rel="noopener noreferrer">
                        <em>High-Dimensional Continuous Control Using Generalized Advantage Estimation</em></a>, ICLR 2016.
                </li>
                <li>
                    F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev,{" "}
                    <a href="https://arxiv.org/abs/1712.00378" target="_blank" rel="noopener noreferrer">
                        <em>Time Limits in Reinforcement Learning</em></a>, ICML 2018.
                </li>
            </ul>
        </>
    )
}

export default A2cPage
