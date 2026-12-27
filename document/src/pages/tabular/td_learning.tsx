import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {WalkScene} from "../../components/lab/scenes_tabular";
import python from "../../../../python/rl/tabular/td_learning.py?raw";
import typescript from "../../libs/rl/algorithms/tabular/td_learning.ts?raw";

const PSEUDOCODE = `V[s] = 0 for every state, terminal states included
for each episode:
    z[s] = 0 for every state                                    # 1
    s = start
    while s is not terminal:
        s', r = environment(s, action drawn from the policy)
        delta = r + gamma * V[s'] - V[s]                        # 2
        z = gamma * lambda * z                                  # 3
        z[s] += 1
        V = V + alpha * delta * z                               # 4
        s = s'`

const TdLearningPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Monte Carlo has to wait for the end of the episode. Temporal-difference (TD) learning updates a value after
                    every step, using the estimate of the next state in place of the part of the return it has not seen yet
                    (Sutton, 1988). This page covers prediction: the policy is fixed and we only want its values. The methods
                    differ in how many real rewards they use before they fall back on an estimate.
                </p>}
                ko={<p>
                    Monte Carlo는 episode가 끝날 때까지 기다려야 한다. Temporal-difference(TD) 학습은 스텝마다 value를 고친다. 아직 보지
                    못한 나머지 return 자리에 다음 상태의 추정값을 넣기 때문이다(Sutton, 1988). 이 페이지는 prediction만 다룬다. 정책은 고정되어
                    있고 그 정책의 value만 알면 된다. 여기 나오는 방법들은 실제 보상을 몇 개까지 쓰고 추정값으로 넘어가는지가 서로 다르다.
                </p>}
            />

            <h2>{t("TD(0) and the TD Error", "TD(0)와 TD error")}</h2>
            <T
                en={<>
                    <p>
                        The value function satisfies the Bellman equation{" "}
                        <InlineMath math="v_\pi(s) = \mathbb{E}_\pi[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s]"/>. TD(0) takes one
                        sample of the quantity inside the expectation, with the current table in place of{" "}
                        <InlineMath math="v_\pi"/>:
                    </p>
                    <BlockMath math="\begin{gathered} \delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \\[4pt] V(S_t) \leftarrow V(S_t) + \alpha\, \delta_t \end{gathered}"/>
                    <Terms items={[
                        ["\\delta_t", <><strong>new term</strong>: TD error, the difference between the one-step target and the estimate</>],
                        ["R_{t+1}", <>reward for the step that leaves <InlineMath math="S_t"/></>],
                        ["S_t, S_{t+1}", "state before and after the step"],
                        ["V", "table of estimated values; a terminal state always has value 0"],
                        ["\\gamma", "discount factor"],
                        ["\\alpha", "step size"],
                    ]}/>
                    <p>
                        Using an estimate inside the target is called <strong>bootstrapping</strong>. The target contains only one
                        random reward and one random transition, so its variance is much smaller than that of a full return. In
                        exchange it is biased as long as <InlineMath math="V(S_{t+1})"/> is wrong, and a reward moves back by only
                        one state per visit.
                    </p>
                </>}
                ko={<>
                    <p>
                        value function은 Bellman equation{" "}
                        <InlineMath math="v_\pi(s) = \mathbb{E}_\pi[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s]"/>을 만족한다.
                        TD(0)는 기댓값 안의 양을 한 번 sample로 뽑고, <InlineMath math="v_\pi"/> 자리에는 지금의 표를 쓴다.
                    </p>
                    <BlockMath math="\begin{gathered} \delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \\[4pt] V(S_t) \leftarrow V(S_t) + \alpha\, \delta_t \end{gathered}"/>
                    <Terms items={[
                        ["\\delta_t", <><strong>새로 추가된 항</strong>. TD error. 한 스텝 target과 추정값의 차이</>],
                        ["R_{t+1}", <><InlineMath math="S_t"/>를 떠나는 스텝에서 받은 보상</>],
                        ["S_t, S_{t+1}", "스텝 전과 후의 상태"],
                        ["V", "추정한 value의 표. terminal state의 값은 항상 0이다"],
                        ["\\gamma", "discount factor"],
                        ["\\alpha", "step size"],
                    ]}/>
                    <p>
                        target 안에 추정값을 쓰는 것을 <strong>bootstrap</strong>이라고 한다. 이 target에 든 우연은 보상 하나와 transition
                        하나뿐이어서 return 전체보다 분산이 훨씬 작다. 대신 <InlineMath math="V(S_{t+1})"/>이 틀린 동안에는 편향이 있고,
                        보상의 영향은 방문할 때마다 바로 앞 상태까지만 전해진다.
                    </p>
                </>}
            />

            <h2>{t("n-Step Returns", "n-step return")}</h2>
            <T
                en={<>
                    <p>
                        TD(0) and Monte Carlo are the two ends of a family. An <InlineMath math="n"/>-step target sums{" "}
                        <InlineMath math="n"/> real rewards and bootstraps after them:
                    </p>
                    <BlockMath math="G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})"/>
                    <Terms items={[
                        ["G_t^{(n)}", <><strong>new term</strong>: n-step return. If the episode ends within n steps, it is the full return</>],
                        ["n", "number of real rewards used"],
                        ["R_{t+1}, \\dots, R_{t+n}", "observed rewards"],
                        ["V(S_{t+n})", "estimated value of the state reached after n steps"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        A larger <InlineMath math="n"/> reduces the influence of a wrong <InlineMath math="V"/>, since the largest
                        error of the expected target is at most <InlineMath math="\gamma^n"/> times the largest error of{" "}
                        <InlineMath math="V"/>. It also adds more random rewards and transitions to the target. The best value lies
                        in between and depends on the problem and on <InlineMath math="\alpha"/>. The update of{" "}
                        <InlineMath math="S_t"/> has to wait until <InlineMath math="R_{t+n}"/> is known.
                    </p>
                </>}
                ko={<>
                    <p>
                        TD(0)와 Monte Carlo 사이에는 중간 방법이 많다. <InlineMath math="n"/>-step target은 실제 보상{" "}
                        <InlineMath math="n"/>개를 더한 다음 bootstrap한다.
                    </p>
                    <BlockMath math="G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})"/>
                    <Terms items={[
                        ["G_t^{(n)}", <><strong>새로 추가된 항</strong>. n-step return. n스텝 안에 episode가 끝나면 온전한 return과 같다</>],
                        ["n", "실제 보상을 쓰는 개수"],
                        ["R_{t+1}, \\dots, R_{t+n}", "관측한 보상"],
                        ["V(S_{t+n})", "n스텝 뒤에 도착한 상태의 추정한 value"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="n"/>이 크면 잘못된 <InlineMath math="V"/>의 영향이 줄어든다. target의 기댓값이 갖는 최대 오차는{" "}
                        <InlineMath math="V"/>의 최대 오차의 <InlineMath math="\gamma^n"/>배를 넘지 않는다. 대신 target에 들어가는
                        무작위 보상과 transition이 늘어난다. 가장 좋은 값은 그 중간에 있고, 문제와 <InlineMath math="\alpha"/>에 따라 달라진다.{" "}
                        <InlineMath math="S_t"/>의 갱신은 <InlineMath math="R_{t+n}"/>을 볼 때까지 미뤄야 한다.
                    </p>
                </>}
            />

            <h2>{t("The λ-Return and Eligibility Traces", "λ-return과 eligibility trace")}</h2>
            <T
                en={<>
                    <p>
                        Instead of picking one <InlineMath math="n"/>, the <InlineMath math="\lambda"/>-return averages all of them
                        with geometrically decreasing weights:
                    </p>
                    <BlockMath math="G_t^{\lambda} = (1 - \lambda) \sum_{n=1}^{T-t-1} \lambda^{n-1} G_t^{(n)} + \lambda^{T-t-1} G_t"/>
                    <Terms items={[
                        ["G_t^{\\lambda}", <><strong>new term</strong>: λ-return</>],
                        ["\\lambda", "weight decay in [0, 1]; 0 gives TD(0), 1 gives the Monte Carlo return"],
                        ["G_t^{(n)}", "n-step return"],
                        ["G_t", "full return, which receives all the remaining weight"],
                        ["T", "time at which the episode ends"],
                    ]}/>
                    <p>
                        This is the <strong>forward view</strong>: from each state we look ahead at the rewards to come. It cannot be
                        computed before the episode ends. The <strong>backward view</strong>, TD(λ), looks back. Every state keeps
                        an eligibility trace that says how much it is responsible for what happens now, and every TD error is sent
                        to all states in proportion to it:
                    </p>
                    <BlockMath math="\begin{gathered} z_t(s) = \gamma\lambda\, z_{t-1}(s) + \mathbf{1}[S_t = s] \\[4pt] V(s) \leftarrow V(s) + \alpha\, \delta_t\, z_t(s) \quad \text{for all } s \end{gathered}"/>
                    <Terms items={[
                        ["z_t(s)", <><strong>new term</strong>: accumulating eligibility trace of state s, 0 before the episode starts</>],
                        ["\\mathbf{1}[S_t = s]", "1 if s is the current state, otherwise 0"],
                        ["\\gamma\\lambda", "decay of the trace per step"],
                        ["\\delta_t", "one-step TD error at time t"],
                        ["\\alpha", "step size"],
                    ]}/>
                    <p>
                        <strong>When the two views agree.</strong> If updates are <em>offline</em>, meaning that{" "}
                        <InlineMath math="V"/> stays fixed during the episode and all changes are added at the end, TD(λ) and the
                        λ-return algorithm make exactly the same total change (proof below). TD(λ) is normally run{" "}
                        <em>online</em>, and <InlineMath math="V"/> then changes while the traces still refer to old values. The two
                        are only approximately equal, with a difference that shrinks with <InlineMath math="\alpha"/>.
                    </p>
                    <p>
                        <strong>True online TD(λ)</strong> (van Seijen &amp; Sutton, 2014) closes this gap. It compares TD(λ) with an{" "}
                        <em>online</em> forward view, which at every time step uses λ-returns truncated at the data seen so far. A
                        modified trace, the <em>dutch trace</em>, and a small correction term reproduce that forward view exactly
                        at every step, for tables and for linear function approximation:
                    </p>
                    <BlockMath math="\begin{gathered} z_t(s) = \gamma\lambda\, z_{t-1}(s) + \big(1 - \alpha\gamma\lambda\, z_{t-1}(s)\big)\,\mathbf{1}[S_t = s] \\[4pt] V(s) \leftarrow V(s) + \alpha\big(\delta_t + V(S_t) - V_{\text{old}}\big) z_t(s) - \alpha\big(V(S_t) - V_{\text{old}}\big)\mathbf{1}[S_t = s] \end{gathered}"/>
                    <Terms items={[
                        ["z_t(s)", <><strong>new term</strong>: dutch trace; a repeated visit adds less than 1</>],
                        ["V_{\\text{old}}", <><strong>new term</strong>: value of <InlineMath math="S_t"/> as it was before the previous update, 0 at the start of an episode</>],
                        ["V(S_t)", "value of the current state just before this update"],
                        ["\\delta_t", "one-step TD error"],
                        ["\\alpha, \\gamma, \\lambda", "step size, discount factor, trace parameter"],
                        ["\\mathbf{1}[S_t = s]", "1 if s is the current state, otherwise 0"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="n"/>을 하나 고르는 대신, <InlineMath math="\lambda"/>-return은 모든{" "}
                        <InlineMath math="n"/>-step return을 기하급수로 줄어드는 가중치로 평균한다.
                    </p>
                    <BlockMath math="G_t^{\lambda} = (1 - \lambda) \sum_{n=1}^{T-t-1} \lambda^{n-1} G_t^{(n)} + \lambda^{T-t-1} G_t"/>
                    <Terms items={[
                        ["G_t^{\\lambda}", <><strong>새로 추가된 항</strong>. λ-return</>],
                        ["\\lambda", "0과 1 사이의 decay. 0이면 TD(0), 1이면 Monte Carlo return이 된다"],
                        ["G_t^{(n)}", "n-step return"],
                        ["G_t", "온전한 return. 남은 가중치를 모두 받는다"],
                        ["T", "episode가 끝나는 시각"],
                    ]}/>
                    <p>
                        이것을 <strong>forward view</strong>라고 한다. 상태마다 앞으로 받을 보상을 내다본다. episode가 끝나기 전에는 계산할 수
                        없다. <strong>backward view</strong>인 TD(λ)는 뒤를 돌아본다. 상태마다 지금 일어난 일에 얼마나 책임이 있는지를
                        eligibility trace로 기록해 두고, TD error가 나올 때마다 trace에 비례해 모든 상태를 고친다.
                    </p>
                    <BlockMath math="\begin{gathered} z_t(s) = \gamma\lambda\, z_{t-1}(s) + \mathbf{1}[S_t = s] \\[4pt] V(s) \leftarrow V(s) + \alpha\, \delta_t\, z_t(s) \quad \text{for all } s \end{gathered}"/>
                    <Terms items={[
                        ["z_t(s)", <><strong>새로 추가된 항</strong>. 상태 s의 accumulating eligibility trace. episode를 시작하기 전에는 0이다</>],
                        ["\\mathbf{1}[S_t = s]", "s가 지금 상태이면 1, 아니면 0"],
                        ["\\gamma\\lambda", "스텝마다 trace에 곱하는 decay"],
                        ["\\delta_t", "시각 t의 한 스텝 TD error"],
                        ["\\alpha", "step size"],
                    ]}/>
                    <p>
                        <strong>두 관점이 일치하는 조건.</strong> 갱신을 <em>offline</em>으로 하면, 곧 episode 동안{" "}
                        <InlineMath math="V"/>를 고정하고 변화량을 끝에 한꺼번에 더하면, TD(λ)와 λ-return 알고리즘의 총변화량은 정확히
                        같다(아래 증명). 그런데 TD(λ)는 보통 <em>online</em>으로 쓴다. 이때는 trace가 예전 값을 가리키는 동안{" "}
                        <InlineMath math="V"/>가 바뀌므로 둘은 근사적으로만 같고, 차이는 <InlineMath math="\alpha"/>가 작을수록 줄어든다.
                    </p>
                    <p>
                        <strong>True online TD(λ)</strong>(van Seijen &amp; Sutton, 2014)는 이 차이를 없앤다. 비교 대상으로{" "}
                        <em>online</em> forward view를 쓰는데, 매 스텝 그때까지 본 데이터에서 자른 λ-return을 target으로 삼는 알고리즘이다.
                        trace를 <em>dutch trace</em>로 바꾸고 작은 보정 항을 더하면 매 스텝 이 forward view와 정확히 같은 값을 낸다. 표와
                        선형 function approximation에서 성립한다.
                    </p>
                    <BlockMath math="\begin{gathered} z_t(s) = \gamma\lambda\, z_{t-1}(s) + \big(1 - \alpha\gamma\lambda\, z_{t-1}(s)\big)\,\mathbf{1}[S_t = s] \\[4pt] V(s) \leftarrow V(s) + \alpha\big(\delta_t + V(S_t) - V_{\text{old}}\big) z_t(s) - \alpha\big(V(S_t) - V_{\text{old}}\big)\mathbf{1}[S_t = s] \end{gathered}"/>
                    <Terms items={[
                        ["z_t(s)", <><strong>새로 추가된 항</strong>. dutch trace. 다시 방문하면 1보다 적게 더한다</>],
                        ["V_{\\text{old}}", <><strong>새로 추가된 항</strong>. 직전 갱신을 하기 전의 <InlineMath math="S_t"/>의 value. episode가 시작할 때는 0이다</>],
                        ["V(S_t)", "이번 갱신 직전의 현재 상태의 value"],
                        ["\\delta_t", "한 스텝 TD error"],
                        ["\\alpha, \\gamma, \\lambda", "step size, discount factor, trace의 decay"],
                        ["\\mathbf{1}[S_t = s]", "s가 지금 상태이면 1, 아니면 0"],
                    ]}/>
                </>}
            />

            <h2>{t("Batch Updating and Certainty Equivalence", "Batch 갱신과 certainty equivalence")}</h2>
            <T
                en={<>
                    <p>
                        With a finite set of episodes that is replayed until the values stop changing, both methods converge for a
                        small enough <InlineMath math="\alpha"/>, but to different answers. Monte Carlo converges to the average of
                        the returns observed from each state. That minimizes the squared error on the data already seen. TD(0)
                        converges to the solution of
                    </p>
                    <BlockMath math="V(s) = \hat r(s) + \gamma \sum_{s'} \hat p(s' \mid s)\, V(s')"/>
                    <Terms items={[
                        ["V(s)", "value reached by batch TD(0)"],
                        ["\\hat r(s)", "average reward observed when leaving s"],
                        ["\\hat p(s' \\mid s)", "fraction of the visits to s that were followed by s'"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        These are the exact values of the maximum-likelihood model of the Markov process, the{" "}
                        <strong>certainty-equivalence</strong> estimate. It is what we would compute if the counted frequencies were
                        the true probabilities. TD never builds this model, yet its fixed point uses the Markov property: a state
                        that leads to a well-known state inherits that knowledge. If the state signal is not Markov, this advantage
                        turns into an error that more data does not remove.
                    </p>
                </>}
                ko={<>
                    <p>
                        유한한 episode 묶음을 값이 더 변하지 않을 때까지 되풀이해 학습한다고 하자. <InlineMath math="\alpha"/>가 충분히
                        작으면 두 방법 모두 수렴하지만 답이 다르다. Monte Carlo는 상태마다 관측한 return의 평균으로 간다. 이미 본 데이터에
                        대한 제곱 오차를 가장 작게 하는 값이다. TD(0)는 다음 방정식의 해로 간다.
                    </p>
                    <BlockMath math="V(s) = \hat r(s) + \gamma \sum_{s'} \hat p(s' \mid s)\, V(s')"/>
                    <Terms items={[
                        ["V(s)", "batch TD(0)가 수렴하는 값"],
                        ["\\hat r(s)", "s를 떠날 때 받은 보상의 평균"],
                        ["\\hat p(s' \\mid s)", "s를 방문한 것 가운데 바로 다음이 s'였던 비율"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        데이터에서 maximum likelihood로 추정한 Markov 과정의 정확한 value다. 세어 본 빈도가 진짜 확률이라고 믿고 계산한 값이라서{" "}
                        <strong>certainty-equivalence</strong> 추정이라고 부른다. TD는 이 모델을 실제로 만들지 않지만 fixed point에는 Markov 성질이
                        들어 있다. 이미 잘 아는 상태로 이어지는 상태는 그 정보를 물려받는다. 상태가 Markov가 아니면 이 이점은 오차가 되고,
                        데이터를 늘려도 사라지지 않는다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Converges to <InlineMath math="v_\pi"/></strong> with probability 1 in the tabular case, when every
                        state is visited infinitely often and the step sizes satisfy{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/> and <InlineMath math="\sum_t \alpha_t^2 < \infty"/> (Jaakkola et
                        al., 1994). With a constant step size, as in the demo, the error stops falling at a level that grows with{" "}
                        <InlineMath math="\alpha"/>.</li>
                    <li><strong>Bias and variance</strong>: small <InlineMath math="n"/> or <InlineMath math="\lambda"/> gives biased
                        targets with low variance, large values the opposite.</li>
                    <li><strong>Accumulating traces can diverge.</strong> When a state is revisited often and{" "}
                        <InlineMath math="\lambda"/> is near 1, its trace exceeds 1 and the effective step size becomes too large.
                        The dutch trace never exceeds <InlineMath math="1/\alpha"/>, which prevents this in a table.</li>
                    <li><strong>Continuing tasks</strong> are possible, because no update waits for the end of an episode. Offline
                        methods lose this property.</li>
                    <li><strong>Cost per step</strong>: <InlineMath math="O(1)"/> for TD(0) and <InlineMath math="O(|S|)"/> for TD(λ)
                        with a plain loop over the traces. Skipping traces that have decayed to almost zero makes it cheaper.{" "}
                        <InlineMath math="n"/>-step TD stores the last <InlineMath math="n"/> states and rewards.</li>
                </ul>}
                ko={<ul>
                    <li><strong><InlineMath math="v_\pi"/>로 수렴한다.</strong> 표를 쓰고, 모든 상태를 무한히 자주 방문하며, step size가{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/>, <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족하면
                        확률 1로 수렴한다(Jaakkola et al., 1994). 데모처럼 step size가 상수이면 오차가 어느 수준에서 더 줄지 않는다. 그
                        수준은 <InlineMath math="\alpha"/>가 클수록 높다.</li>
                    <li><strong>편향과 분산</strong>: <InlineMath math="n"/>이나 <InlineMath math="\lambda"/>가 작으면 target의 편향이
                        크고 분산이 작다. 크면 반대다.</li>
                    <li><strong>accumulating trace는 발산할 수 있다.</strong> <InlineMath math="\lambda"/>가 1에 가깝고 같은 상태를 자주
                        다시 지나면 trace가 1보다 커지고, 실제로 적용되는 step size가 지나치게 커진다. dutch trace는{" "}
                        <InlineMath math="1/\alpha"/>을 넘지 않아서 표에서는 이런 일이 생기지 않는다.</li>
                    <li><strong>끝나지 않는 과제</strong>에도 쓸 수 있다. 갱신이 episode의 끝을 기다리지 않기 때문이다. offline으로 갱신하면
                        이 장점은 없어진다.</li>
                    <li><strong>스텝당 비용</strong>: TD(0)는 <InlineMath math="O(1)"/>, 모든 trace를 그대로 도는 TD(λ)는{" "}
                        <InlineMath math="O(|S|)"/>이다. 거의 0으로 줄어든 trace를 건너뛰면 더 싸진다. <InlineMath math="n"/>-step TD는
                        최근 상태와 보상을 <InlineMath math="n"/>개씩 저장한다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Online TD(λ) with accumulating traces. <InlineMath math="\lambda = 0"/> turns it into TD(0), since only the
                    current state then has a nonzero trace.
                </p>}
                ko={<p>
                    accumulating trace를 쓰는 online TD(λ)다. <InlineMath math="\lambda = 0"/>이면 지금 상태의 trace만 남으므로 TD(0)와
                    같다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Reset the traces at the start of each episode. Forgetting this sends the credit for one episode to states of
                        the previous one.</li>
                    <li>Compute the TD error with the table as it is now. If <InlineMath math="s'"/> is terminal, its value is 0.</li>
                    <li>Let all traces decay, then mark the current state. The order matters: the current state must enter with full
                        weight.</li>
                    <li>Update every state, not only the current one. This is where a reward reaches states visited many steps
                        ago.</li>
                </ol>}
                ko={<ol>
                    <li>episode를 시작할 때마다 trace를 0으로 되돌린다. 잊으면 이번 episode의 결과가 지난 episode의 상태에까지 반영된다.</li>
                    <li>지금의 표로 TD error를 계산한다. <InlineMath math="s'"/>이 terminal state이면 그 value는 0이다.</li>
                    <li>모든 trace를 줄인 다음 지금 상태에 1을 더한다. 순서가 중요하다. 지금 상태는 줄지 않은 가중치로 들어가야 한다.</li>
                    <li>지금 상태만이 아니라 모든 상태를 고친다. 여러 스텝 전에 지나온 상태에도 보상이 전해지는 것이 이 줄 덕분이다.</li>
                </ol>}
            />

            <Proof title={t("Forward and backward views are equal for offline updating", "offline 갱신에서는 두 관점이 같다")}>
                <T
                    en={<>
                        <p>
                            Assume that <InlineMath math="V"/> does not change during the episode and that terminal states have value 0.
                        </p>
                        <p>
                            <strong>Step 1.</strong> The λ-return satisfies a recursion, which follows from its definition by
                            separating the first reward:{" "}
                            <InlineMath math="G_t^\lambda = R_{t+1} + \gamma\big[(1-\lambda)V(S_{t+1}) + \lambda G_{t+1}^\lambda\big]"/>.
                            Subtract <InlineMath math="V(S_t)"/>:
                        </p>
                        <BlockMath math="\begin{gathered} G_t^\lambda - V(S_t) = \delta_t + \gamma\lambda\big[G_{t+1}^\lambda - V(S_{t+1})\big] \\[4pt] = \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t}\, \delta_k \end{gathered}"/>
                        <Terms items={[
                            ["G_t^\\lambda", "λ-return from time t"],
                            ["\\delta_k", "one-step TD error at time k, computed with the fixed V"],
                            ["\\gamma\\lambda", "discount factor times trace parameter"],
                            ["T", "end of the episode, where the bracket is 0"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Add up the forward updates of a state <InlineMath math="s"/> and exchange the
                            two sums:
                        </p>
                        <BlockMath math="\begin{gathered} \sum_{t=0}^{T-1} \alpha\big[G_t^\lambda - V(S_t)\big]\mathbf{1}[S_t = s] = \alpha \sum_{k=0}^{T-1} \delta_k \sum_{t=0}^{k} (\gamma\lambda)^{k-t}\, \mathbf{1}[S_t = s] \\[4pt] = \sum_{k=0}^{T-1} \alpha\, \delta_k\, z_k(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\mathbf{1}[S_t = s]", "1 if s was visited at time t, otherwise 0"],
                            ["z_k(s)", "accumulating trace: exactly the inner sum, written recursively"],
                            ["\\alpha", "step size"],
                            ["t, k", "time of the visit and time of the later TD error"],
                        ]}/>
                        <p>
                            The right-hand side is the total change made by TD(λ). Step 1 replaced the value inside each{" "}
                            <InlineMath math="\delta_k"/> by the same table, so the argument fails as soon as{" "}
                            <InlineMath math="V"/> changes within the episode. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            episode 동안 <InlineMath math="V"/>가 바뀌지 않고 terminal state의 value는 0이라고 가정한다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 정의에서 첫 보상을 따로 떼면 λ-return의 점화식{" "}
                            <InlineMath math="G_t^\lambda = R_{t+1} + \gamma\big[(1-\lambda)V(S_{t+1}) + \lambda G_{t+1}^\lambda\big]"/>을
                            얻는다. 양변에서 <InlineMath math="V(S_t)"/>를 뺀다.
                        </p>
                        <BlockMath math="\begin{gathered} G_t^\lambda - V(S_t) = \delta_t + \gamma\lambda\big[G_{t+1}^\lambda - V(S_{t+1})\big] \\[4pt] = \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t}\, \delta_k \end{gathered}"/>
                        <Terms items={[
                            ["G_t^\\lambda", "시각 t의 λ-return"],
                            ["\\delta_k", "고정된 V로 계산한 시각 k의 TD error"],
                            ["\\gamma\\lambda", "discount factor와 trace decay의 곱"],
                            ["T", "episode가 끝나는 시각. 여기서 대괄호 안은 0이다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 상태 <InlineMath math="s"/>에 대한 forward 갱신을 모두 더하고 합의 순서를 바꾼다.
                        </p>
                        <BlockMath math="\begin{gathered} \sum_{t=0}^{T-1} \alpha\big[G_t^\lambda - V(S_t)\big]\mathbf{1}[S_t = s] = \alpha \sum_{k=0}^{T-1} \delta_k \sum_{t=0}^{k} (\gamma\lambda)^{k-t}\, \mathbf{1}[S_t = s] \\[4pt] = \sum_{k=0}^{T-1} \alpha\, \delta_k\, z_k(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\mathbf{1}[S_t = s]", "시각 t에 s를 방문했으면 1, 아니면 0"],
                            ["z_k(s)", "accumulating trace. 안쪽 합을 점화식으로 쓴 것이다"],
                            ["\\alpha", "step size"],
                            ["t, k", "방문한 시각과 그 뒤에 TD error가 나온 시각"],
                        ]}/>
                        <p>
                            우변은 TD(λ)가 만드는 총변화량이다. 1단계는 모든 <InlineMath math="\delta_k"/>를 같은 표로 계산했다는 점을 썼다.
                            따라서 episode 도중에 <InlineMath math="V"/>가 바뀌면 이 논리는 성립하지 않는다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The random walk has 19 states in a row. Each step goes left or right with equal probability. Leaving on the
                        left pays −1, on the right +1, so the true values lie on a straight line. The upper plot shows the values of
                        one learner, and the bars show its trace at the end of the episode (trace methods only). The chart shows
                        the RMS error averaged over states and 50 learners. All methods see the same episodes for the same seed.
                    </p>
                    <ul>
                        <li>With <code>n_step</code> and <code>alpha</code> = 0.1, <code>n</code> = 1 ends with an error of about
                            0.09 and <code>n</code> = 1000 (Monte Carlo) with 0.50 to 0.55. During the first ten episodes{" "}
                            <code>n</code> = 16 is the fastest of these settings (mean error 0.32, against 0.51 for{" "}
                            <code>n</code> = 1).</li>
                        <li>Choose <code>td_lambda</code> with <code>offline</code> on, then <code>lambda_return</code>. The curves
                            coincide. With <code>offline</code> off they separate.</li>
                        <li>Set <code>lam</code> = 1 and <code>alpha</code> = 0.1. Online <code>td_lambda</code> diverges, while{" "}
                            <code>true_online</code> gives the same curve as <code>n_step</code> with <code>n</code> = 1000.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        random walk에는 상태 19개가 한 줄로 있다. 스텝마다 같은 확률로 왼쪽이나 오른쪽으로 간다. 왼쪽 끝으로 나가면 −1,
                        오른쪽 끝으로 나가면 +1을 받으므로 참값은 직선이 된다. 위 그림은 learner 하나의 value이고, 막대는 episode가 끝났을 때의
                        trace다(trace를 쓰는 방법에만 나온다). 그래프는 상태와 learner 50개에 대해 평균한 RMS 오차다. seed가 같으면 모든
                        방법이 똑같은 episode를 본다.
                    </p>
                    <ul>
                        <li><code>n_step</code>에서 <code>alpha</code>가 0.1일 때 <code>n</code> = 1의 마지막 오차는 약 0.09이고{" "}
                            <code>n</code> = 1000(Monte Carlo)은 0.50~0.55다. 처음 열 episode에서는 <code>n</code> = 16이 가장 빠르다.
                            평균 오차가 0.32이고, <code>n</code> = 1은 0.51이다.</li>
                        <li><code>td_lambda</code>에서 <code>offline</code>을 켜고 학습한 다음 <code>lambda_return</code>으로 바꾸면 두
                            곡선이 겹친다. <code>offline</code>을 끄면 갈라진다.</li>
                        <li><code>lam</code>을 1, <code>alpha</code>를 0.1로 두면 online <code>td_lambda</code>는 발산한다.{" "}
                            <code>true_online</code>은 <code>n</code> = 1000인 <code>n_step</code>과 같은 곡선을 그린다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="td_learning" fps={8}
                label={t("TD prediction on the 19-state random walk", "상태 19개 random walk의 TD prediction")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "method", values: ["n_step", "lambda_return", "td_lambda", "true_online"]},
                    {name: "n", values: [1, 4, 16, 1000]},
                    {name: "lam", values: [0, 0.8, 0.95, 1]},
                    {name: "alpha", values: [0.02, 0.05, 0.1, 0.4]},
                    {name: "offline", values: [false, true]},
                ]}
                hint={t("n applies to n_step, lam to the other three, offline to td_lambda.",
                    "n은 n_step에만, lam은 나머지 셋에만, offline은 td_lambda에만 적용된다.")}
                charts={[{
                    title: {en: "RMS error, mean of 50 learners", ko: "RMS 오차 (learner 50개 평균)"}, yRange: [0, 0.8],
                    series: [{metric: "rms", label: {en: "RMS error", ko: "RMS 오차"}}],
                }]}
                scene={({frame}) => (
                    <WalkScene trace={frame.arrays.trace} traceLabel="trace" lines={[
                        {values: frame.arrays.truth, color: "var(--muted)", label: t("true value", "참값"), dashed: true},
                        {values: frame.arrays.v, color: "var(--accent)", label: t("estimate", "추정값")},
                    ]}/>
                )}
            />
            <T
                en={<p>
                    <strong>Batch comparison.</strong> Here the walk has five states. After each new episode, both methods are run to
                    convergence on all episodes so far, for 100 independent data sets. After the first episode they agree, because
                    only one exit has been seen and both methods assign its reward to every visited state. From the second episode
                    on, batch TD has the lower error, for example 0.23 to 0.27 against 0.35 to 0.37 after ten episodes (five seeds).
                </p>}
                ko={<p>
                    <strong>batch 비교.</strong> 여기서는 상태가 다섯 개다. episode가 하나 늘 때마다 그때까지의 모든 episode로 두 방법을
                    수렴할 때까지 학습시키고, 이를 독립된 dataset 100개로 되풀이한다. 첫 episode 뒤에는 둘이 같다. 출구를 하나만 보았으므로 두 방법 모두 지나온
                    상태에 그 출구의 보상을 적기 때문이다. 두 번째 episode부터는 batch TD의 오차가 더 작다. 열 episode 뒤에 seed 다섯 개에서 TD는 0.23~0.27, Monte Carlo는 0.35~0.37이었다.
                </p>}
            />
            <TrainingLab
                slug="td_learning" fps={8} overrides={{task: "batch", states: 5, runs: 100}}
                label={t("Batch TD and batch Monte Carlo", "batch TD와 batch Monte Carlo")}
                xLabel={{en: "episodes in the batch", ko: "batch에 든 episode 수"}}
                controls={[{name: "states", values: [5, 9, 19]}]}
                charts={[{
                    title: {en: "RMS error, mean of 100 data sets", ko: "RMS 오차 (dataset 100개 평균)"}, yRange: [0, 0.9],
                    series: [
                        {metric: "rms_td", label: {en: "batch TD", ko: "batch TD"}},
                        {metric: "rms_mc", label: {en: "batch Monte Carlo", ko: "batch Monte Carlo"}},
                    ],
                }]}
                scene={({frame}) => (
                    <WalkScene lines={[
                        {values: frame.arrays.truth, color: "var(--muted)", label: t("true value", "참값"), dashed: true},
                        {values: frame.arrays.v, color: "var(--accent)", label: "batch TD"},
                        {values: frame.arrays.v_mc, color: "var(--accent-2)", label: "batch Monte Carlo"},
                    ]}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="tabular" slug="td_learning" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    R. S. Sutton,{" "}
                    <a href="https://doi.org/10.1007/BF00115009" target="_blank" rel="noopener noreferrer">
                        <em>Learning to Predict by the Methods of Temporal Differences</em></a>, Machine Learning 3, 1988.
                </li>
                <li>
                    H. van Seijen, R. S. Sutton,{" "}
                    <a href="https://proceedings.mlr.press/v32/seijen14.html" target="_blank" rel="noopener noreferrer">
                        <em>True Online TD(lambda)</em></a>, ICML 2014.
                </li>
                <li>
                    H. van Seijen, A. R. Mahmood, P. M. Pilarski, M. C. Machado, R. S. Sutton,{" "}
                    <a href="https://arxiv.org/abs/1512.04087" target="_blank" rel="noopener noreferrer">
                        <em>True Online Temporal-Difference Learning</em></a>, JMLR 17, 2016.
                </li>
                <li>
                    T. Jaakkola, M. I. Jordan, S. P. Singh,{" "}
                    <a href="https://doi.org/10.1162/neco.1994.6.6.1185" target="_blank" rel="noopener noreferrer">
                        <em>On the Convergence of Stochastic Iterative Dynamic Programming Algorithms</em></a>,
                    Neural Computation 6(6), 1994.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Chapters 6, 7 and 12.
                </li>
            </ul>
        </>
    )
}

export default TdLearningPage
