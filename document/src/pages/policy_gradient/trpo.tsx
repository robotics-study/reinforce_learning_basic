import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene} from "../../components/lab/scenes";
import python from "../../../../python/rl/policy_gradient/trpo.py?raw";
import typescript from "../../libs/rl/algorithms/policy_gradient/trpo.ts?raw";

const PSEUDOCODE = `theta = policy weights;  w = critic weights
repeat:
    collect a batch with pi(. | s; theta), compute advantages A by GAE       # 1
    g = gradient of mean(ratio * A) at theta                                 # 2
    x = conjugate_gradient(v -> F v + damping * v, g)                        # 3
    step = sqrt(2 * delta / (x . (F x + damping * x))) * x                   # 4
    for fraction in 1, 1/2, 1/4, ...:                                        # 5
        candidate = theta + fraction * step
        if mean KL <= delta and the surrogate improved:
            theta = candidate;  break
    fit the critic to the value targets                                      # 6`

const TrpoPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A gradient tells which direction improves the policy and says nothing about how far to go. In supervised
                    learning a step that is too long gets corrected by the next batch. In reinforcement learning the bad policy
                    collects the next batch, so one long step can ruin the data and the run with it. Trust region policy
                    optimization (Schulman et al., 2015) limits how much the <em>behaviour</em> of the policy may change in one
                    update and takes the best step inside that limit.
                </p>}
                ko={<p>
                    기울기는 정책이 좋아지는 방향을 알려 주지만 얼마나 가야 하는지는 알려 주지 않는다. Supervised learning에서는 너무 멀리 가도 다음
                    batch가 바로잡아 준다. 강화학습에서는 나빠진 정책이 다음 batch를 모은다. 그래서 지나치게 긴 step 한 번이 데이터를 망치고
                    정책의 성능을 크게 떨어뜨릴 수 있다. Trust region policy optimization(Schulman et al., 2015)은 한 번의 갱신에서 정책의{" "}
                    <em>행동</em>이 바뀌는 양을 제한하고, 그 안에서 가장 좋은 step을 고른다.
                </p>}
            />

            <h2>{t("Performance Difference and the Surrogate Objective", "Performance difference와 surrogate objective")}</h2>
            <T
                en={<>
                    <p>
                        Start with an exact statement about two arbitrary policies. The performance difference lemma (Kakade &amp;
                        Langford, 2002) says that the gain of a new policy is its average advantage, measured with the advantage
                        function of the old one:
                    </p>
                    <BlockMath math="J(\tilde\pi) - J(\pi) = \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\tilde\pi},\, a \sim \tilde\pi}\big[A^\pi(s, a)\big]"/>
                    <Terms items={[
                        ["J", "expected discounted return"],
                        ["\\pi, \\tilde\\pi", "old policy and new policy"],
                        ["d^{\\tilde\\pi}", <><strong>new term</strong>: discounted state distribution of the new policy, <InlineMath math="d(s) = (1 - \gamma) \sum_t \gamma^t \Pr(s_t = s)"/></>],
                        ["A^\\pi", "advantage function of the old policy"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The states come from the new policy, which we have not run yet. If the two policies are close, their state
                        distributions are close too, so the states of the old policy can be used instead. The actions are corrected
                        exactly by importance weights:
                    </p>
                    <BlockMath math="L_\pi(\tilde\pi) = J(\pi) + \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^\pi,\, a \sim \pi}\Big[\frac{\tilde\pi(a \mid s)}{\pi(a \mid s)}\, A^\pi(s, a)\Big]"/>
                    <Terms items={[
                        ["L_\\pi(\\tilde\\pi)", <><strong>new term</strong>: surrogate objective, computable from data of the old policy</>],
                        ["d^\\pi", "discounted state distribution of the old policy"],
                        ["\\tilde\\pi(a \\mid s) / \\pi(a \\mid s)", "probability ratio, the importance weight of the action"],
                        ["A^\\pi", "advantage function of the old policy"],
                        ["J(\\pi), \\gamma", "return of the old policy, discount factor"],
                    ]}/>
                    <p>
                        At <InlineMath math="\tilde\pi = \pi"/> the surrogate has the same value and the same gradient as{" "}
                        <InlineMath math="J"/>. Far away it can be arbitrarily wrong.
                    </p>
                </>}
                ko={<>
                    <p>
                        임의의 두 정책 사이에 정확히 성립하는 식에서 출발한다. Performance difference lemma(Kakade &amp; Langford,
                        2002)에 따르면 새 정책의 return 증가량은 새 정책이 평균적으로 얻는 advantage와 같다. 이때 advantage는 예전 정책의
                        것을 쓴다.
                    </p>
                    <BlockMath math="J(\tilde\pi) - J(\pi) = \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\tilde\pi},\, a \sim \tilde\pi}\big[A^\pi(s, a)\big]"/>
                    <Terms items={[
                        ["J", "기대 discounted return"],
                        ["\\pi, \\tilde\\pi", "예전 정책과 새 정책"],
                        ["d^{\\tilde\\pi}", <><strong>새로 추가된 항</strong>. 새 정책의 discounted state distribution. <InlineMath math="d(s) = (1 - \gamma) \sum_t \gamma^t \Pr(s_t = s)"/></>],
                        ["A^\\pi", "예전 정책의 advantage 함수"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        상태가 새 정책의 분포에서 나오는데, 새 정책은 아직 실행해 보지 않았다. 두 정책이 가까우면 상태 분포도 가까우므로 예전
                        정책의 상태를 대신 쓸 수 있다. 행동은 importance weight로 정확히 보정한다.
                    </p>
                    <BlockMath math="L_\pi(\tilde\pi) = J(\pi) + \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^\pi,\, a \sim \pi}\Big[\frac{\tilde\pi(a \mid s)}{\pi(a \mid s)}\, A^\pi(s, a)\Big]"/>
                    <Terms items={[
                        ["L_\\pi(\\tilde\\pi)", <><strong>새로 추가된 항</strong>. 예전 정책의 데이터로 계산할 수 있는 surrogate objective</>],
                        ["d^\\pi", "예전 정책의 discounted state distribution"],
                        ["\\tilde\\pi(a \\mid s) / \\pi(a \\mid s)", "probability ratio. 행동의 importance weight"],
                        ["A^\\pi", "예전 정책의 advantage 함수"],
                        ["J(\\pi), \\gamma", "예전 정책의 return, discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="\tilde\pi = \pi"/>에서 surrogate objective는 <InlineMath math="J"/>와 값도 같고 기울기도 같다. 멀리
                        떨어진 곳에서는 얼마든지 틀릴 수 있다.
                    </p>
                </>}
            />

            <h2>{t("The Trust Region", "Trust region")}</h2>
            <T
                en={<>
                    <p>
                        The error of the surrogate can be bounded by the distance between the policies, measured with the KL
                        divergence:
                    </p>
                    <BlockMath math="\begin{gathered} J(\tilde\pi) \;\ge\; L_\pi(\tilde\pi) - C \max_s D_{\mathrm{KL}}\big(\pi(\cdot \mid s)\,\|\,\tilde\pi(\cdot \mid s)\big) \\[4pt] C = \frac{4 \epsilon \gamma}{(1 - \gamma)^2}, \qquad \epsilon = \max_{s, a} |A^\pi(s, a)| \end{gathered}"/>
                    <Terms items={[
                        ["J(\\tilde\\pi)", "true return of the new policy"],
                        ["L_\\pi(\\tilde\\pi)", "surrogate objective"],
                        ["D_{\\mathrm{KL}}", "KL divergence between the action distributions in one state"],
                        ["C", <><strong>new term</strong>: penalty coefficient</>],
                        ["\\epsilon", "largest absolute advantage"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        Maximizing the right-hand side at every iteration can never make the policy worse. The guarantee is of
                        little practical use, though: with <InlineMath math="\gamma = 0.99"/> the coefficient is about{" "}
                        <InlineMath math="40{,}000\,\epsilon"/>, and the steps would be tiny. TRPO keeps the idea and changes the
                        problem. The penalty becomes a constraint with a radius chosen by hand, the maximum over states becomes a
                        mean, and expectations become sample averages:
                    </p>
                    <BlockMath math="\begin{gathered} \max_{\theta}\; \hat{\mathbb{E}}\Big[\frac{\pi_\theta(a \mid s)}{\pi_{\mathrm{old}}(a \mid s)}\, \hat A\Big] \\[4pt] \text{subject to}\quad \hat{\mathbb{E}}\big[D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot \mid s)\,\|\,\pi_\theta(\cdot \mid s))\big] \le \delta \end{gathered}"/>
                    <Terms items={[
                        ["\\theta", "new policy weights"],
                        ["\\pi_{\\mathrm{old}}", "policy that collected the batch"],
                        ["\\hat{\\mathbb{E}}", "average over the batch"],
                        ["\\hat A", "advantage estimated with GAE"],
                        ["\\delta", <><strong>new term</strong>: radius of the trust region (<code>max_kl</code>)</>],
                        ["D_{\\mathrm{KL}}", "KL divergence"],
                    ]}/>
                    <p>
                        After these changes the improvement is no longer guaranteed. What remains is a step size with a meaning that
                        does not depend on how the network is parameterized.
                    </p>
                </>}
                ko={<>
                    <p>
                        Surrogate objective의 오차는 두 정책의 거리로 제한된다. 거리는 KL divergence로 잰다.
                    </p>
                    <BlockMath math="\begin{gathered} J(\tilde\pi) \;\ge\; L_\pi(\tilde\pi) - C \max_s D_{\mathrm{KL}}\big(\pi(\cdot \mid s)\,\|\,\tilde\pi(\cdot \mid s)\big) \\[4pt] C = \frac{4 \epsilon \gamma}{(1 - \gamma)^2}, \qquad \epsilon = \max_{s, a} |A^\pi(s, a)| \end{gathered}"/>
                    <Terms items={[
                        ["J(\\tilde\\pi)", "새 정책의 실제 return"],
                        ["L_\\pi(\\tilde\\pi)", "surrogate objective"],
                        ["D_{\\mathrm{KL}}", "한 상태에서 두 행동 분포 사이의 KL divergence"],
                        ["C", <><strong>새로 추가된 항</strong>. penalty의 계수</>],
                        ["\\epsilon", "advantage의 최대 절댓값"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        매번 우변을 최대화하면 정책은 절대로 나빠지지 않는다. 다만 이 보장을 그대로 쓰기는 어렵다.{" "}
                        <InlineMath math="\gamma = 0.99"/>이면 계수가 약 <InlineMath math="40{,}000\,\epsilon"/>이어서 step이 아주
                        작아진다. TRPO는 생각은 유지하고 문제를 바꾼다. Penalty 대신 반지름을 직접 정한 제약을 두고, 상태에 대한 최댓값 대신
                        평균을 쓰며, 기댓값은 sample mean으로 계산한다.
                    </p>
                    <BlockMath math="\begin{gathered} \max_{\theta}\; \hat{\mathbb{E}}\Big[\frac{\pi_\theta(a \mid s)}{\pi_{\mathrm{old}}(a \mid s)}\, \hat A\Big] \\[4pt] \text{subject to}\quad \hat{\mathbb{E}}\big[D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot \mid s)\,\|\,\pi_\theta(\cdot \mid s))\big] \le \delta \end{gathered}"/>
                    <Terms items={[
                        ["\\theta", "새 정책의 가중치"],
                        ["\\pi_{\\mathrm{old}}", "batch를 모은 정책"],
                        ["\\hat{\\mathbb{E}}", "batch에 대한 평균"],
                        ["\\hat A", "GAE로 추정한 advantage"],
                        ["\\delta", <><strong>새로 추가된 항</strong>. trust region의 반지름(<code>max_kl</code>)</>],
                        ["D_{\\mathrm{KL}}", "KL divergence"],
                    ]}/>
                    <p>
                        이렇게 바꾸면 성능이 나빠지지 않는다는 보장은 사라진다. 대신 신경망을 어떻게 parameterization했는지와 무관한 뜻을 가진 step size가 남는다.
                    </p>
                </>}
            />

            <h2>{t("Natural Gradient by Conjugate Gradient", "Conjugate gradient로 구하는 natural gradient")}</h2>
            <T
                en={<>
                    <p>
                        For a small step, approximate the objective linearly and the constraint quadratically. The KL divergence
                        and its gradient are zero at the old policy, so its second derivative, the Fisher information matrix, is
                        the first term that counts:
                    </p>
                    <BlockMath math="\begin{gathered} \max_x\; g^\top x \quad \text{subject to} \quad \tfrac12\, x^\top F x \le \delta \\[4pt] x^* = \sqrt{\frac{2 \delta}{g^\top F^{-1} g}}\; F^{-1} g \end{gathered}"/>
                    <Terms items={[
                        ["x", "change of the weights"],
                        ["g", "gradient of the surrogate at the old weights"],
                        ["F", <><strong>new term</strong>: Fisher matrix, <InlineMath math="F = \hat{\mathbb{E}}_s\, \mathbb{E}_{a \sim \pi}[\nabla \log \pi\, \nabla \log \pi^\top]"/></>],
                        ["F^{-1} g", "natural gradient direction (Kakade, 2001)"],
                        ["\\delta", "radius of the trust region"],
                    ]}/>
                    <p>
                        Weights that hardly affect the action probabilities may move a lot, and sensitive ones move little. The small
                        policy here has 1,282 weights, so <InlineMath math="F"/> would have 1.6 million entries. Conjugate gradient
                        solves <InlineMath math="F x = g"/> approximately and needs only products{" "}
                        <InlineMath math="F v"/>.
                    </p>
                    <p>
                        Libraries usually compute such a product by differentiating the KL divergence twice. The automatic
                        differentiation of this site is first order only, so the code uses the Gauss-Newton form, which splits the
                        network from the softmax:
                    </p>
                    <BlockMath math="F v = \hat{\mathbb{E}}_s\big[J_s^\top M_s\, J_s\, v\big], \qquad M_s = \mathrm{diag}(p) - p\, p^\top"/>
                    <Terms items={[
                        ["v", "any vector of the size of the weights"],
                        ["J_s", <><strong>new term</strong>: Jacobian of the logits in state s with respect to the weights</>],
                        ["M_s", <><strong>new term</strong>: Fisher matrix of the softmax with respect to its logits</>],
                        ["p", "action probabilities in state s"],
                        ["\\hat{\\mathbb{E}}_s", "average over the states of the batch"],
                    ]}/>
                    <p>
                        <InlineMath math="J_s v"/> is computed in one forward pass that carries derivatives along with the
                        activations, and multiplication by <InlineMath math="J_s^\top"/> is ordinary backpropagation. At the old
                        policy this is exactly the Hessian of the mean KL divergence, not an approximation. The other part of that
                        Hessian contains the gradient of the KL divergence with respect to the logits, which is zero there. A test
                        in the repository compares the product with finite differences of the KL gradient.
                    </p>
                    <p>
                        The two approximations are only local, so a backtracking line search follows. It halves the step until the
                        measured KL divergence is at most <InlineMath math="\delta"/> and the surrogate has improved.
                    </p>
                </>}
                ko={<>
                    <p>
                        Step이 작으면 objective는 일차식으로, 제약은 이차식으로 근사할 수 있다. 예전 정책에서 KL divergence는 값도 0이고
                        기울기도 0이다. 그래서 처음으로 남는 항이 이차 미분이고, 이것이 Fisher 정보 행렬이다.
                    </p>
                    <BlockMath math="\begin{gathered} \max_x\; g^\top x \quad \text{subject to} \quad \tfrac12\, x^\top F x \le \delta \\[4pt] x^* = \sqrt{\frac{2 \delta}{g^\top F^{-1} g}}\; F^{-1} g \end{gathered}"/>
                    <Terms items={[
                        ["x", "가중치의 변화량"],
                        ["g", "예전 가중치에서 구한 surrogate objective의 기울기"],
                        ["F", <><strong>새로 추가된 항</strong>. Fisher 행렬. <InlineMath math="F = \hat{\mathbb{E}}_s\, \mathbb{E}_{a \sim \pi}[\nabla \log \pi\, \nabla \log \pi^\top]"/></>],
                        ["F^{-1} g", "natural gradient 방향(Kakade, 2001)"],
                        ["\\delta", "trust region의 반지름"],
                    ]}/>
                    <p>
                        행동 확률에 거의 영향을 주지 않는 가중치는 많이 움직이고, 민감한 가중치는 조금만 움직인다. 이 페이지의 작은 정책도
                        가중치가 1,282개라서 <InlineMath math="F"/>의 원소는 160만 개가 넘는다. Conjugate gradient를 쓰면{" "}
                        <InlineMath math="F v"/> 꼴의 곱만으로 <InlineMath math="F x = g"/>를 근사해 풀 수 있다.
                    </p>
                    <p>
                        라이브러리는 보통 KL divergence를 두 번 미분해 이 곱을 구한다. 이 사이트의 자동미분은 한 번만 미분할 수 있다. 그래서
                        코드는 신경망과 softmax를 나누어 쓰는 Gauss-Newton 꼴을 쓴다.
                    </p>
                    <BlockMath math="F v = \hat{\mathbb{E}}_s\big[J_s^\top M_s\, J_s\, v\big], \qquad M_s = \mathrm{diag}(p) - p\, p^\top"/>
                    <Terms items={[
                        ["v", "가중치와 크기가 같은 임의의 벡터"],
                        ["J_s", <><strong>새로 추가된 항</strong>. 상태 s에서 logit을 가중치로 미분한 Jacobian</>],
                        ["M_s", <><strong>새로 추가된 항</strong>. logit에 대한 softmax의 Fisher 행렬</>],
                        ["p", "상태 s에서의 행동 확률"],
                        ["\\hat{\\mathbb{E}}_s", "batch의 상태에 대한 평균"],
                    ]}/>
                    <p>
                        <InlineMath math="J_s v"/>는 activation과 함께 도함수를 앞으로 전달하는 forward pass 한 번으로 구한다.{" "}
                        <InlineMath math="J_s^\top"/>를 곱하는 것은 평범한 backward pass다. 예전 정책의 위치에서 이 곱은 평균 KL divergence의
                        Hessian과 정확히 같다. Hessian의 나머지 부분에는 KL divergence를 logit으로 미분한 기울기가 곱해져 있는데, 그
                        기울기가 이 위치에서 0이기 때문이다. 저장소의 테스트는 이 곱을 KL 기울기의 finite difference와 비교한다.
                    </p>
                    <p>
                        두 근사는 가까운 곳에서만 맞는다. 그래서 마지막에 backtracking line search를 한다. 실제로 잰 KL divergence가{" "}
                        <InlineMath math="\delta"/> 이하이고 surrogate objective가 좋아질 때까지 step을 절반씩 줄인다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Monotonic improvement holds for the theoretical algorithm only.</strong> It needs exact advantages,
                        the maximum over all states, and the coefficient <InlineMath math="C"/>. The practical algorithm limits a
                        sample average.</li>
                    <li><strong>Insensitive to the parameterization.</strong> To first order, the same change of the policy results
                        however the network is written. Damping weakens this property slightly.</li>
                    <li><strong>On-policy</strong>, with one policy step per batch.</li>
                    <li><strong>Cost per update</strong>: one gradient, one Fisher product per conjugate gradient iteration (a few
                        forward passes and one backward pass over the batch each), and one forward pass per line search trial.
                        Memory stays linear in the number of weights.</li>
                    <li><strong>Awkward to extend.</strong> Sharing layers between actor and critic, or using dropout, does not fit
                        the constraint well. PPO was designed with this in mind.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Monotonic improvement는 이론 속 알고리즘에서만 성립한다.</strong> 정확한 advantage, 모든 상태에 대한 최댓값, 계수{" "}
                        <InlineMath math="C"/>가 필요하다. 실제 알고리즘은 sample mean을 제한할 뿐이다.</li>
                    <li><strong>Parameterization에 둔감하다.</strong> 신경망을 어떻게 표현하든 일차 근사 범위에서는 정책이 똑같이 변한다.
                        Damping을 넣으면 이 성질이 조금 약해진다.</li>
                    <li><strong>On-policy</strong>이고, batch마다 정책을 한 번 움직인다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 기울기 한 번, conjugate gradient 반복마다 Fisher 곱 한 번, line search를
                        시도할 때마다 forward pass 한 번이다. Fisher 곱 한 번에는 batch 전체의 forward pass 몇 번과 backward pass 한 번이 든다. 메모리는
                        가중치 수에 비례한다.</li>
                    <li><strong>확장하기 번거롭다.</strong> Actor와 critic이 layer를 공유하거나 dropout을 쓰는 구조는 이 제약과 잘 맞지
                        않는다. PPO는 이 점을 고려해 만들어졌다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The direction comes from conjugate gradient, the length from the KL radius, and the line search checks both.
                </p>}
                ko={<p>
                    방향은 conjugate gradient로, 길이는 KL 반지름으로 정한다. Line search가 그 결과를 실제로 확인한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Collect a rather large batch, 1,024 steps here. The Fisher matrix and the gradient are both estimated from
                        it.</li>
                    <li>At the old weights all ratios are 1, and this is the usual policy gradient with normalized advantages.</li>
                    <li>Ten iterations are enough here. Damping keeps the system positive definite when some weights have no
                        influence on the actions.</li>
                    <li>Scale the direction so that the quadratic model of the KL divergence equals{" "}
                        <InlineMath math="\delta"/>.</li>
                    <li>Compute the true KL divergence on the batch. If all trials fail, keep the old policy. Accepting the last
                        trial anyway is a common bug.</li>
                    <li>The critic is an ordinary regression with Adam. Fit it after the advantages have been used.</li>
                </ol>}
                ko={<ol>
                    <li>Batch를 꽤 크게 모은다. 여기서는 1,024스텝이다. Fisher 행렬과 기울기를 모두 이 batch로 추정한다.</li>
                    <li>예전 가중치에서는 probability ratio가 모두 1이다. 정규화한 advantage를 쓰는 평범한 policy gradient와 같다.</li>
                    <li>여기서는 10번 반복이면 충분하다. 어떤 가중치가 행동에 전혀 영향을 주지 않아도 damping이 있으면 행렬이 양의
                        정부호로 남는다.</li>
                    <li>KL divergence의 이차 근사가 <InlineMath math="\delta"/>와 같아지도록 방향의 길이를 맞춘다.</li>
                    <li>Batch에서 실제 KL divergence를 계산한다. 모든 시도가 실패하면 예전 정책을 그대로 둔다. 마지막 시도를 그냥
                        받아들이는 버그가 흔하다.</li>
                    <li>Critic은 Adam으로 푸는 평범한 회귀다. Advantage를 다 쓴 뒤에 맞춘다.</li>
                </ol>}
            />

            <Proof title={t("Performance difference lemma", "Performance difference lemma의 증명")}>
                <T
                    en={<>
                        <p>Assume <InlineMath math="\gamma < 1"/>, bounded rewards, and the same start distribution for both
                            policies.</p>
                        <p><strong>Step 1.</strong> By definition{" "}
                            <InlineMath math="A^\pi(s_t, a_t) = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t) \mid s_t, a_t]"/>.
                            Sum along a trajectory of the <em>new</em> policy:</p>
                        <BlockMath math="\mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t A^\pi(s_t, a_t)\Big] = \mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t \big(r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)\big)\Big]"/>
                        <Terms items={[
                            ["\\mathbb{E}_{\\tilde\\pi}", "average over trajectories of the new policy"],
                            ["A^\\pi, V^\\pi", "advantage and value of the old policy"],
                            ["r_t, \\gamma", "reward and discount factor"],
                        ]}/>
                        <p><strong>Step 2.</strong> The values telescope, and only the first remains, because{" "}
                            <InlineMath math="\gamma^t V^\pi(s_t) \to 0"/>:</p>
                        <BlockMath math="= \mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t r_t\Big] - \mathbb{E}\big[V^\pi(s_0)\big] = J(\tilde\pi) - J(\pi)"/>
                        <Terms items={[
                            ["J", "expected return of a policy"],
                            ["V^\\pi(s_0)", "value of the first state, whose mean is the return of the old policy"],
                            ["r_t, \\gamma", "reward and discount factor"],
                            ["\\tilde\\pi, \\pi", "new and old policy"],
                        ]}/>
                        <p><strong>Step 3.</strong> Group the left-hand side by state. The weight of state{" "}
                            <InlineMath math="s"/> is <InlineMath math="\sum_t \gamma^t \Pr(s_t = s) = d^{\tilde\pi}(s) / (1 - \gamma)"/>,
                            which gives the lemma. <InlineMath math="\blacksquare"/></p>
                    </>}
                    ko={<>
                        <p><InlineMath math="\gamma < 1"/>이고 보상이 유계이며 두 정책의 출발 분포가 같다고 가정한다.</p>
                        <p><strong>1단계.</strong> 정의에 따라{" "}
                            <InlineMath math="A^\pi(s_t, a_t) = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t) \mid s_t, a_t]"/>이다.
                            이것을 <em>새</em> 정책의 trajectory를 따라 더한다.</p>
                        <BlockMath math="\mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t A^\pi(s_t, a_t)\Big] = \mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t \big(r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)\big)\Big]"/>
                        <Terms items={[
                            ["\\mathbb{E}_{\\tilde\\pi}", "새 정책의 trajectory에 대한 평균"],
                            ["A^\\pi, V^\\pi", "예전 정책의 advantage와 value"],
                            ["r_t, \\gamma", "보상과 discount factor"],
                        ]}/>
                        <p><strong>2단계.</strong> Value가 차례로 지워진다. <InlineMath math="\gamma^t V^\pi(s_t) \to 0"/>이므로 첫 항만
                            남는다.</p>
                        <BlockMath math="= \mathbb{E}_{\tilde\pi}\Big[\sum_{t=0}^{\infty} \gamma^t r_t\Big] - \mathbb{E}\big[V^\pi(s_0)\big] = J(\tilde\pi) - J(\pi)"/>
                        <Terms items={[
                            ["J", "정책의 기대 return"],
                            ["V^\\pi(s_0)", "첫 상태의 value. 평균을 내면 예전 정책의 return이다"],
                            ["r_t, \\gamma", "보상과 discount factor"],
                            ["\\tilde\\pi, \\pi", "새 정책과 예전 정책"],
                        ]}/>
                        <p><strong>3단계.</strong> 좌변을 상태별로 묶는다. 상태 <InlineMath math="s"/>의 가중치가{" "}
                            <InlineMath math="\sum_t \gamma^t \Pr(s_t = s) = d^{\tilde\pi}(s) / (1 - \gamma)"/>이므로 lemma를 얻는다.{" "}
                            <InlineMath math="\blacksquare"/></p>
                    </>}
                />
            </Proof>
            <Proof title={t("The lower bound and monotonic improvement", "하한과 monotonic improvement")}>
                <T
                    en={<>
                        <p>
                            Assume finite state and action sets. Let{" "}
                            <InlineMath math="\alpha = \max_s D_{\mathrm{TV}}(\pi(\cdot \mid s), \tilde\pi(\cdot \mid s))"/>, where{" "}
                            <InlineMath math="D_{\mathrm{TV}}"/> is half the sum of absolute differences, and{" "}
                            <InlineMath math="\bar A(s) = \sum_a \tilde\pi(a \mid s) A^\pi(s, a)"/>.
                        </p>
                        <p><strong>Step 1.</strong> The lemma and the definition of <InlineMath math="L_\pi"/> differ only in the
                            state distribution:</p>
                        <BlockMath math="J(\tilde\pi) - L_\pi(\tilde\pi) = \frac{1}{1 - \gamma} \sum_s \big(d^{\tilde\pi}(s) - d^\pi(s)\big)\, \bar A(s)"/>
                        <Terms items={[
                            ["J, L_\\pi", "true return and surrogate objective"],
                            ["d^{\\tilde\\pi}, d^\\pi", "state distributions of the new and the old policy"],
                            ["\\bar A(s)", "mean advantage of the new policy's actions in s"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p><strong>Step 2.</strong> The old policy has mean advantage 0 in every state, hence</p>
                        <BlockMath math="|\bar A(s)| = \Big|\sum_a \big(\tilde\pi(a \mid s) - \pi(a \mid s)\big) A^\pi(s, a)\Big| \le 2 \alpha \epsilon"/>
                        <Terms items={[
                            ["\\tilde\\pi, \\pi", "new and old policy"],
                            ["A^\\pi", "advantage function of the old policy"],
                            ["\\alpha", "largest total variation distance between the policies"],
                            ["\\epsilon", "largest absolute advantage"],
                        ]}/>
                        <p><strong>Step 3.</strong> The state distribution satisfies{" "}
                            <InlineMath math="d^\pi = (1 - \gamma)\rho_0 + \gamma P_\pi^\top d^\pi"/>. Subtract the two versions, write{" "}
                            <InlineMath math="\Delta = d^{\tilde\pi} - d^\pi"/>, and use that transition matrices do not increase
                            the 1-norm:</p>
                        <BlockMath math="\begin{gathered} \Delta = \gamma P_{\tilde\pi}^\top \Delta + \gamma (P_{\tilde\pi} - P_\pi)^\top d^\pi \\[4pt] \lVert \Delta \rVert_1 \le \gamma \lVert \Delta \rVert_1 + 2 \gamma \alpha \;\Rightarrow\; \lVert \Delta \rVert_1 \le \frac{2 \gamma \alpha}{1 - \gamma} \end{gathered}"/>
                        <Terms items={[
                            ["\\Delta", "difference of the state distributions"],
                            ["P_\\pi", "state transition matrix under a policy"],
                            ["\\lVert \\cdot \\rVert_1", "sum of absolute values"],
                            ["\\alpha, \\gamma", "distance between the policies, discount factor"],
                            ["d^\\pi", "state distribution of the old policy"],
                        ]}/>
                        <p><strong>Step 4.</strong> Combine the steps, then use Pinsker's inequality,{" "}
                            <InlineMath math="D_{\mathrm{TV}}^2 \le \tfrac12 D_{\mathrm{KL}} \le D_{\mathrm{KL}}"/>:</p>
                        <BlockMath math="|J(\tilde\pi) - L_\pi(\tilde\pi)| \le \frac{1}{1-\gamma} \cdot \frac{2\gamma\alpha}{1-\gamma} \cdot 2\alpha\epsilon = \frac{4 \epsilon\gamma}{(1-\gamma)^2}\, \alpha^2 \le C \max_s D_{\mathrm{KL}}"/>
                        <Terms items={[
                            ["J, L_\\pi", "true return and surrogate objective"],
                            ["\\alpha, \\epsilon", "distance between the policies, largest absolute advantage"],
                            ["C", "the coefficient in the main text"],
                            ["D_{\\mathrm{KL}}", "KL divergence of the new policy from the old one in a state"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p><strong>Step 5.</strong> Let <InlineMath math="M_i(\pi)"/> be the lower bound built at{" "}
                            <InlineMath math="\pi_i"/>, and let <InlineMath math="\pi_{i+1}"/> maximize it. Then</p>
                        <BlockMath math="J(\pi_{i+1}) \ge M_i(\pi_{i+1}) \ge M_i(\pi_i) = J(\pi_i)"/>
                        <Terms items={[
                            ["\\pi_i, \\pi_{i+1}", "policies of two successive iterations"],
                            ["M_i(\\pi)", "surrogate minus C times the maximum KL divergence, built at iteration i"],
                            ["J", "expected return"],
                        ]}/>
                        <p>
                            The last equality holds because the KL divergence of a policy from itself is 0. With estimated
                            advantages, a mean KL constraint, or a hand-picked radius, step 5 no longer applies.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            상태와 행동의 집합이 유한하다고 가정한다.{" "}
                            <InlineMath math="\alpha = \max_s D_{\mathrm{TV}}(\pi(\cdot \mid s), \tilde\pi(\cdot \mid s))"/>라 하자.{" "}
                            <InlineMath math="D_{\mathrm{TV}}"/>는 차이의 절댓값을 모두 더한 값의 절반이다. 그리고{" "}
                            <InlineMath math="\bar A(s) = \sum_a \tilde\pi(a \mid s) A^\pi(s, a)"/>로 쓴다.
                        </p>
                        <p><strong>1단계.</strong> Lemma와 <InlineMath math="L_\pi"/>의 정의는 상태 분포만 다르다.</p>
                        <BlockMath math="J(\tilde\pi) - L_\pi(\tilde\pi) = \frac{1}{1 - \gamma} \sum_s \big(d^{\tilde\pi}(s) - d^\pi(s)\big)\, \bar A(s)"/>
                        <Terms items={[
                            ["J, L_\\pi", "실제 return과 surrogate objective"],
                            ["d^{\\tilde\\pi}, d^\\pi", "새 정책과 예전 정책의 상태 분포"],
                            ["\\bar A(s)", "s에서 새 정책이 하는 행동의 평균 advantage"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p><strong>2단계.</strong> 예전 정책의 평균 advantage는 모든 상태에서 0이다. 따라서 다음이 성립한다.</p>
                        <BlockMath math="|\bar A(s)| = \Big|\sum_a \big(\tilde\pi(a \mid s) - \pi(a \mid s)\big) A^\pi(s, a)\Big| \le 2 \alpha \epsilon"/>
                        <Terms items={[
                            ["\\tilde\\pi, \\pi", "새 정책과 예전 정책"],
                            ["A^\\pi", "예전 정책의 advantage 함수"],
                            ["\\alpha", "두 정책의 total variation 거리의 최댓값"],
                            ["\\epsilon", "advantage의 최대 절댓값"],
                        ]}/>
                        <p><strong>3단계.</strong> 상태 분포는{" "}
                            <InlineMath math="d^\pi = (1 - \gamma)\rho_0 + \gamma P_\pi^\top d^\pi"/>를 만족한다. 두 정책의 식을 빼고{" "}
                            <InlineMath math="\Delta = d^{\tilde\pi} - d^\pi"/>로 쓴다. Transition matrix는 1-norm을 키우지 않으므로 다음을
                            얻는다.</p>
                        <BlockMath math="\begin{gathered} \Delta = \gamma P_{\tilde\pi}^\top \Delta + \gamma (P_{\tilde\pi} - P_\pi)^\top d^\pi \\[4pt] \lVert \Delta \rVert_1 \le \gamma \lVert \Delta \rVert_1 + 2 \gamma \alpha \;\Rightarrow\; \lVert \Delta \rVert_1 \le \frac{2 \gamma \alpha}{1 - \gamma} \end{gathered}"/>
                        <Terms items={[
                            ["\\Delta", "두 상태 분포의 차이"],
                            ["P_\\pi", "정책을 따를 때의 상태 transition matrix"],
                            ["\\lVert \\cdot \\rVert_1", "절댓값의 합"],
                            ["\\alpha, \\gamma", "두 정책의 거리, discount factor"],
                            ["d^\\pi", "예전 정책의 상태 분포"],
                        ]}/>
                        <p><strong>4단계.</strong> 앞의 결과를 합치고 Pinsker 부등식{" "}
                            <InlineMath math="D_{\mathrm{TV}}^2 \le \tfrac12 D_{\mathrm{KL}} \le D_{\mathrm{KL}}"/>을 쓴다.</p>
                        <BlockMath math="|J(\tilde\pi) - L_\pi(\tilde\pi)| \le \frac{1}{1-\gamma} \cdot \frac{2\gamma\alpha}{1-\gamma} \cdot 2\alpha\epsilon = \frac{4 \epsilon\gamma}{(1-\gamma)^2}\, \alpha^2 \le C \max_s D_{\mathrm{KL}}"/>
                        <Terms items={[
                            ["J, L_\\pi", "실제 return과 surrogate objective"],
                            ["\\alpha, \\epsilon", "두 정책의 거리, advantage의 최대 절댓값"],
                            ["C", "본문에 나온 계수"],
                            ["D_{\\mathrm{KL}}", "한 상태에서 예전 정책과 새 정책 사이의 KL divergence"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p><strong>5단계.</strong> <InlineMath math="\pi_i"/>에서 만든 하한을 <InlineMath math="M_i(\pi)"/>라 하고,{" "}
                            <InlineMath math="\pi_{i+1}"/>이 이를 최대화한다고 하자. 그러면 다음이 성립한다.</p>
                        <BlockMath math="J(\pi_{i+1}) \ge M_i(\pi_{i+1}) \ge M_i(\pi_i) = J(\pi_i)"/>
                        <Terms items={[
                            ["\\pi_i, \\pi_{i+1}", "이어지는 두 반복의 정책"],
                            ["M_i(\\pi)", "i번째 반복에서 만든 하한. Surrogate objective에서 최대 KL divergence의 C배를 뺀 값이다"],
                            ["J", "기대 return"],
                        ]}/>
                        <p>
                            마지막 등호는 자기 자신과의 KL divergence가 0이어서 성립한다. Advantage를 추정값으로 바꾸거나, 평균 KL로
                            제약하거나, 반지름을 손으로 정하면 5단계는 더 이상 성립하지 않는다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Each point is one update with 1,024 steps. The right chart shows the KL divergence of the accepted step. With
                        the default radius of 0.01 all five seeds we tried reached a return near 200 after about 15,000 steps and
                        stayed there.
                    </p>
                    <p>
                        Set <code>max_kl</code> to 0.001 and the same level takes roughly 25,000 to 30,000 steps. At 0.1 the first
                        updates gain more, but most seeds took longer to settle at 200. Turn <code>line_search</code> off at
                        0.1 to see the limit broken: the quadratic model underestimates long steps, the KL divergence reaches 0.2 and
                        more, and one of the seeds fell back below 100. With <code>natural</code> off, the ordinary gradient is
                        scaled to the same radius. It has the same budget and points in a worse direction, and it needed about twice
                        as many steps to get above 180.
                    </p>
                </>}
                ko={<>
                    <p>
                        점 하나가 1,024스텝을 모아 갱신한 결과다. 오른쪽 그래프는 받아들인 step의 KL divergence다. 기본 반지름 0.01에서는
                        seed 다섯 개 모두 약 15,000스텝 뒤에 return이 200 근처까지 올랐고 그대로 유지됐다.
                    </p>
                    <p>
                        <code>max_kl</code>을 0.001로 줄이면 같은 수준에 이르는 데 대략 25,000~30,000스텝이 걸린다. 0.1로 키우면 처음에는 더
                        빨리 오르지만, 대부분의 seed에서 200에 안착하기까지는 더 오래 걸렸다. 0.1에서 <code>line_search</code>를 끄면 제한이
                        깨진다. 이차 근사가 긴 step의 KL divergence를 실제보다 작게 보기 때문이다. KL divergence가 0.2를 넘기도 하고, 한
                        seed에서는 return이 100 아래로 떨어졌다. <code>natural</code>을 끄면 평범한 기울기를 같은 반지름에 맞춰 쓴다.
                        움직일 수 있는 양은 같은데 방향이 나빠서, 180을 넘기까지 스텝이 두 배쯤 더 필요했다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="trpo"
                label={t("TRPO on cart-pole", "cart-pole을 배우는 TRPO")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "max_kl", values: [0.001, 0.01, 0.1]},
                    {name: "line_search", values: [true, false]},
                    {name: "natural", values: [true, false]},
                ]}
                charts={[
                    {
                        title: {en: "Return of finished episodes", ko: "끝난 episode의 return"}, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Mean KL divergence of the update", ko: "갱신의 평균 KL divergence"},
                        series: [{metric: "kl", label: {en: "KL divergence", ko: "KL divergence"}}],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    Only discrete actions are implemented. A Gaussian policy needs a different <InlineMath math="M_s"/> and an extra
                    block for the standard deviations. The original paper estimates action values from sampled returns. Here GAE with
                    a learned critic is used, as in the later work by the same group.
                </p>}
                ko={<p>
                    이산 행동만 구현했다. Gaussian 정책을 쓰려면 <InlineMath math="M_s"/>를 바꾸고 표준편차에 대한 블록을 더해야 한다. 원
                    논문은 sampled return으로 action value를 추정한다. 여기서는 같은 연구진의 후속 연구처럼 critic을 학습해 GAE를 쓴다.
                </p>}
            />
            <Source section="policy_gradient" slug="trpo" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    J. Schulman, S. Levine, P. Moritz, M. I. Jordan, P. Abbeel,{" "}
                    <a href="https://arxiv.org/abs/1502.05477" target="_blank" rel="noopener noreferrer">
                        <em>Trust Region Policy Optimization</em></a>, ICML 2015.
                </li>
                <li>
                    S. Kakade, J. Langford,{" "}
                    <a href="https://mlanthology.org/icml/2002/kakade2002icml-approximately/" target="_blank" rel="noopener noreferrer">
                        <em>Approximately Optimal Approximate Reinforcement Learning</em></a>, ICML 2002.
                </li>
                <li>
                    S. Kakade,{" "}
                    <a href="https://proceedings.neurips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html" target="_blank" rel="noopener noreferrer">
                        <em>A Natural Policy Gradient</em></a>, NIPS 2001.
                </li>
                <li>
                    J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel,{" "}
                    <a href="https://arxiv.org/abs/1506.02438" target="_blank" rel="noopener noreferrer">
                        <em>High-Dimensional Continuous Control Using Generalized Advantage Estimation</em></a>, ICLR 2016.
                </li>
            </ul>
        </>
    )
}

export default TrpoPage
