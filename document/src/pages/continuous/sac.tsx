import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {NavFanScene, SwingUpScene} from "../../components/lab/scenes_continuous";
import python from "../../../../python/rl/continuous/sac.py?raw";
import typescript from "../../libs/rl/algorithms/continuous/sac.ts?raw";

const PSEUDOCODE = `phi, w1, w2 = random weights;  w1', w2' = copies;  D = empty replay buffer
for each environment step:
    a ~ pi(. | s; phi)                                                       # 1
    store (s, a, r, s', terminated) in D
    sample a random minibatch from D
    a' ~ pi(. | s'; phi)                                                     # 2
    v  = min(Q(s', a'; w1'), Q(s', a'; w2')) - alpha * log pi(a' | s'; phi)
    y  = r + gamma * (1 - terminated) * v                                    # 3
    one Adam step on w1 and on w2 for the mean of (Q(s, a) - y)^2
    b  = tanh(m + sigma * eps),  (m, sigma) = net(s; phi),  eps ~ normal     # 4
    one Adam step on phi for the mean of
        alpha * log pi(b | s; phi) - min(Q(s, b; w1), Q(s, b; w2))           # 5
    one Adam step on log(alpha) for alpha * (entropy - target entropy)       # 6
    w1', w2' = tau * trained + (1 - tau) * target`

const SacPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Soft Actor-Critic (Haarnoja et al., 2018) uses a replay buffer and two critics like TD3, but its policy is
                    random. It maximizes the return and the entropy of its own actions together, so exploration is part of the
                    objective and needs no external noise. A coefficient sets the balance between the two, and the algorithm adjusts
                    that coefficient by itself. The demo runs it on the pendulum and on a small robot navigation task.
                </p>}
                ko={<p>
                    Soft Actor-Critic(SAC, Haarnoja et al., 2018)는 TD3처럼 replay buffer와 critic 두 개를 쓰지만 정책이 stochastic하다.
                    Return과 함께 자기 행동의 entropy도 최대화한다. Exploration이 objective에 들어 있으므로 바깥에서 noise를 더할 필요가 없다. 둘
                    사이의 균형은 계수 하나가 정하고, 이 계수는 알고리즘이 스스로 조절한다. 데모에서는 진자 세우기와 작은 로봇 navigation 과제를
                    배운다.
                </p>}
            />

            <h2>{t("The Maximum-Entropy Objective", "Maximum entropy objective")}</h2>
            <T
                en={<>
                    <p>
                        The entropy of the action distribution is added to the reward at every step:
                    </p>
                    <BlockMath math="\begin{gathered} J(\pi) = \mathbb{E}_\pi\Big[\sum_{t=0}^{\infty} \gamma^t \big(r(s_t, a_t) + \alpha\, \mathcal{H}(\pi(\cdot \mid s_t))\big)\Big] \\[4pt] \mathcal{H}(\pi(\cdot \mid s)) = -\,\mathbb{E}_{a \sim \pi}\big[\log \pi(a \mid s)\big] \end{gathered}"/>
                    <Terms items={[
                        ["J(\\pi)", "objective of the policy"],
                        ["\\pi(a \\mid s)", "probability density of action a in state s"],
                        ["\\mathcal{H}", <><strong>new term</strong>: entropy of the action distribution in one state</>],
                        ["\\alpha", <><strong>new term</strong>: temperature, the price of entropy in units of reward</>],
                        ["r(s_t, a_t), \\gamma", "reward and discount factor"],
                    ]}/>
                    <p>
                        For <InlineMath math="\alpha \to 0"/> this is the ordinary objective. For a large{" "}
                        <InlineMath math="\alpha"/> the policy approaches a uniform one. In between, it stays random where the choice
                        matters little and becomes precise where a mistake is expensive. If two routes around an obstacle are
                        equally good, the objective rewards keeping both. The Gaussian policy used below has one peak and can
                        represent this only in part.
                    </p>
                </>}
                ko={<>
                    <p>
                        매 스텝의 보상에 행동 분포의 entropy를 더한다.
                    </p>
                    <BlockMath math="\begin{gathered} J(\pi) = \mathbb{E}_\pi\Big[\sum_{t=0}^{\infty} \gamma^t \big(r(s_t, a_t) + \alpha\, \mathcal{H}(\pi(\cdot \mid s_t))\big)\Big] \\[4pt] \mathcal{H}(\pi(\cdot \mid s)) = -\,\mathbb{E}_{a \sim \pi}\big[\log \pi(a \mid s)\big] \end{gathered}"/>
                    <Terms items={[
                        ["J(\\pi)", "정책의 objective"],
                        ["\\pi(a \\mid s)", "상태 s에서 행동 a의 확률밀도"],
                        ["\\mathcal{H}", <><strong>새로 추가된 항</strong>. 한 상태에서 행동 분포가 갖는 entropy</>],
                        ["\\alpha", <><strong>새로 추가된 항</strong>. temperature. Entropy의 값어치를 보상 단위로 매긴다</>],
                        ["r(s_t, a_t), \\gamma", "보상과 discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="\alpha \to 0"/>이면 보통의 objective가 되고, <InlineMath math="\alpha"/>가 크면 정책이
                        균등분포에 가까워진다. 그 사이에서는 무엇을 골라도 비슷한 상태에서는 무작위로 행동하고, 실수의 대가가 큰 상태에서는
                        정확하게 행동한다. 장애물을 돌아가는 두 길이 똑같이 좋다면 이 objective는 둘 다 남겨 두는 쪽을 선호한다. 다만 아래에서
                        쓰는 Gaussian 정책은 unimodal이라서 이를 일부만 표현할 수 있다.
                    </p>
                </>}
            />

            <h2>{t("The Soft Bellman Equation", "Soft Bellman equation")}</h2>
            <T
                en={<>
                    <p>
                        Treating the entropy as a reward changes the definition of the state value. The soft Q value counts the
                        entropy of all later steps but not of the current one, whose action is already given:
                    </p>
                    <BlockMath math="\begin{gathered} Q^\pi(s, a) = r(s, a) + \gamma\, \mathbb{E}_{s'}\big[V^\pi(s')\big] \\[4pt] V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \alpha \log \pi(a \mid s)\big] \end{gathered}"/>
                    <Terms items={[
                        ["Q^\\pi(s, a)", "soft action value of the policy"],
                        ["V^\\pi(s)", "soft state value, including the entropy in s"],
                        ["-\\alpha \\log \\pi(a \\mid s)", <><strong>new term</strong>: entropy bonus of one sampled action</>],
                        ["s'", "next state, drawn from the dynamics"],
                        ["r, \\gamma", "reward and discount factor"],
                    ]}/>
                    <p>
                        The right-hand side defines an operator on Q functions. It is the ordinary Bellman operator of a problem with
                        reward <InlineMath math="r(s,a) + \gamma \alpha\, \mathbb{E}_{s'}[\mathcal{H}(\pi(\cdot \mid s'))]"/>. If the
                        rewards and the entropies are bounded, it is a <InlineMath math="\gamma"/>-contraction and repeated
                        application converges to <InlineMath math="Q^\pi"/>. The code clips the standard deviation of the policy,
                        which keeps the entropy bounded.
                    </p>
                </>}
                ko={<>
                    <p>
                        Entropy를 보상으로 치면 state value의 정의가 달라진다. Soft Q 값에는 다음 스텝 이후의 entropy가 모두 들어가고, 현재
                        스텝의 entropy는 들어가지 않는다. 지금 할 행동은 이미 주어졌기 때문이다.
                    </p>
                    <BlockMath math="\begin{gathered} Q^\pi(s, a) = r(s, a) + \gamma\, \mathbb{E}_{s'}\big[V^\pi(s')\big] \\[4pt] V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \alpha \log \pi(a \mid s)\big] \end{gathered}"/>
                    <Terms items={[
                        ["Q^\\pi(s, a)", "정책의 soft action value"],
                        ["V^\\pi(s)", "soft state value. s에서의 entropy를 포함한다"],
                        ["-\\alpha \\log \\pi(a \\mid s)", <><strong>새로 추가된 항</strong>. 뽑은 행동 하나가 받는 entropy bonus</>],
                        ["s'", "환경의 dynamics에 따라 정해지는 다음 상태"],
                        ["r, \\gamma", "보상과 discount factor"],
                    ]}/>
                    <p>
                        우변은 Q 함수에 작용하는 operator다. 보상이{" "}
                        <InlineMath math="r(s,a) + \gamma \alpha\, \mathbb{E}_{s'}[\mathcal{H}(\pi(\cdot \mid s'))]"/>인 문제의 평범한 Bellman
                        operator와 같다. 보상과 entropy가 유계이면 이 operator는 <InlineMath math="\gamma"/>-contraction이고, 되풀이해 적용하면{" "}
                        <InlineMath math="Q^\pi"/>로 수렴한다. 코드에서는 정책의 표준편차를 일정 범위로 제한하므로 entropy가 유계다.
                    </p>
                </>}
            />

            <h2>{t("Soft Policy Improvement", "Soft policy improvement")}</h2>
            <T
                en={<>
                    <p>
                        For a fixed Q function, the distribution that maximizes{" "}
                        <InlineMath math="\mathbb{E}_{a \sim \pi}[Q(s,a) - \alpha \log \pi(a \mid s)]"/> is proportional to{" "}
                        <InlineMath math="\exp(Q(s, a) / \alpha)"/>. A neural network cannot represent it exactly. SAC takes the
                        closest member of its policy family:
                    </p>
                    <BlockMath math="\pi_{\text{new}}(\cdot \mid s) = \operatorname*{arg\,min}_{\pi' \in \Pi}\; D_{\mathrm{KL}}\!\left(\pi'(\cdot \mid s)\,\Big\|\, \frac{\exp\big(Q^{\pi_{\text{old}}}(s, \cdot) / \alpha\big)}{Z(s)}\right)"/>
                    <Terms items={[
                        ["\\pi_{\\text{new}}, \\pi_{\\text{old}}", "policy after and before the improvement step"],
                        ["\\Pi", "set of policies the network can represent"],
                        ["D_{\\mathrm{KL}}", "Kullback-Leibler divergence"],
                        ["Z(s)", "normalizing constant, which does not depend on the policy"],
                        ["Q^{\\pi_{\\text{old}}}", "soft action value of the old policy"],
                        ["\\alpha", "temperature"],
                    ]}/>
                    <p>
                        Written out, the divergence is <InlineMath math="1/\alpha"/> times the expectation of{" "}
                        <InlineMath math="\alpha \log \pi'(a \mid s) - Q(s, a)"/> plus <InlineMath math="\log Z(s)"/>. The unknown{" "}
                        <InlineMath math="Z(s)"/> drops out of the gradient, and what remains is the loss of the actor.
                    </p>
                </>}
                ko={<>
                    <p>
                        Q 함수를 고정했을 때 <InlineMath math="\mathbb{E}_{a \sim \pi}[Q(s,a) - \alpha \log \pi(a \mid s)]"/>를 최대로 하는
                        분포는 <InlineMath math="\exp(Q(s, a) / \alpha)"/>에 비례한다. 신경망으로는 이 분포를 정확히 나타낼 수 없으므로,
                        SAC는 표현할 수 있는 정책 가운데 가장 가까운 것을 고른다.
                    </p>
                    <BlockMath math="\pi_{\text{new}}(\cdot \mid s) = \operatorname*{arg\,min}_{\pi' \in \Pi}\; D_{\mathrm{KL}}\!\left(\pi'(\cdot \mid s)\,\Big\|\, \frac{\exp\big(Q^{\pi_{\text{old}}}(s, \cdot) / \alpha\big)}{Z(s)}\right)"/>
                    <Terms items={[
                        ["\\pi_{\\text{new}}, \\pi_{\\text{old}}", "개선한 뒤의 정책과 개선하기 전의 정책"],
                        ["\\Pi", "신경망이 표현할 수 있는 정책의 집합"],
                        ["D_{\\mathrm{KL}}", "Kullback-Leibler divergence"],
                        ["Z(s)", "normalizing constant. 정책과 무관하다"],
                        ["Q^{\\pi_{\\text{old}}}", "이전 정책의 soft action value"],
                        ["\\alpha", "temperature"],
                    ]}/>
                    <p>
                        이 divergence를 풀어 쓰면 <InlineMath math="\alpha \log \pi'(a \mid s) - Q(s, a)"/>의 기댓값을{" "}
                        <InlineMath math="\alpha"/>로 나누고 <InlineMath math="\log Z(s)"/>를 더한 것이 된다.{" "}
                        <InlineMath math="Z(s)"/>는 알 수 없지만 기울기에서 사라지므로, 나머지를 actor의 손실로 쓴다.
                    </p>
                </>}
            />
            <Proof title={t("The new policy is at least as good", "새 정책이 이전 정책보다 나쁘지 않다는 증명")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> Rewards and entropies are bounded, <InlineMath math="\gamma < 1"/>, the
                            exact <InlineMath math="Q^{\pi_{\text{old}}}"/> is known, the minimization is exact in every state, and{" "}
                            <InlineMath math="\pi_{\text{old}} \in \Pi"/>. The temperature is fixed.
                        </p>
                        <p>
                            <strong>Step 1.</strong> The old policy is a candidate in the minimization, so the new one has a smaller
                            or equal divergence. Multiply by <InlineMath math="\alpha"/> and cancel{" "}
                            <InlineMath math="\log Z(s)"/>:
                        </p>
                        <BlockMath math="\begin{gathered} \mathbb{E}_{a \sim \pi_{\text{new}}}\big[Q^{\pi_{\text{old}}}(s, a) - \alpha \log \pi_{\text{new}}(a \mid s)\big] \\[2pt] \ge\; \mathbb{E}_{a \sim \pi_{\text{old}}}\big[Q^{\pi_{\text{old}}}(s, a) - \alpha \log \pi_{\text{old}}(a \mid s)\big] = V^{\pi_{\text{old}}}(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\pi_{\\text{new}}, \\pi_{\\text{old}}", "policies after and before the step"],
                            ["Q^{\\pi_{\\text{old}}}, V^{\\pi_{\\text{old}}}", "soft values of the old policy"],
                            ["\\alpha", "temperature"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Insert this into the soft Bellman equation of the old policy at the next state,
                            and use the inequality again at each later state:
                        </p>
                        <BlockMath math="\begin{gathered} Q^{\pi_{\text{old}}}(s, a) = r + \gamma\, \mathbb{E}_{s'}\big[V^{\pi_{\text{old}}}(s')\big] \\[2pt] \le r + \gamma\, \mathbb{E}_{s'}\, \mathbb{E}_{a' \sim \pi_{\text{new}}}\big[Q^{\pi_{\text{old}}}(s', a') - \alpha \log \pi_{\text{new}}(a' \mid s')\big] \\[2pt] \le \cdots \le Q^{\pi_{\text{new}}}(s, a) \end{gathered}"/>
                        <Terms items={[
                            ["s', a'", "next state, and next action drawn from the new policy"],
                            ["r, \\gamma", "reward and discount factor"],
                            ["Q^{\\pi_{\\text{new}}}", "soft value of the new policy, the limit of applying its Bellman operator"],
                        ]}/>
                        <p>
                            <strong>Conclusion.</strong> <InlineMath math="Q^{\pi_{\text{new}}} \ge Q^{\pi_{\text{old}}}"/> for every
                            state and action. The implementation takes one gradient step with an approximate critic on sampled states,
                            so the assumptions fail and a single update can make the policy worse.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> 보상과 entropy가 유계이고 <InlineMath math="\gamma < 1"/>이다. 정확한{" "}
                            <InlineMath math="Q^{\pi_{\text{old}}}"/>를 알고, 모든 상태에서 최소화를 정확하게 푼다.{" "}
                            <InlineMath math="\pi_{\text{old}} \in \Pi"/>이고 temperature는 고정되어 있다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 이전 정책도 최소화의 후보이므로 새 정책의 divergence는 그보다 크지 않다. 양변에{" "}
                            <InlineMath math="\alpha"/>를 곱하고 <InlineMath math="\log Z(s)"/>를 지운다.
                        </p>
                        <BlockMath math="\begin{gathered} \mathbb{E}_{a \sim \pi_{\text{new}}}\big[Q^{\pi_{\text{old}}}(s, a) - \alpha \log \pi_{\text{new}}(a \mid s)\big] \\[2pt] \ge\; \mathbb{E}_{a \sim \pi_{\text{old}}}\big[Q^{\pi_{\text{old}}}(s, a) - \alpha \log \pi_{\text{old}}(a \mid s)\big] = V^{\pi_{\text{old}}}(s) \end{gathered}"/>
                        <Terms items={[
                            ["\\pi_{\\text{new}}, \\pi_{\\text{old}}", "개선한 뒤와 개선하기 전의 정책"],
                            ["Q^{\\pi_{\\text{old}}}, V^{\\pi_{\\text{old}}}", "이전 정책의 soft value"],
                            ["\\alpha", "temperature"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 이전 정책의 soft Bellman equation에서 다음 상태의 value에 이 부등식을 넣는다. 그 뒤의
                            상태에도 같은 부등식을 되풀이해 쓴다.
                        </p>
                        <BlockMath math="\begin{gathered} Q^{\pi_{\text{old}}}(s, a) = r + \gamma\, \mathbb{E}_{s'}\big[V^{\pi_{\text{old}}}(s')\big] \\[2pt] \le r + \gamma\, \mathbb{E}_{s'}\, \mathbb{E}_{a' \sim \pi_{\text{new}}}\big[Q^{\pi_{\text{old}}}(s', a') - \alpha \log \pi_{\text{new}}(a' \mid s')\big] \\[2pt] \le \cdots \le Q^{\pi_{\text{new}}}(s, a) \end{gathered}"/>
                        <Terms items={[
                            ["s', a'", "다음 상태와, 새 정책에서 뽑은 다음 행동"],
                            ["r, \\gamma", "보상과 discount factor"],
                            ["Q^{\\pi_{\\text{new}}}", "새 정책의 soft value. 새 정책의 Bellman operator를 되풀이해 적용한 극한이다"],
                        ]}/>
                        <p>
                            <strong>결론.</strong> 모든 상태와 행동에서{" "}
                            <InlineMath math="Q^{\pi_{\text{new}}} \ge Q^{\pi_{\text{old}}}"/>이다. 실제 구현은 근사한 critic으로, 뽑은
                            상태에 대해서만 기울기를 한 번 따라간다. 가정이 깨지므로 갱신 한 번이 정책을 나쁘게 만들 수도 있다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Reparameterized Actions and tanh Squashing", "행동의 reparameterization과 tanh")}</h2>
            <T
                en={<>
                    <p>
                        The actor loss is an expectation over actions drawn from the policy being optimized. Writing the sample as a
                        function of the weights and of independent noise lets the gradient pass through it and into the critic:
                    </p>
                    <BlockMath math="\begin{gathered} u = m_\phi(s) + \sigma_\phi(s) \odot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I), \qquad a = \tanh(u) \\[4pt] L(\phi) = \mathbb{E}_{s \sim D,\, \varepsilon}\big[\alpha \log \pi_\phi(a \mid s) - \min_{i=1,2} Q_{w_i}(s, a)\big] \end{gathered}"/>
                    <Terms items={[
                        ["m_\\phi(s), \\sigma_\\phi(s)", "mean and standard deviation, the two outputs of the actor"],
                        ["\\phi", "weights of the actor"],
                        ["\\varepsilon", <><strong>new term</strong>: noise that does not depend on the weights</>],
                        ["u", "action before squashing, any real vector"],
                        ["a", "action in (-1, 1), applied to each component"],
                        ["\\odot", "product component by component"],
                        ["Q_{w_i}", "the two critics, held fixed in this loss"],
                        ["D", "replay buffer"],
                    ]}/>
                    <p>
                        Squashing changes the density. For an invertible map the density is divided by the derivative of the map,
                        and the derivative of <InlineMath math="\tanh"/> is <InlineMath math="1 - \tanh^2"/>:
                    </p>
                    <BlockMath math="\log \pi_\phi(a \mid s) = \log \mathcal{N}\big(u;\, m_\phi(s), \sigma_\phi(s)^2\big) - \sum_{j} \log\big(1 - \tanh^2(u_j)\big)"/>
                    <Terms items={[
                        ["\\mathcal{N}(u; m, \\sigma^2)", "normal density with independent components"],
                        ["u_j", "component j of the action before squashing"],
                        ["1 - \\tanh^2(u_j)", <><strong>new term</strong>: derivative of the squashing function</>],
                    ]}/>
                    <p>
                        For large <InlineMath math="|u_j|"/> the last logarithm would be <InlineMath math="\log 0"/> in floating point.
                        The code uses the identical form{" "}
                        <InlineMath math="2(\log 2 - u_j - \operatorname{softplus}(-2u_j))"/>, which stays finite.
                    </p>
                </>}
                ko={<>
                    <p>
                        Actor의 손실은 지금 고치고 있는 정책에서 뽑은 행동에 대한 기댓값이다. Sample을 가중치와 독립적인 noise의 함수로 쓰면
                        기울기가 sample을 지나 critic까지 이어진다.
                    </p>
                    <BlockMath math="\begin{gathered} u = m_\phi(s) + \sigma_\phi(s) \odot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I), \qquad a = \tanh(u) \\[4pt] L(\phi) = \mathbb{E}_{s \sim D,\, \varepsilon}\big[\alpha \log \pi_\phi(a \mid s) - \min_{i=1,2} Q_{w_i}(s, a)\big] \end{gathered}"/>
                    <Terms items={[
                        ["m_\\phi(s), \\sigma_\\phi(s)", "actor의 두 출력인 평균과 표준편차"],
                        ["\\phi", "actor의 가중치"],
                        ["\\varepsilon", <><strong>새로 추가된 항</strong>. 가중치와 무관한 noise</>],
                        ["u", "tanh를 씌우기 전의 행동. 아무 실수 벡터나 될 수 있다"],
                        ["a", "성분마다 tanh를 씌워 (-1, 1)로 만든 행동"],
                        ["\\odot", "성분별 곱"],
                        ["Q_{w_i}", "두 critic. 이 손실에서는 고정한다"],
                        ["D", "replay buffer"],
                    ]}/>
                    <p>
                        tanh를 씌우면 확률밀도가 바뀐다. 역함수가 있는 변환을 거친 밀도는 원래 밀도를 변환의 도함수로 나눈 값이다.{" "}
                        <InlineMath math="\tanh"/>의 도함수는 <InlineMath math="1 - \tanh^2"/>이다.
                    </p>
                    <BlockMath math="\log \pi_\phi(a \mid s) = \log \mathcal{N}\big(u;\, m_\phi(s), \sigma_\phi(s)^2\big) - \sum_{j} \log\big(1 - \tanh^2(u_j)\big)"/>
                    <Terms items={[
                        ["\\mathcal{N}(u; m, \\sigma^2)", "성분이 서로 독립인 정규분포의 밀도"],
                        ["u_j", "tanh를 씌우기 전 행동의 j번째 성분"],
                        ["1 - \\tanh^2(u_j)", <><strong>새로 추가된 항</strong>. tanh의 도함수</>],
                    ]}/>
                    <p>
                        <InlineMath math="|u_j|"/>가 크면 마지막 항이 부동소수점 계산에서 <InlineMath math="\log 0"/>이 된다. 코드는 값이 같으면서
                        항상 유한한 <InlineMath math="2(\log 2 - u_j - \operatorname{softplus}(-2u_j))"/>를 쓴다.
                    </p>
                </>}
            />

            <h2>{t("Automatic Temperature", "Temperature 자동 조절")}</h2>
            <T
                en={<>
                    <p>
                        A good <InlineMath math="\alpha"/> depends on the scale of the rewards, and it should shrink as the policy
                        improves. The second SAC paper therefore fixes the entropy and lets <InlineMath math="\alpha"/> follow. The
                        policy maximizes the return subject to a minimum average entropy at every step:
                    </p>
                    <BlockMath math="\max_{\pi}\; \mathbb{E}_\pi\Big[\sum_{t=0}^{T} r(s_t, a_t)\Big] \quad \text{subject to} \quad \mathbb{E}\big[-\log \pi(a_t \mid s_t)\big] \ge \bar{\mathcal{H}} \;\text{ for all } t"/>
                    <Terms items={[
                        ["\\pi", "policy, possibly different at each step"],
                        ["r(s_t, a_t)", "reward at step t"],
                        ["T", "last step of a finite horizon"],
                        ["\\bar{\\mathcal{H}}", <><strong>new term</strong>: required entropy</>],
                    ]}/>
                    <p>
                        The multiplier of this constraint plays the role of the temperature. Minimizing the dual over it gives a loss
                        with a simple gradient:
                    </p>
                    <BlockMath math="L(\alpha) = \mathbb{E}_{a \sim \pi}\big[-\alpha \log \pi(a \mid s) - \alpha\, \bar{\mathcal{H}}\big] = \alpha\,\big(\mathcal{H}(\pi) - \bar{\mathcal{H}}\big)"/>
                    <Terms items={[
                        ["L(\\alpha)", "loss of the temperature"],
                        ["\\alpha", "temperature, the multiplier of the entropy constraint, never negative"],
                        ["\\mathcal{H}(\\pi)", "current entropy, estimated from the minibatch as the mean of -log π"],
                        ["\\bar{\\mathcal{H}}", "required entropy"],
                    ]}/>
                    <p>
                        If the policy is more random than required, <InlineMath math="\alpha"/> falls. If it is too predictable,{" "}
                        <InlineMath math="\alpha"/> rises. The code optimizes <InlineMath math="\log \alpha"/> so that the temperature
                        stays positive. The usual requirement is −1 nat per action dimension, a heuristic of the paper. A uniform
                        density over a width of <InlineMath math="e^{-1} \approx 0.37"/>, out of the full range of 2, has this
                        entropy.
                    </p>
                </>}
                ko={<>
                    <p>
                        알맞은 <InlineMath math="\alpha"/>는 보상의 크기에 따라 다르고, 정책이 나아질수록 작아져야 한다. 그래서 SAC의 두 번째
                        논문은 entropy를 정해 두고 <InlineMath math="\alpha"/>가 따라오게 한다. 매 스텝의 평균 entropy가 정해진 값 이상이라는
                        조건에서 return을 최대화하는 문제다.
                    </p>
                    <BlockMath math="\max_{\pi}\; \mathbb{E}_\pi\Big[\sum_{t=0}^{T} r(s_t, a_t)\Big] \quad \text{subject to} \quad \mathbb{E}\big[-\log \pi(a_t \mid s_t)\big] \ge \bar{\mathcal{H}} \;\text{ for all } t"/>
                    <Terms items={[
                        ["\\pi", "정책. 스텝마다 달라도 된다"],
                        ["r(s_t, a_t)", "t번째 스텝의 보상"],
                        ["T", "유한한 구간의 마지막 스텝"],
                        ["\\bar{\\mathcal{H}}", <><strong>새로 추가된 항</strong>. 유지해야 하는 entropy</>],
                    ]}/>
                    <p>
                        이 제약의 Lagrange multiplier가 temperature의 역할을 한다. Dual 문제를 multiplier에 대해 최소화하면 기울기가 간단한 손실이
                        나온다.
                    </p>
                    <BlockMath math="L(\alpha) = \mathbb{E}_{a \sim \pi}\big[-\alpha \log \pi(a \mid s) - \alpha\, \bar{\mathcal{H}}\big] = \alpha\,\big(\mathcal{H}(\pi) - \bar{\mathcal{H}}\big)"/>
                    <Terms items={[
                        ["L(\\alpha)", "temperature의 손실"],
                        ["\\alpha", "temperature. Entropy 제약의 multiplier이며 음수가 될 수 없다"],
                        ["\\mathcal{H}(\\pi)", "현재 entropy. Minibatch에서 -log π의 평균으로 추정한다"],
                        ["\\bar{\\mathcal{H}}", "유지해야 하는 entropy"],
                    ]}/>
                    <p>
                        정책이 필요한 것보다 더 무작위이면 <InlineMath math="\alpha"/>가 내려가고, 너무 뻔하게 행동하면 올라간다. 코드는
                        temperature가 양수로 남도록 <InlineMath math="\log \alpha"/>를 최적화한다. 요구하는 값으로는 보통 행동 차원마다
                        −1 nat을 쓴다. 논문이 제안한 경험적인 값이다. 전체 범위 2 가운데 폭이{" "}
                        <InlineMath math="e^{-1} \approx 0.37"/>인 구간에 균등하게 퍼진 분포의 entropy가 이 값이다.
                    </p>
                </>}
            />
            <Proof title={t("Deriving the temperature loss from the constraint", "제약에서 temperature의 손실 유도하기")}>
                <T
                    en={<>
                        <p>
                            <strong>Step 1, the last step.</strong> The state distribution at step <InlineMath math="T"/> is given, so
                            only <InlineMath math="\pi_T"/> is free. The expected reward is linear in <InlineMath math="\pi_T"/> and the
                            entropy is concave, so this is a convex problem. If some policy has more entropy than required, strong
                            duality holds:
                        </p>
                        <BlockMath math="\begin{gathered} \max_{\pi_T:\, \mathcal{H}(\pi_T) \ge \bar{\mathcal{H}}} \mathbb{E}[r(s_T, a_T)] \\[2pt] = \min_{\alpha_T \ge 0}\, \max_{\pi_T}\; \mathbb{E}\big[r(s_T, a_T) - \alpha_T \log \pi_T(a_T \mid s_T)\big] - \alpha_T\, \bar{\mathcal{H}} \end{gathered}"/>
                        <Terms items={[
                            ["\\pi_T", "policy of the last step"],
                            ["\\alpha_T", "multiplier of the entropy constraint at the last step"],
                            ["\\mathcal{H}(\\pi_T)", "entropy averaged over the states at step T"],
                            ["\\bar{\\mathcal{H}}", "required entropy"],
                            ["r(s_T, a_T)", "reward of the last step"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The inner maximization is the maximum-entropy problem with temperature{" "}
                            <InlineMath math="\alpha_T"/>. Call its solution <InlineMath math="\pi_T^*"/>. By the envelope theorem the derivative of the dual with respect to <InlineMath math="\alpha_T"/> is{" "}
                            <InlineMath math="\mathcal{H}(\pi_T^*) - \bar{\mathcal{H}}"/>, because the change of{" "}
                            <InlineMath math="\pi_T^*"/> has no first-order effect at its own maximum. This is the gradient of{" "}
                            <InlineMath math="L(\alpha)"/> with the policy held fixed.
                        </p>
                        <p>
                            <strong>Step 3, earlier steps.</strong> Replace the reward by the soft Q value, which already contains the
                            optimal later policies and multipliers, and repeat the argument for{" "}
                            <InlineMath math="T-1, T-2, \ldots"/> The loss has the same form at every step.
                        </p>
                        <p>
                            <strong>What the implementation changes.</strong> The derivation uses a finite horizon without discount, a
                            separate <InlineMath math="\alpha_t"/> per step, and exact inner maximization. SAC uses one{" "}
                            <InlineMath math="\alpha"/>, a discount, and alternating single gradient steps. The constraint is therefore
                            met on average and approximately. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>1단계, 마지막 스텝.</strong> <InlineMath math="T"/>번째 스텝의 상태 분포는 주어져 있고{" "}
                            <InlineMath math="\pi_T"/>만 고를 수 있다. 보상의 기댓값은 <InlineMath math="\pi_T"/>에 대해 선형이고 entropy는
                            concave이므로 convex 최적화 문제다. 요구보다 entropy가 큰 정책이 하나라도 있으면 strong duality가 성립한다.
                        </p>
                        <BlockMath math="\begin{gathered} \max_{\pi_T:\, \mathcal{H}(\pi_T) \ge \bar{\mathcal{H}}} \mathbb{E}[r(s_T, a_T)] \\[2pt] = \min_{\alpha_T \ge 0}\, \max_{\pi_T}\; \mathbb{E}\big[r(s_T, a_T) - \alpha_T \log \pi_T(a_T \mid s_T)\big] - \alpha_T\, \bar{\mathcal{H}} \end{gathered}"/>
                        <Terms items={[
                            ["\\pi_T", "마지막 스텝의 정책"],
                            ["\\alpha_T", "마지막 스텝의 entropy 제약에 붙는 multiplier"],
                            ["\\mathcal{H}(\\pi_T)", "T번째 스텝의 상태에 대해 평균한 entropy"],
                            ["\\bar{\\mathcal{H}}", "유지해야 하는 entropy"],
                            ["r(s_T, a_T)", "마지막 스텝의 보상"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 안쪽 최대화는 temperature가 <InlineMath math="\alpha_T"/>인 maximum entropy 문제다. 그 해를{" "}
                            <InlineMath math="\pi_T^*"/>라 하자. Dual 함수를 <InlineMath math="\alpha_T"/>로 미분하면 envelope theorem에 따라{" "}
                            <InlineMath math="\mathcal{H}(\pi_T^*) - \bar{\mathcal{H}}"/>가 된다. <InlineMath math="\pi_T^*"/>는 이미
                            최댓값을 주는 정책이므로, 이 정책이 조금 바뀌는 것은 일차 근사에서 영향이 없다. 이 값은 정책을 고정하고{" "}
                            <InlineMath math="L(\alpha)"/>를 미분한 것과 같다.
                        </p>
                        <p>
                            <strong>3단계, 앞선 스텝.</strong> 보상 자리에 soft Q 값을 넣는다. 이 값에는 이후 스텝의 optimal policy와 multiplier가 이미
                            들어 있다. <InlineMath math="T-1, T-2, \ldots"/>에 대해 같은 논증을 되풀이하면 모든 스텝에서 같은 꼴의 손실을
                            얻는다.
                        </p>
                        <p>
                            <strong>구현에서 달라지는 점.</strong> 유도에서는 discount가 없는 유한한 구간을 다루고, 스텝마다{" "}
                            <InlineMath math="\alpha_t"/>를 따로 두며, 안쪽 최대화를 정확히 푼다. SAC는 <InlineMath math="\alpha"/>를 하나만
                            쓰고, discount를 적용하며, 두 최적화를 기울기 한 번씩 번갈아 진행한다. 그래서 제약은 평균적으로, 근사적으로만 지켜진다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Guarantee.</strong> Alternating exact evaluation and exact improvement converges to the best policy
                        in <InlineMath math="\Pi"/> for a finite action set. With networks and sampled gradients there is no such
                        guarantee.</li>
                    <li><strong>A different optimum.</strong> For <InlineMath math="\alpha > 0"/> the best policy of the soft
                        objective is random and earns less reward than the best deterministic one. For deployment the mean action{" "}
                        <InlineMath math="\tanh(m_\phi(s))"/> is common, and the demo evaluates it.</li>
                    <li><strong>Fewer noise settings.</strong> There is no exploration noise and no target actor. The target entropy
                        remains to be chosen.</li>
                    <li><strong>Unimodal policy.</strong> A squashed Gaussian cannot keep two separate good actions.</li>
                    <li><strong>Cost per update</strong>: two critic regressions, and one actor step that passes through both
                        critics. This is the most expensive update of the three methods in this section.</li>
                </ul>}
                ko={<ul>
                    <li><strong>보장.</strong> 행동 집합이 유한할 때, 평가와 개선을 정확하게 번갈아 하면 <InlineMath math="\Pi"/>에서 가장
                        좋은 정책으로 수렴한다. 신경망과 sample로 구한 기울기를 쓰면 이런 보장이 없다.</li>
                    <li><strong>최적해가 다르다.</strong> <InlineMath math="\alpha > 0"/>이면 soft objective의 optimal policy는 stochastic하고, 보상만
                        보면 가장 좋은 deterministic policy보다 적게 얻는다. 실제로 쓸 때는 평균 행동{" "}
                        <InlineMath math="\tanh(m_\phi(s))"/>를 내는 경우가 많다. 데모도 평균 행동으로 평가한다.</li>
                    <li><strong>정할 noise가 적다.</strong> Exploration noise와 target actor가 없다. Target entropy는 여전히 정해야 한다.</li>
                    <li><strong>Unimodal 정책이다.</strong> tanh를 씌운 Gaussian은 서로 떨어진 좋은 행동 두 개를 함께 나타내지 못한다.</li>
                    <li><strong>갱신 한 번의 비용.</strong> Critic 회귀를 두 번 하고, actor를 갱신할 때도 두 critic을 모두 지난다. 이
                        대분류의 세 방법 중 갱신 비용이 가장 크다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Five networks: one actor, two critics, and two target critics. The temperature is one more trainable number.
                </p>}
                ko={<p>
                    신경망은 actor 하나, critic 둘, target critic 둘로 모두 다섯 개다. 학습하는 숫자로 temperature가 하나 더 있다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Act by sampling. The first 1,000 steps are uniformly random, as in DDPG.</li>
                    <li>The next action is a fresh sample of the <em>current</em> actor, not the action stored in the buffer. The
                        log-density must belong to this same sample.</li>
                    <li>The entropy bonus is inside the bracket that true termination removes, since no action follows a terminal
                        state.</li>
                    <li>Draw new noise and keep the graph from <InlineMath math="b"/> back to <InlineMath math="\phi"/>. Detaching the
                        sample removes the gradient of the critic, and the actor then learns nothing about reward.</li>
                    <li>The weights of the critics are fixed here. Leaving out the tanh correction in{" "}
                        <InlineMath math="\log \pi"/> is a frequent bug: the policy then drifts to the limits of the action
                        range.</li>
                    <li>The entropy is a plain number in this step. No gradient flows into the actor.</li>
                </ol>}
                ko={<ol>
                    <li>행동은 정책에서 뽑는다. 처음 1,000스텝은 DDPG처럼 균등한 무작위 행동이다.</li>
                    <li>다음 행동은 buffer에 저장된 것을 쓰지 않고 <em>현재</em> actor에서 새로 뽑는다. log 밀도도 바로 그 sample의 값이어야
                        한다.</li>
                    <li>Entropy bonus도 진짜 종료일 때 함께 없어진다. Terminal state 뒤에는 행동이 없기 때문이다.</li>
                    <li>Noise를 새로 뽑고, <InlineMath math="b"/>에서 <InlineMath math="\phi"/>로 이어지는 계산 그래프를 유지한다. Sample을
                        그래프에서 떼어 내면 critic의 기울기가 사라져 actor가 보상에 대해 아무것도 배우지 못한다.</li>
                    <li>여기서 critic의 가중치는 고정한다. <InlineMath math="\log \pi"/>에서 tanh 보정을 빠뜨리는 버그가 흔하다. 그러면
                        정책이 행동 범위의 양 끝으로 쏠린다.</li>
                    <li>이 단계에서 entropy는 숫자일 뿐이다. Actor로는 기울기가 흐르지 않는다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        <strong>Pendulum.</strong> The same task as on the DDPG page. The map shows the mean action. On all six seeds
                        we ran, the return of the mean action rose above −30 after 2,600 to 5,200 steps and ended at about −20. The entropy starts near <InlineMath math="\log 2 \approx 0.69"/>, the value of a uniform action,
                        and settles around −1. The temperature falls from 0.1 to a few thousandths on the way.
                    </p>
                    <p>
                        <strong>Robot.</strong> Set <code>env</code> to <code>pointnav</code>. A disc of radius 0.3 m receives a
                        velocity command and has to reach the green goal without touching an obstacle or a wall. The solid lines
                        are the mean action from four starts, and the faint ones are six runs with sampled actions from one start.
                        Early on the sampled paths scatter, and later they form a narrow bundle. On all six seeds the mean action
                        reached the goal from every start at the end, with a return of about 2.5. It drives around the obstacles,
                        above or below, and leaves the 0.8 m gap in the middle unused. The bundle always takes one side, and which
                        side depends on the seed, as one expects from a policy with a single peak. During training the return can drop
                        for a while when one of the four paths touches an obstacle. Training episodes start anywhere on the floor. From
                        the lower left alone, the robot rarely met the goal, and in our runs it usually learned to stop in front of the
                        gap.
                    </p>
                    <p>
                        <strong>Fixed temperature.</strong> Turn <code>auto_alpha</code> off and compare the values of{" "}
                        <code>alpha</code>. On the pendulum 0.1 works as well as the automatic setting (five of five seeds), while with
                        1 the policy stays almost uniform and the return stops at about −45. For the robot the same 0.1 is already too
                        large, and no seed solved the task: its rewards are smaller, so the entropy outweighs them. The automatic
                        setting solved both tasks with the same configuration. With <code>auto_alpha</code> on, <code>alpha</code> is
                        only the starting value.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>진자.</strong> DDPG 페이지와 같은 과제다. 지도는 평균 행동을 나타낸다. Seed 여섯 개로 돌렸을 때 모두
                        2,600~5,200스텝에서 평균 행동의 return이 −30을 넘었고, 학습이 끝날 때는 −20 정도였다. Entropy는 균등한 행동의 값인{" "}
                        <InlineMath math="\log 2 \approx 0.69"/> 근처에서 출발해 −1 부근에 자리를 잡는다. Temperature는 0.1로
                        시작하고 학습이 끝날 때는 0.002~0.006이다.
                    </p>
                    <p>
                        <strong>로봇.</strong> <code>env</code>를 <code>pointnav</code>로 바꾼다. 반지름 0.3 m인 원판 로봇이 속도 명령을 받아
                        장애물이나 벽에 닿지 않고 초록색 목표까지 가야 한다. 진한 선은 네 출발점에서 평균 행동으로 달린 경로이고,
                        옅은 선은 한 출발점에서 행동을 뽑아 가며 여섯 번 달린 경로다. 옅은 선은 처음에 흩어져 있다가 나중에는 좁은
                        다발로 모인다. Seed 여섯 개 모두, 학습이 끝났을 때 평균 행동이 네 출발점에서 목표에 도달했고 return은 약
                        2.5였다. 로봇은 장애물 위쪽이나 아래쪽으로 돌아가고, 가운데의 폭 0.8 m 틈은 쓰지 않는다. 다발은 늘 한쪽 길만
                        지나고, 어느 쪽인지는 seed에 따라 달랐다. Unimodal 정책에서 나올 만한 결과다. 학습 도중에는 네 경로 중 하나가 장애물에 닿아 return이 잠시 떨어지기도 한다. 학습용 episode는 바닥의 아무
                        곳에서나 출발한다. 왼쪽 아래에서만 출발시키면 목표를 만나는 일이 드물어서, 대부분 틈 앞에 멈추는 정책을 배웠다.
                    </p>
                    <p>
                        <strong>고정한 temperature.</strong> <code>auto_alpha</code>를 끄고 <code>alpha</code>를 바꾸면 그 영향을 볼 수 있다. 진자에서는 0.1이
                        자동 조절만큼 잘 되고(seed 다섯 개 모두), 1이면 정책이 거의 균등분포로 남아 return이 −45 근처에서 멈춘다. 로봇
                        과제에서는 같은 0.1도 너무 커서 성공한 seed가 없었다. 보상이 더 작아 entropy가 보상을 압도하기 때문이다. 자동 조절은
                        설정을 바꾸지 않고 두 과제를 모두 풀었다. <code>auto_alpha</code>를 켜면 <code>alpha</code>는 시작값으로만 쓰인다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="sac"
                label={t("SAC on a pendulum and a mobile robot", "진자와 이동 로봇을 배우는 SAC")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "env", values: ["pendulum", "pointnav"]},
                    {name: "auto_alpha", values: [true, false]},
                    {name: "alpha", values: [0.001, 0.1, 1]},
                ]}
                charts={[
                    {
                        title: {en: "Return of the mean action", ko: "평균 행동으로 얻은 return"},
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Policy entropy (nats)", ko: "정책의 entropy (nat)"},
                        series: [{metric: "entropy", label: {en: "entropy", ko: "entropy"}}],
                    },
                    {
                        title: {en: "Temperature", ko: "Temperature"},
                        series: [{metric: "alpha", label: {en: "alpha", ko: "alpha"}}],
                    },
                ]}
                scene={({frame}) => frame.arrays.policy
                    ? <SwingUpScene poses={frame.arrays.poses} policy={frame.arrays.policy}/>
                    : <NavFanScene arrays={frame.arrays}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The squashed density is <code>squashed_log_prob</code> in <code>nn/distributions</code>. The code follows the
                    second paper, which has no separate value network. Compared with it, the networks are smaller (32 units instead of
                    256), the batch is 64 instead of 256, the step size is 0.003 instead of 0.0003, <InlineMath math="\tau"/> is 0.01
                    instead of 0.005, and <InlineMath math="\gamma"/> is 0.98 instead of 0.99.
                </p>}
                ko={<p>
                    tanh를 씌운 밀도는 <code>nn/distributions</code>의 <code>squashed_log_prob</code>이다. 코드는 value network를 따로 두지
                    않는 두 번째 논문을 따른다. 신경망은 더 작다(256 대신 32개). Batch는 256 대신 64, step size는 0.0003 대신 0.003,{" "}
                    <InlineMath math="\tau"/>는 0.005 대신 0.01, <InlineMath math="\gamma"/>는 0.99 대신 0.98이다.
                </p>}
            />
            <Source section="continuous" slug="sac" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    T. Haarnoja, A. Zhou, P. Abbeel, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/1801.01290" target="_blank" rel="noopener noreferrer">
                        <em>Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic
                            Actor</em></a>, ICML 2018.
                </li>
                <li>
                    T. Haarnoja et al.,{" "}
                    <a href="https://arxiv.org/abs/1812.05905" target="_blank" rel="noopener noreferrer">
                        <em>Soft Actor-Critic Algorithms and Applications</em></a>, 2018.
                </li>
                <li>
                    S. Fujimoto, H. van Hoof, D. Meger,{" "}
                    <a href="https://arxiv.org/abs/1802.09477" target="_blank" rel="noopener noreferrer">
                        <em>Addressing Function Approximation Error in Actor-Critic Methods</em></a>, ICML 2018.
                </li>
                <li>
                    D. P. Kingma, M. Welling,{" "}
                    <a href="https://arxiv.org/abs/1312.6114" target="_blank" rel="noopener noreferrer">
                        <em>Auto-Encoding Variational Bayes</em></a>, 2013. (reparameterization)
                </li>
            </ul>
        </>
    )
}

export default SacPage
