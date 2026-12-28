import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {SwingUpScene} from "../../components/lab/scenes_continuous";
import python from "../../../../python/rl/continuous/td3.py?raw";
import typescript from "../../libs/rl/algorithms/continuous/td3.ts?raw";

const PSEUDOCODE = `theta, w1, w2 = random weights;  theta', w1', w2' = copies;  D = empty replay buffer
for each environment step:
    a = clip(mu(s; theta) + exploration noise, -1, 1)
    store (s, a, r, s', terminated) in D
    sample a random minibatch from D
    e  = clip(normal(0, sigma), -c, c)
    a' = clip(mu(s'; theta') + e, -1, 1)                                     # 1
    y  = r + gamma * (1 - terminated) * min(Q(s', a'; w1'), Q(s', a'; w2'))  # 2
    one Adam step on w1 and on w2 for the mean of (Q(s, a) - y)^2            # 3
    every d updates:                                                         # 4
        one Adam step on theta for the mean of -Q(s, mu(s; theta); w1)       # 5
        theta', w1', w2' = tau * trained + (1 - tau) * target`

const Td3Page = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    DDPG trains its actor on the output of a critic that is itself still learning, and the actor moves toward actions whose value the critic overestimates. Twin Delayed DDPG (Fujimoto et al., 2018) shows that this leads to
                    overestimated values and changes three parts of DDPG in response. Each change has a switch in the demo, and a
                    chart measures the error of the critic during training.
                </p>}
                ko={<p>
                    DDPG의 actor는 아직 배우는 중인 critic의 출력을 보고 학습한다. 그래서 critic이 실제보다 높게 매긴 곳을 찾아간다. Twin
                    Delayed DDPG(TD3, Fujimoto et al., 2018)는 이 때문에 critic에 overestimation이 생긴다는 것을 보이고 DDPG의 세 군데를 고쳤다.
                    데모에서는 이 셋을 하나씩 켜고 끌 수 있고, 학습하는 동안 critic의 오차를 재서 그래프로 보여 준다.
                </p>}
            />

            <h2>{t("Overestimation with a Learned Actor", "학습한 actor가 일으키는 overestimation")}</h2>
            <T
                en={<>
                    <p>
                        In Q-learning the maximum of noisy estimates is too large on average. DDPG has no explicit maximum, but its
                        actor is an approximate one. Suppose the critic is correct on average with a random error at each action.
                        Moving the action along the gradient of the critic selects actions whose error is positive. The value stored in the
                        target is then too large, and bootstrapping passes it on to earlier states.
                    </p>
                    <p>
                        The bias can be measured. Run the current policy without noise and compare the prediction of the critic with the return that followed:
                    </p>
                    <BlockMath math="\operatorname{bias} = \frac{1}{N} \sum_{i=1}^{N} \Big( Q_{w_1}(s_i, a_i) - \sum_{k \ge 0} \gamma^k\, r_{i+k} \Big)"/>
                    <Terms items={[
                        ["Q_{w_1}(s_i, a_i)", "prediction of the first critic"],
                        ["s_i, a_i", "states and actions met while running the policy"],
                        ["r_{i+k}", "rewards that followed state i"],
                        ["\\gamma", "discount factor"],
                        ["N", "number of compared states, 400 in the demo"],
                    ]}/>
                    <p>
                        A positive bias means overestimation. The demo sums 200 or more rewards after each compared state, which
                        leaves out less than 2% of the total weight at <InlineMath math="\gamma = 0.98"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        Q-learning에서는 noise가 섞인 추정값들의 최댓값이 평균적으로 참값보다 크다. DDPG에는 최댓값을 구하는 연산이 없지만,
                        actor가 근사적으로 같은 일을 한다. critic이 평균적으로는 맞고 행동마다 무작위 오차가 있다고 하자. Critic의 값이
                        커지는 쪽으로 행동을 옮기면 오차가 양수인 행동을 고르게 된다. 그러면 target이 너무 커지고, 이 오차는 bootstrap을 거쳐
                        앞선 상태들로 퍼진다.
                    </p>
                    <p>
                        이 편향은 잴 수 있다. 현재 정책을 noise 없이 실행하면서 critic이 예측한 값과 그 뒤에 실제로 얻은 값을 비교한다.
                    </p>
                    <BlockMath math="\operatorname{bias} = \frac{1}{N} \sum_{i=1}^{N} \Big( Q_{w_1}(s_i, a_i) - \sum_{k \ge 0} \gamma^k\, r_{i+k} \Big)"/>
                    <Terms items={[
                        ["Q_{w_1}(s_i, a_i)", "첫 번째 critic의 예측"],
                        ["s_i, a_i", "정책을 실행하면서 만난 상태와 행동"],
                        ["r_{i+k}", "i번째 상태 뒤에 받은 보상"],
                        ["\\gamma", "discount factor"],
                        ["N", "비교한 상태의 수. 데모에서는 400개다"],
                    ]}/>
                    <p>
                        편향이 양수이면 overestimation이다. 데모는 비교하는 상태마다 그 뒤의 보상을 200개 이상 더한다.{" "}
                        <InlineMath math="\gamma = 0.98"/>이면 빠뜨리는 몫이 전체 가중치의 2%가 안 된다.
                    </p>
                </>}
            />
            <Proof title={t("Why one actor update overestimates", "actor를 한 번 갱신하면 overestimation이 생기는 이유")}>
                <T
                    en={<>
                        <p>
                            This is the argument of Fujimoto et al., section 4.1. From the current weights, take one small normalized
                            gradient step on the critic <InlineMath math="Q_w"/> and call the result{" "}
                            <InlineMath math="\pi_{\text{approx}}"/>. Take the same step on the true value{" "}
                            <InlineMath math="Q^\pi"/> and call it <InlineMath math="\pi_{\text{true}}"/>. All expectations are over
                            states.
                        </p>
                        <p>
                            <strong>Assumption.</strong> At the actions of <InlineMath math="\pi_{\text{true}}"/> the critic is not too
                            low on average: <InlineMath math="\mathbb{E}[Q_w(s, \pi_{\text{true}}(s))] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{true}}(s))]"/>.
                            An unbiased critic satisfies this with equality.
                        </p>
                        <p>
                            <strong>Step 1.</strong> For a small enough step, each policy does at least as well as the other on the
                            function whose gradient it followed. <strong>Step 2.</strong> Chain the inequalities:
                        </p>
                        <BlockMath math="\begin{gathered} \mathbb{E}[Q_w(s, \pi_{\text{approx}}(s))] \ge \mathbb{E}[Q_w(s, \pi_{\text{true}}(s))] \\[2pt] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{true}}(s))] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{approx}}(s))] \end{gathered}"/>
                        <Terms items={[
                            ["Q_w", "learned critic"],
                            ["Q^\\pi", "true action value of the policy before the update"],
                            ["\\pi_{\\text{approx}}", "policy after a step on the learned critic, the one DDPG obtains"],
                            ["\\pi_{\\text{true}}", "policy after a step on the true value, which is unknown in practice"],
                        ]}/>
                        <p>
                            <strong>Conclusion.</strong> The first and last terms say that the critic overestimates the actions of the
                            updated actor. The statement is local: it covers one small step and gives no size for the bias. If the
                            assumption fails because the critic is already too low, nothing follows.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Fujimoto et al. 4.1절의 논증이다. 현재 가중치에서 critic <InlineMath math="Q_w"/>의 기울기를 정규화해 조금만
                            움직인 정책을 <InlineMath math="\pi_{\text{approx}}"/>라 하자. 실제 value <InlineMath math="Q^\pi"/>의 기울기로
                            똑같이 움직인 정책은 <InlineMath math="\pi_{\text{true}}"/>라 하자. 기댓값은 모두 상태에 대한 것이다.
                        </p>
                        <p>
                            <strong>가정.</strong> <InlineMath math="\pi_{\text{true}}"/>의 행동에서 critic이 평균적으로 참값보다 낮지
                            않다. 즉{" "}
                            <InlineMath math="\mathbb{E}[Q_w(s, \pi_{\text{true}}(s))] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{true}}(s))]"/>이다.
                            Critic에 편향이 없으면 등호가 성립한다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 충분히 조금 움직였다면, 어떤 함수의 기울기를 따라간 정책은 그 함수에서 다른 정책보다
                            나쁘지 않다. <strong>2단계.</strong> 부등식을 이어 쓴다.
                        </p>
                        <BlockMath math="\begin{gathered} \mathbb{E}[Q_w(s, \pi_{\text{approx}}(s))] \ge \mathbb{E}[Q_w(s, \pi_{\text{true}}(s))] \\[2pt] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{true}}(s))] \ge \mathbb{E}[Q^\pi(s, \pi_{\text{approx}}(s))] \end{gathered}"/>
                        <Terms items={[
                            ["Q_w", "학습한 critic"],
                            ["Q^\\pi", "갱신하기 전 정책의 참 action value"],
                            ["\\pi_{\\text{approx}}", "학습한 critic을 따라 움직인 정책. DDPG가 실제로 얻는 정책이다"],
                            ["\\pi_{\\text{true}}", "실제 value를 따라 움직인 정책. 실제로는 알 수 없다"],
                        ]}/>
                        <p>
                            <strong>결론.</strong> 맨 앞과 맨 뒤를 비교하면, critic은 갱신한 actor의 행동에 실제보다 높은 값을 준다. 이 결론은 작은
                            갱신 한 번에 대한 것이고 편향이 얼마나 큰지는 알려 주지 않는다. Critic이 이미 참값보다 낮아 가정이 깨지면
                            아무 결론도 나오지 않는다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>
            <h3>{t("An example with one action dimension", "행동이 한 차원인 예제")}</h3>
            <T
                en={<p>
                    The size of the bias can be computed. In a state let the true value be{" "}
                    <InlineMath math="Q^\pi(a) = -a^2"/>, with the best action 0. The critic has a random error in its
                    slope, <InlineMath math="Q_w(a) = -a^2 + g\,a"/> with{" "}
                    <InlineMath math="g \sim \mathcal{N}(0, \sigma_g^2)"/>. For every fixed action the critic is unbiased.
                    The actor maximizes the critic. Setting <InlineMath math="-2a + g = 0"/> gives{" "}
                    <InlineMath math="a = g/2"/>, and at this action
                </p>}
                ko={<p>
                    편향의 크기는 계산할 수 있다. 어떤 상태에서 참값이 <InlineMath math="Q^\pi(a) = -a^2"/>이고 가장 좋은 행동이 0이라고 하자. Critic은 기울기에 무작위
                    오차가 있어서 <InlineMath math="Q_w(a) = -a^2 + g\,a"/>이고{" "}
                    <InlineMath math="g \sim \mathcal{N}(0, \sigma_g^2)"/>다. 행동을 하나 고정하면 critic은 unbiased다. Actor는 critic을
                    최대로 만든다. <InlineMath math="-2a + g = 0"/>에서 <InlineMath math="a = g/2"/>이고, 이 행동에서 다음이 성립한다.
                </p>}
            />
            <BlockMath math="\mathbb{E}\big[Q_w(\tfrac g2)\big] = \mathbb{E}\Big[{-\frac{g^2}{4}} + \frac{g^2}{2}\Big] = \frac{\sigma_g^2}{4}, \qquad \mathbb{E}\big[Q^\pi(\tfrac g2)\big] = -\frac{\sigma_g^2}{4}"/>
            <Terms items={[
                ["Q_w", t("learned critic", "학습한 critic")],
                ["Q^\\pi", t("true value", "참값")],
                ["g/2", t("action that the actor chooses for this critic", "이 critic에서 actor가 고르는 행동")],
                ["\\sigma_g^2", t("variance of the error in the slope", "기울기 오차의 분산")],
            ]}/>
            <T
                en={<>
                    <p>
                        The critic promises <InlineMath math="+\sigma_g^2/4"/>, the action really yields{" "}
                        <InlineMath math="-\sigma_g^2/4"/>, and the best possible value is 0. The bias is{" "}
                        <InlineMath math="\sigma_g^2/2"/>. An unbiased critic became a biased one through the choice of the
                        action alone.
                    </p>
                    <p>
                        Bootstrapping multiplies the effect. If every backup adds a bias <InlineMath math="b_0"/> and passes on
                        what it receives with the factor <InlineMath math="\gamma"/>, the total tends to{" "}
                        <InlineMath math="b_0 / (1 - \gamma)"/>, which is <InlineMath math="50\, b_0"/> for the discount factor
                        0.98 of the demo and <InlineMath math="100\, b_0"/> for 0.99.
                    </p>
                </>}
                ko={<>
                    <p>
                        Critic은 <InlineMath math="+\sigma_g^2/4"/>를 예측하지만 실제로 얻는 값은 <InlineMath math="-\sigma_g^2/4"/>이고, 얻을 수
                        있는 최대는 0이다. 편향은 <InlineMath math="\sigma_g^2/2"/>다. 행동을 고르는 과정만으로 unbiased critic에 편향이 생겼다.
                    </p>
                    <p>
                        Bootstrap은 이 효과를 키운다. Backup마다 편향 <InlineMath math="b_0"/>가 더해지고 앞에서 받은 편향이{" "}
                        <InlineMath math="\gamma"/>배로 전달되면 합은 <InlineMath math="b_0 / (1 - \gamma)"/>에 가까워진다. 데모의 discount
                        factor 0.98에서는 <InlineMath math="50\, b_0"/>이고 0.99에서는 <InlineMath math="100\, b_0"/>다.
                    </p>
                </>}
            />

            <h2>{t("Clipped Double Q-Learning", "Clipped double Q-learning")}</h2>
            <T
                en={<>
                    <p>
                        Train two critics with different initial weights on the same target, and build that target from the smaller
                        of the two estimates:
                    </p>
                    <BlockMath math="y = r + \gamma\,(1 - d)\, \min_{i = 1, 2} Q_{w_i'}(s', a')"/>
                    <Terms items={[
                        ["y", "target shared by both critics"],
                        ["\\min_{i=1,2}", <><strong>new term</strong>: smaller value of the two target critics</>],
                        ["w_i'", "weights of target critic i"],
                        ["a'", "action of the target actor in s', with the noise described below"],
                        ["r, \\gamma, d", "reward, discount factor, and true termination flag"],
                    ]}/>
                    <p>
                        An error enters the target only if both critics make it. The price is a bias in the other direction. If both
                        estimates equal the true value plus independent normal errors of standard deviation{" "}
                        <InlineMath math="\sigma_Q"/>, their minimum is too low by <InlineMath math="\sigma_Q / \sqrt{\pi}"/> on
                        average. TD3 accepts this, because the actor avoids actions that look worse than they are, while it seeks out
                        those that look better. The bias is also larger where the two critics are uncertain, so the target favours
                        actions both critics agree on.
                    </p>
                </>}
                ko={<>
                    <p>
                        초기 가중치가 다른 critic 둘을 같은 target으로 학습시키고, 그 target은 두 추정값 중 작은 쪽으로 만든다.
                    </p>
                    <BlockMath math="y = r + \gamma\,(1 - d)\, \min_{i = 1, 2} Q_{w_i'}(s', a')"/>
                    <Terms items={[
                        ["y", "두 critic이 함께 쓰는 target"],
                        ["\\min_{i=1,2}", <><strong>새로 추가된 항</strong>. 두 target critic의 값 중 작은 것</>],
                        ["w_i'", "i번째 target critic의 가중치"],
                        ["a'", "s'에서 target actor가 내는 행동. 아래에서 설명하는 noise를 더한다"],
                        ["r, \\gamma, d", "보상, discount factor, 진짜 종료 표시"],
                    ]}/>
                    <p>
                        두 critic이 똑같이 틀려야만 오차가 target에 들어간다. 대신 반대 방향의 편향이 생긴다. 두 추정값이 참값에 표준편차{" "}
                        <InlineMath math="\sigma_Q"/>인 독립 정규 오차를 더한 것이라면, 둘 중 작은 값은 평균적으로{" "}
                        <InlineMath math="\sigma_Q / \sqrt{\pi}"/>만큼 낮다. TD3는 이 편향을 받아들인다. Actor는 실제보다 나아 보이는 행동은
                        찾아가지만, 나빠 보이는 행동은 피하기 때문이다. 두 critic이 확신하지 못하는 곳일수록 이 편향이 크므로, target은 두
                        critic의 의견이 일치하는 행동에 유리해진다.
                    </p>
                </>}
            />
            <Proof title={t("Bias of the minimum of two estimates", "두 추정값 중 작은 값의 편향")}>
                <T
                    en={<>
                        <p>
                            Assume <InlineMath math="X_i = q + e_i"/> with independent{" "}
                            <InlineMath math="e_i \sim \mathcal{N}(0, \sigma_Q^2)"/>. Use{" "}
                            <InlineMath math="\min(x, y) = \tfrac{1}{2}(x + y) - \tfrac{1}{2}|x - y|"/>. The difference{" "}
                            <InlineMath math="X_1 - X_2"/> is normal with variance <InlineMath math="2\sigma_Q^2"/>, and a centred
                            normal variable with standard deviation <InlineMath math="s"/> has mean absolute value{" "}
                            <InlineMath math="s\sqrt{2/\pi}"/>:
                        </p>
                        <BlockMath math="\mathbb{E}[\min(X_1, X_2)] = q - \tfrac{1}{2} \cdot \sqrt{2}\,\sigma_Q \cdot \sqrt{\tfrac{2}{\pi}} = q - \frac{\sigma_Q}{\sqrt{\pi}}"/>
                        <Terms items={[
                            ["X_1, X_2", "the two estimates"],
                            ["q", "true value"],
                            ["\\sigma_Q", "standard deviation of each error"],
                            ["\\pi", "the number 3.14..., not the policy"],
                        ]}/>
                        <p>
                            Without the normal assumption, <InlineMath math="\mathbb{E}[\min(X_1, X_2)] \le q"/> still holds for
                            unbiased estimates. In TD3 the two critics share their data and targets, so their errors are correlated and
                            the bias is smaller than this value. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="X_i = q + e_i"/>이고 <InlineMath math="e_i \sim \mathcal{N}(0, \sigma_Q^2)"/>는 서로
                            독립이라고 가정한다. <InlineMath math="\min(x, y) = \tfrac{1}{2}(x + y) - \tfrac{1}{2}|x - y|"/>를 쓴다.{" "}
                            <InlineMath math="X_1 - X_2"/>는 분산이 <InlineMath math="2\sigma_Q^2"/>인 정규분포를 따른다. 평균이 0이고
                            표준편차가 <InlineMath math="s"/>인 정규 변수의 절댓값은 평균이 <InlineMath math="s\sqrt{2/\pi}"/>이다.
                            그러므로 다음과 같다.
                        </p>
                        <BlockMath math="\mathbb{E}[\min(X_1, X_2)] = q - \tfrac{1}{2} \cdot \sqrt{2}\,\sigma_Q \cdot \sqrt{\tfrac{2}{\pi}} = q - \frac{\sigma_Q}{\sqrt{\pi}}"/>
                        <Terms items={[
                            ["X_1, X_2", "두 추정값"],
                            ["q", "참값"],
                            ["\\sigma_Q", "각 오차의 표준편차"],
                            ["\\pi", "정책이 아니라 원주율"],
                        ]}/>
                        <p>
                            정규분포가 아니더라도 두 추정값에 편향이 없으면{" "}
                            <InlineMath math="\mathbb{E}[\min(X_1, X_2)] \le q"/>는 성립한다. TD3의 두 critic은 데이터와 target을 함께
                            쓰므로 오차에 상관이 있고, 편향은 이 값보다 작다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>
            <T
                en={<p>
                    <strong>The example with two critics.</strong> Give the second critic an independent slope error{" "}
                    <InlineMath math="g_2"/> and keep the actor on the first, <InlineMath math="a = g_1/2"/>. The target
                    uses <InlineMath math="-\tfrac{g_1^2}{4} + \tfrac12 \min(g_1^2,\, g_1 g_2)"/>. Its mean follows from the
                    same identity for the minimum, with{" "}
                    <InlineMath math="\mathbb{E}\big[|g_1|\,|g_1 - g_2|\big] = \sigma_g^2 \big(\tfrac{2}{\pi} + \tfrac12\big)"/>:
                </p>}
                ko={<p>
                    <strong>Critic이 두 개일 때의 예제.</strong> 두 번째 critic의 기울기 오차 <InlineMath math="g_2"/>는 독립이고, actor는 첫 번째
                    critic을 따라 <InlineMath math="a = g_1/2"/>를 고른다고 하자. Target에 쓰이는 값은{" "}
                    <InlineMath math="-\tfrac{g_1^2}{4} + \tfrac12 \min(g_1^2,\, g_1 g_2)"/>다. 앞의 min 항등식과{" "}
                    <InlineMath math="\mathbb{E}\big[|g_1|\,|g_1 - g_2|\big] = \sigma_g^2 \big(\tfrac{2}{\pi} + \tfrac12\big)"/>를
                    쓰면 평균이 나온다.
                </p>}
            />
            <BlockMath math="\mathbb{E}\Big[{-\frac{g_1^2}{4}} + \tfrac12 \min(g_1^2,\, g_1 g_2)\Big] = -\frac{\sigma_g^2}{4} + \frac{\sigma_g^2}{2}\Big(\frac14 - \frac1\pi\Big) \approx -0.284\, \sigma_g^2"/>
            <Terms items={[
                ["g_1, g_2", t("independent slope errors of the two critics", "두 critic의 독립인 기울기 오차")],
                ["\\sigma_g^2", t("their variance", "기울기 오차의 분산")],
                ["\\min(g_1^2, g_1 g_2)", t("comes from the smaller of the two critics at the chosen action", "고른 행동에서 두 critic 중 작은 값에 나오는 항")],
            ]}/>
            <T
                en={<>
                    <p>
                        The true value of the chosen action is <InlineMath math="-0.25\, \sigma_g^2"/>. The bias has changed
                        from <InlineMath math="+0.5\, \sigma_g^2"/> to <InlineMath math="-0.034\, \sigma_g^2"/>. A simulation
                        with four million draws gives <InlineMath math="-0.284"/>.
                    </p>
                    <p>
                        The construction of Double DQN does not suffice here. It selects with the trained network and evaluates
                        with the target network. In an actor-critic method the policy changes slowly, and Fujimoto et al.
                        observe that the two networks are then too similar to give independent estimates. Two critics that are
                        trained separately differ more, although they share the replay buffer and the target.
                    </p>
                    <p>
                        A remaining underestimation is less harmful than an overestimation of the same size. The actor seeks
                        actions with high values, so an action that is rated too high is chosen and its error is passed on. An
                        action that is rated too low is avoided.
                    </p>
                </>}
                ko={<>
                    <p>
                        고른 행동의 참값은 <InlineMath math="-0.25\, \sigma_g^2"/>다. 편향이 <InlineMath math="+0.5\, \sigma_g^2"/>에서{" "}
                        <InlineMath math="-0.034\, \sigma_g^2"/>로 바뀌었다. 난수 400만 쌍으로 시뮬레이션해도 <InlineMath math="-0.284"/>가 나온다.
                    </p>
                    <p>
                        Double DQN의 방법으로는 충분하지 않다. Double DQN은 학습하는 신경망으로 행동을 고르고 target network로 평가한다. Actor-critic에서는 정책이 천천히
                        바뀌므로 두 신경망이 너무 비슷해서 독립적인 추정값을 주지 못한다고 Fujimoto et al.은 보고한다. 따로 학습하는 두 critic은 replay buffer와 target을 함께
                        쓰지만 서로 더 다르다.
                    </p>
                    <p>
                        값을 조금 낮게 추정하는 것은 같은 크기로 높게 추정하는 것보다 덜 해롭다. Actor는 값이 높은 행동을 찾아간다. 그래서 지나치게 높게 평가된 행동은 선택되고 그 오차가 전달되지만,
                        낮게 평가된 행동은 선택되지 않는다.
                    </p>
                </>}
            />

            <h2>{t("Delayed Updates and Target Smoothing", "Delayed update와 target smoothing")}</h2>
            <T
                en={<>
                    <p>
                        <strong>Delayed updates.</strong> An actor that follows a critic with large errors moves in poor directions,
                        and every move changes the target of the critic. TD3 updates the actor and all target networks only once per{" "}
                        <InlineMath math="d_\pi"/> critic updates, with <InlineMath math="d_\pi = 2"/>, so the critic has time to
                        reduce its error first.
                    </p>
                    <p>
                        <strong>Target policy smoothing.</strong> A deterministic actor can overfit to a narrow peak that exists only in the critic. TD3 adds clipped noise to the action in the target:
                    </p>
                    <BlockMath math="a' = \operatorname{clip}\big(\mu_{\theta'}(s') + \epsilon,\, -1,\, 1\big), \qquad \epsilon = \operatorname{clip}\big(\mathcal{N}(0, \tilde\sigma^2),\, -c,\, c\big)"/>
                    <Terms items={[
                        ["a'", "action used in the target"],
                        ["\\mu_{\\theta'}(s')", "output of the target actor"],
                        ["\\epsilon", <><strong>new term</strong>: smoothing noise, drawn again for every transition in every minibatch</>],
                        ["\\tilde\\sigma", "its standard deviation, 0.2 of the largest action"],
                        ["c", "its largest magnitude, 0.5"],
                    ]}/>
                    <p>
                        The critic then learns an average over nearby actions, and a spike narrower than the noise is flattened. This
                        noise appears only in the target. It is separate from the exploration noise that is added when acting.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>Delayed update.</strong> 오차가 큰 critic을 따르는 actor는 엉뚱한 방향으로 움직이고, 움직일 때마다 critic의
                        target도 바뀐다. TD3는 critic을 <InlineMath math="d_\pi"/>번 갱신할 때마다 actor와 모든 target network를 한 번만
                        갱신한다. <InlineMath math="d_\pi = 2"/>를 쓴다. Critic이 먼저 오차를 줄일 시간을 주는 것이다.
                    </p>
                    <p>
                        <strong>Target policy smoothing.</strong> Deterministic한 actor는 critic에만 있는 좁은 peak에 overfitting할 수 있다. TD3는
                        target에 쓰는 행동에 크기를 제한한 noise를 더한다.
                    </p>
                    <BlockMath math="a' = \operatorname{clip}\big(\mu_{\theta'}(s') + \epsilon,\, -1,\, 1\big), \qquad \epsilon = \operatorname{clip}\big(\mathcal{N}(0, \tilde\sigma^2),\, -c,\, c\big)"/>
                    <Terms items={[
                        ["a'", "target에 쓰는 행동"],
                        ["\\mu_{\\theta'}(s')", "target actor의 출력"],
                        ["\\epsilon", <><strong>새로 추가된 항</strong>. smoothing noise. Minibatch의 transition마다 매번 새로 뽑는다</>],
                        ["\\tilde\\sigma", "noise의 표준편차. 최대 행동의 0.2배다"],
                        ["c", "noise의 최대 크기. 0.5다"],
                    ]}/>
                    <p>
                        그러면 critic은 이웃한 행동들의 평균을 배우고, noise의 폭보다 좁은 peak는 낮아진다. 이 noise는 target에만 들어간다.
                        행동할 때 더하는 exploration noise와는 다른 것이다.
                    </p>
                </>}
            />
            <h3>{t("Why errors accumulate, and what the delay changes", "오차가 쌓이는 이유와 delay의 효과")}</h3>
            <T
                en={<p>
                    With function approximation the Bellman equation is never satisfied exactly. Let{" "}
                    <InlineMath math="\delta(s, a)"/> be the remaining error,{" "}
                    <InlineMath math="Q_w(s, a) = r + \gamma\, \mathbb{E}[Q_w(s', a')] - \delta(s, a)"/>. Substituting the
                    equation into itself gives
                </p>}
                ko={<p>
                    Function approximation을 쓰면 Bellman equation이 정확히 성립하지 않는다. 남은 오차를 <InlineMath math="\delta(s, a)"/>라 하고{" "}
                    <InlineMath math="Q_w(s, a) = r + \gamma\, \mathbb{E}[Q_w(s', a')] - \delta(s, a)"/>로 쓰자. 이 식을 자기 자신에
                    되풀이해 넣으면 다음과 같다.
                </p>}
            />
            <BlockMath math="Q_w(s_t, a_t) = \mathbb{E}\Big[ \sum_{i=t}^{\infty} \gamma^{\,i-t} \big( r_i - \delta(s_i, a_i) \big) \Big]"/>
            <Terms items={[
                ["Q_w", t("learned critic", "학습한 critic")],
                ["r_i", t("reward at time i", "시각 i의 보상")],
                ["\\delta(s_i, a_i)", t("TD error that the regression leaves at time i", "회귀를 하고도 시각 i에 남는 TD error")],
                ["\\gamma", "discount factor"],
                ["\\mathbb{E}", t("average over the environment and the policy", "환경과 정책에 대한 평균")],
            ]}/>
            <T
                en={<p>
                    The critic estimates the return minus all future TD errors. If these are independent with variance{" "}
                    <InlineMath math="\sigma_\delta^2"/>, their sum along a trajectory has variance{" "}
                    <InlineMath math="\sigma_\delta^2 / (1 - \gamma^2)"/>, which is 25 times{" "}
                    <InlineMath math="\sigma_\delta^2"/> for <InlineMath math="\gamma = 0.98"/> and 50 times for 0.99. A
                    small residual error per update is therefore essential. The residual falls when the critic is trained
                    for several steps on a target that does not move. This is what the delay provides: between two updates
                    of the actor and the targets, the critic takes <InlineMath math="d_\pi"/> steps toward the same
                    function.
                </p>}
                ko={<p>
                    Critic은 return에서 앞으로 생길 TD error를 모두 뺀 값을 추정한다. 이 오차들이 독립이고 분산이 <InlineMath math="\sigma_\delta^2"/>이면
                    trajectory를 따라 더한 합의 분산은 <InlineMath math="\sigma_\delta^2 / (1 - \gamma^2)"/>다.{" "}
                    <InlineMath math="\gamma = 0.98"/>이면 <InlineMath math="\sigma_\delta^2"/>의 25배, 0.99이면 50배다. 그래서 갱신할 때마다
                    남는 오차를 작게 하는 것이 중요하다. 움직이지 않는 target에 대해 critic을 여러 스텝 학습하면 이 오차가 줄어든다. Delay가 바로 그런 시간을 준다. Actor와
                    target이 한 번 바뀌고 다음에 바뀔 때까지 critic은 같은 함수를 향해 <InlineMath math="d_\pi"/>스텝을 간다.
                </p>}
            />
            <h3>{t("What smoothing does to the critic", "Smoothing이 critic에 하는 일")}</h3>
            <T
                en={<>
                    <p>
                        Averaged over the noise, the target evaluates a smoothed critic,{" "}
                        <InlineMath math="\mathbb{E}_\epsilon[Q(s', \mu(s') + \epsilon)]"/>. Two cases show the effect. - Let
                        the critic have a false peak <InlineMath math="h\, e^{-(a - a_0)^2 / (2 w^2)}"/> and let the actor sit
                        on it. Averaging over normal noise with standard deviation <InlineMath math="\tilde\sigma"/> reduces the
                        height to <InlineMath math="h\, w / \sqrt{w^2 + \tilde\sigma^2}"/>. For <InlineMath math="h = 1"/>,{" "}
                        <InlineMath math="w = 0.05"/>, <InlineMath math="\tilde\sigma = 0.2"/> this is 0.24. A narrow peak
                        contributes a quarter of its height to the target. - Where the value is smooth, a Taylor expansion gives{" "}
                        <InlineMath math="\mathbb{E}[Q(a + \epsilon)] \approx Q(a) + \tfrac12 \operatorname{Var}(\epsilon)\, Q''(a)"/>.
                        For <InlineMath math="Q = -a^2"/> and the clipped noise of the paper, with variance 0.039, the loss is
                        0.039.
                    </p>
                    <p>
                        The method assumes that similar actions have similar values. In a task where a small change of the
                        action decides between success and failure, a true narrow peak is flattened as well, and{" "}
                        <InlineMath math="\tilde\sigma"/> should be smaller. The noise is measured in units of the action range{" "}
                        <InlineMath math="[-1, 1]"/>, so actions must be scaled.
                    </p>
                </>}
                ko={<>
                    <p>
                        Noise에 대해 평균하면 target은 매끄럽게 만든 critic{" "}
                        <InlineMath math="\mathbb{E}_\epsilon[Q(s', \mu(s') + \epsilon)]"/>를 계산하는 셈이다. 두 가지 경우로 효과를 볼 수 있다. -
                        Critic에 가짜 peak <InlineMath math="h\, e^{-(a - a_0)^2 / (2 w^2)}"/>가 있고 actor가 그 꼭대기에 있다고 하자. 표준편차가{" "}
                        <InlineMath math="\tilde\sigma"/>인 정규 noise로 평균하면 높이가{" "}
                        <InlineMath math="h\, w / \sqrt{w^2 + \tilde\sigma^2}"/>로 줄어든다. <InlineMath math="h = 1"/>,{" "}
                        <InlineMath math="w = 0.05"/>, <InlineMath math="\tilde\sigma = 0.2"/>이면 0.24다. 좁은 peak은 높이의 4분의 1만
                        target에 반영된다. - Value가 완만한 곳에서는 Taylor 전개로{" "}
                        <InlineMath math="\mathbb{E}[Q(a + \epsilon)] \approx Q(a) + \tfrac12 \operatorname{Var}(\epsilon)\, Q''(a)"/>이다.{" "}
                        <InlineMath math="Q = -a^2"/>이고 논문처럼 자른 noise를 쓰면 분산이 0.039이므로 0.039만큼 낮아진다.
                    </p>
                    <p>
                        이 방법은 비슷한 행동의 value가 비슷하다고 가정한다. 행동이 조금만 달라져도 성공과 실패가 갈리는 과제에서는 진짜로 좁은 peak도 깎이므로{" "}
                        <InlineMath math="\tilde\sigma"/>를 줄여야 한다. Noise의 크기는 행동의 범위 <InlineMath math="[-1, 1]"/>을 기준으로 정한 것이므로
                        행동의 크기도 맞춰 두어야 한다.
                    </p>
                </>}
            />
            <h3>{t("One target computed by hand", "손으로 계산한 target 하나")}</h3>
            <T
                en={<>
                    <p>
                        Let <InlineMath math="r = -0.5"/>, <InlineMath math="\gamma = 0.98"/>,{" "}
                        <InlineMath math="\mu_{\theta'}(s') = 0.9"/>, and let the drawn noise be 0.62.
                    </p>
                    <ol>
                        <li>
                            Clip the noise to <InlineMath math="[-0.5, 0.5]"/>: <InlineMath math="\epsilon = 0.5"/>.
                        </li>
                        <li>
                            Add it and clip to the action range: <InlineMath math="a' = \operatorname{clip}(1.4, -1, 1) = 1"/>.
                        </li>
                        <li>
                            Evaluate both target critics at <InlineMath math="a'"/>, say −10.2 and −11.0. The minimum is −11.0.
                        </li>
                        <li>
                            The target is <InlineMath math="y = -0.5 + 0.98 \cdot (-11.0) = -11.28"/>. DDPG would evaluate its
                            single critic at 0.9 without noise.
                        </li>
                    </ol>
                    <p>
                        If the episode terminated at <InlineMath math="s'"/>, the target is −0.5. If it was only cut off by the
                        time limit, it remains −11.28.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="r = -0.5"/>, <InlineMath math="\gamma = 0.98"/>,{" "}
                        <InlineMath math="\mu_{\theta'}(s') = 0.9"/>이고 뽑은 noise가 0.62라고 하자.
                    </p>
                    <ol>
                        <li>
                            Noise를 <InlineMath math="[-0.5, 0.5]"/>로 자른다. <InlineMath math="\epsilon = 0.5"/>다.
                        </li>
                        <li>
                            더한 뒤 행동의 범위로 자른다. <InlineMath math="a' = \operatorname{clip}(1.4, -1, 1) = 1"/>이다.
                        </li>
                        <li>
                            두 target critic을 <InlineMath math="a'"/>에서 계산한다. −10.2와 −11.0이라고 하면 작은 값은 −11.0이다.
                        </li>
                        <li>
                            Target은 <InlineMath math="y = -0.5 + 0.98 \cdot (-11.0) = -11.28"/>이다. DDPG라면 critic 하나를 noise 없이
                            0.9에서 계산했을 것이다.
                        </li>
                    </ol>
                    <p>
                        <InlineMath math="s'"/>에서 episode가 정말로 종료됐다면 target은 −0.5다. 시간 제한으로 끊겼을 뿐이라면 −11.28 그대로다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Guarantee.</strong> The paper proves convergence of clipped double Q-learning for tables in a finite
                        MDP under the usual step size conditions. Nothing comparable is known for the version with networks.</li>
                    <li><strong>Direction of the bias.</strong> The minimum prevents one source of overestimation. It does not make
                        the critic exact, and with networks the measured bias can have either sign.</li>
                    <li><strong>Cost per critic update</strong>: about twice that of DDPG, because of the second critic. The actor
                        costs half as much per step when <InlineMath math="d_\pi = 2"/>.</li>
                    <li><strong>Exploration</strong> still depends on noise chosen by hand.</li>
                </ul>}
                ko={<ul>
                    <li><strong>보장.</strong> 논문은 유한한 MDP에서 tabular 방식의 clipped double Q-learning이 통상적인 step size 조건 아래
                        수렴함을 증명한다. 신경망을 쓰는 경우에 대해서는 이런 보장이 알려져 있지 않다.</li>
                    <li><strong>편향의 방향.</strong> 작은 값을 고르면 overestimation의 원인 하나가 없어진다. 그렇다고 critic이 정확해지는 것은
                        아니다. 신경망으로 실제로 재 보면 편향의 부호는 어느 쪽으로도 나올 수 있다.</li>
                    <li><strong>Critic 갱신 한 번의 비용</strong>은 critic이 하나 더 있어 DDPG의 약 두 배다.{" "}
                        <InlineMath math="d_\pi = 2"/>이면 스텝당 actor의 비용은 절반이다.</li>
                    <li><strong>Exploration</strong>은 여전히 사람이 정한 noise에 의존한다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The loop is that of DDPG. The numbered lines are the ones that changed or need care.
                </p>}
                ko={<p>
                    전체 흐름은 DDPG와 같다. 달라졌거나 주의할 줄에 번호를 붙였다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Take the target actor&apos;s action, add clipped noise, and clip again to the valid range. Without the second clip the critic would be evaluated at actions it never sees.</li>
                    <li>Use the smaller estimate, separately for each transition. Taking the minimum of two batch averages is a
                        mistake that leaves most of the bias.</li>
                    <li>Both critics regress on the same <InlineMath math="y"/>. They stay different because they started from
                        different weights.</li>
                    <li>Count critic updates, not environment steps. The target networks wait together with the actor.</li>
                    <li>The actor follows the first critic only. The minimum is needed in the target, where errors are fed back.</li>
                </ol>}
                ko={<ol>
                    <li>Target actor의 행동에 크기를 제한한 noise를 더하고 허용 범위로 다시 자른다. 두 번째로 자르지 않으면 본 적 없는
                        행동의 값을 critic에게 묻게 된다.</li>
                    <li>Transition마다 따로 작은 값을 고른다. Batch 평균을 먼저 구한 뒤 둘을 비교하면 편향이 거의 그대로 남는다.</li>
                    <li>두 critic은 같은 <InlineMath math="y"/>에 회귀한다. 초기 가중치가 달랐기 때문에 서로 다른 함수로 남는다.</li>
                    <li>환경 스텝이 아니라 critic의 갱신 횟수를 센다. Target network도 actor와 함께 기다린다.</li>
                    <li>Actor는 첫 번째 critic만 따른다. 작은 값을 고르는 일은 오차가 되먹임되는 target에서 필요하다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The task is the pendulum of the DDPG page. The right chart shows the bias defined above. It starts near +33,
                        outside the plotted range, because the untrained critic outputs about 0 while the untrained policy earns
                        about −33. Look at the part after the return has settled.
                    </p>
                    <p>
                        We ran every setting with six seeds. With all three changes, the bias over the last quarter of training lay
                        between −0.5 and 0. With <code>twin_critics</code> off it was positive on every seed, between 0.2 and 0.8.
                        With all three off (<code>policy_delay</code> 1 and <code>target_noise</code> 0 as well), which is DDPG, it was
                        between 0.4 and 1.3. Most of the difference comes from the second critic. Switching off only the delay or only
                        the smoothing left the bias at or slightly below zero.
                    </p>
                    <p>
                        The return at the end averages between −19 and −24 in all these settings. The pendulum is easy enough that DDPG solves it despite
                        its bias, and the settings can be told apart only by the error of the critic. The delay even costs time here:
                        with <code>policy_delay</code> 1 the return usually rises about 1,000 steps earlier, because the actor is
                        updated twice as often. The return can still
                        drop after the task is solved. With seed 1 this happens near step 7,000: the bias jumps at the same time,
                        and both recover within about 2,000 steps.
                    </p>
                </>}
                ko={<>
                    <p>
                        과제는 DDPG 페이지의 진자와 같다. 오른쪽 그래프가 위에서 정의한 편향이다. 처음 값은 +33 정도라서 그래프 범위를
                        벗어난다. 학습하지 않은 critic은 0에 가까운 값을 내는데, 학습하지 않은 정책이 얻는 값은 −33쯤이기 때문이다. Return이
                        자리를 잡은 뒤의 구간을 보면 된다.
                    </p>
                    <p>
                        설정마다 seed 여섯 개로 돌렸다. 세 가지를 모두 켜면 학습의 마지막 1/4 구간에서 편향이 −0.5와 0 사이였다.{" "}
                        <code>twin_critics</code>를 끄면 모든 seed에서 양수였고 0.2와 0.8 사이였다. <code>policy_delay</code>를 1로,{" "}
                        <code>target_noise</code>를 0으로 두어 셋을 다 끄면 DDPG가 되는데, 이때는 0.4와 1.3 사이였다. 차이의 대부분은 두 번째
                        critic에서 온다. 지연이나 smoothing만 하나씩 끄면 편향은 0이거나 그보다 조금 낮았다.
                    </p>
                    <p>
                        학습이 끝날 무렵의 평균 return은 어느 설정에서나 −19와 −24 사이다. 진자는 쉬운 과제라서 DDPG도 편향이 있는 채로 풀어낸다. 그래서
                        설정 사이의 차이는 critic의 오차에서만 드러난다. Delayed update는 여기서 오히려 시간이 더 걸린다.{" "}
                        <code>policy_delay</code>를 1로 두면 actor를 두 배로 자주 갱신하므로 return이 대체로 1,000스텝쯤 일찍 오른다. 과제를
                        푼 뒤에도 return이 떨어지는 일은 있다. Seed 1에서는 7,000스텝 근처에서 return이 떨어지면서 편향이 함께 뛰고, 둘 다
                        2,000스텝쯤 안에 회복한다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="td3"
                label={t("TD3 on pendulum swing-up", "진자 세우기를 배우는 TD3")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "twin_critics", values: [true, false]},
                    {name: "policy_delay", values: [1, 2]},
                    {name: "target_noise", values: [0, 0.2]},
                ]}
                charts={[
                    {
                        title: {en: "Return without noise", ko: "noise 없이 얻은 return"}, yRange: [-180, 0],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Critic bias", ko: "critic의 편향"}, yRange: [-3, 5], smooth: 5,
                        series: [{metric: "bias", label: {en: "predicted minus observed", ko: "예측 − 실제"}}],
                        marks: [{y: 0, label: {en: "no bias", ko: "편향 없음"}}],
                    },
                ]}
                scene={({frame}) => <SwingUpScene poses={frame.arrays.poses} policy={frame.arrays.policy}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The bias is computed by <code>evaluate_pendulum</code> in <code>common.py</code>. The noise levels, the clipping
                    range, and the delay are those of the paper. The networks are smaller, the step size is 0.003 instead of 0.001,{" "}
                    <InlineMath math="\tau"/> is 0.01 instead of 0.005, and <InlineMath math="\gamma"/> is 0.98 instead of 0.99.
                </p>}
                ko={<p>
                    편향은 <code>common.py</code>의 <code>evaluate_pendulum</code>이 계산한다. Noise의 크기와 제한 범위, 지연 횟수는 논문과
                    같다. 신경망은 더 작고, step size는 0.001 대신 0.003, <InlineMath math="\tau"/>는 0.005 대신 0.01,{" "}
                    <InlineMath math="\gamma"/>는 0.99 대신 0.98이다.
                </p>}
            />
            <Source section="continuous" slug="td3" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    S. Fujimoto, H. van Hoof, D. Meger,{" "}
                    <a href="https://arxiv.org/abs/1802.09477" target="_blank" rel="noopener noreferrer">
                        <em>Addressing Function Approximation Error in Actor-Critic Methods</em></a>, ICML 2018.
                </li>
                <li>
                    T. P. Lillicrap et al.,{" "}
                    <a href="https://arxiv.org/abs/1509.02971" target="_blank" rel="noopener noreferrer">
                        <em>Continuous control with deep reinforcement learning</em></a>, ICLR 2016.
                </li>
                <li>
                    H. van Hasselt, A. Guez, D. Silver,{" "}
                    <a href="https://doi.org/10.1609/aaai.v30i1.10295" target="_blank" rel="noopener noreferrer">
                        <em>Deep Reinforcement Learning with Double Q-Learning</em></a>, AAAI 2016.
                </li>
            </ul>
        </>
    )
}

export default Td3Page
