import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {SwingUpScene} from "../../components/lab/scenes_continuous";
import python from "../../../../python/rl/continuous/ddpg.py?raw";
import typescript from "../../libs/rl/algorithms/continuous/ddpg.ts?raw";

const PSEUDOCODE = `theta, w = random weights;  theta' = theta;  w' = w;  D = empty replay buffer
for each environment step:
    a = clip(mu(s; theta) + noise, -1, 1)                                    # 1
    s', r, terminated = environment(s, a)
    store (s, a, r, s', terminated) in D                                     # 2
    sample a random minibatch from D
    y = r + gamma * (1 - terminated) * Q(s', mu(s'; theta'); w')             # 3
    one Adam step on w for the mean of (Q(s, a; w) - y)^2                    # 4
    one Adam step on theta for the mean of -Q(s, mu(s; theta); w)            # 5
    theta' = tau * theta + (1 - tau) * theta'                                # 6
    w'     = tau * w     + (1 - tau) * w'`

const DdpgPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Deep Deterministic Policy Gradient (Lillicrap et al., 2016) applies the replay buffer and target network of DQN
                    to real-valued actions. One network, the critic, learns <InlineMath math="Q(s, a)"/>. A second one, the actor,
                    outputs a single action and is trained by differentiating the critic. In the demo it learns to swing a pendulum
                    up with a motor that is too weak to lift it directly.
                </p>}
                ko={<p>
                    Deep Deterministic Policy Gradient(DDPG, Lillicrap et al., 2016)는 DQN의 replay buffer와 target network를 실수 행동에
                    적용한다. 신경망 하나는 critic으로 <InlineMath math="Q(s, a)"/>를 배운다. 다른 하나는 actor로, 행동 하나를 내놓고
                    critic을 미분한 값으로 학습한다. 데모에서는 모터의 힘이 약해 진자를 곧장 들어 올릴 수 없는 상황에서, 진자를 흔들어
                    세우는 법을 배운다.
                </p>}
            />

            <h2>{t("The Deterministic Policy Gradient", "Deterministic policy gradient")}</h2>
            <T
                en={<>
                    <p>
                        Let <InlineMath math="\mu_\theta"/> be a policy that returns one action for each state. Its quality is the
                        expected discounted return from the start distribution. Silver et al. (2014) showed that the gradient of
                        this quantity has a simple form:
                    </p>
                    <BlockMath math="\begin{gathered} J(\theta) = \int_{\mathcal{S}} p_0(s)\, V^{\mu_\theta}(s)\, ds \\[4pt] \nabla_\theta J(\theta) = \int_{\mathcal{S}} \rho^{\mu}(s)\, \nabla_\theta\, \mu_\theta(s)\, \nabla_a Q^{\mu}(s, a)\big|_{a = \mu_\theta(s)}\, ds \end{gathered}"/>
                    <Terms items={[
                        ["J(\\theta)", "expected discounted return of the policy"],
                        ["p_0(s)", "density of the initial state"],
                        ["V^{\\mu}, Q^{\\mu}", "true values when the policy is followed"],
                        ["\\mu_\\theta(s)", <><strong>new term</strong>: the action chosen in state s, without randomness</>],
                        ["\\theta", "weights of the policy"],
                        ["\\rho^{\\mu}(s)", <>discounted visiting density, the sum over t of <InlineMath math="\gamma^t"/> times the density of being in s at step t</>],
                        ["\\nabla_a Q^{\\mu}", <><strong>new term</strong>: slope of the action value with respect to the action</>],
                        ["\\nabla_\\theta \\mu_\\theta(s)", "Jacobian of the action with respect to the weights (weights by action dimensions)"],
                    ]}/>
                    <p>
                        Two effects of <InlineMath math="\theta"/> could appear in this gradient: the policy changes the action, and
                        through it the states that are visited later. The formula contains no derivative of{" "}
                        <InlineMath math="\rho^\mu"/>. The second effect is already contained in <InlineMath math="Q^\mu"/>, as the
                        derivation below shows. Compared with the gradient for stochastic policies there is no average over actions
                        and no <InlineMath math="\log \pi"/>.
                    </p>
                    <p>
                        The theorem needs regularity. The state space is compact, the transition <em>density</em>{" "}
                        <InlineMath math="p(s' \mid s, a)"/>, the reward, the policy, and their first derivatives are continuous, and
                        densities, rewards, and their action derivatives are bounded. The pendulum has deterministic dynamics and
                        therefore no transition density, and ReLU networks have kinks. The theorem explains the method and does not
                        literally cover this demo.
                    </p>
                </>}
                ko={<>
                    <p>
                        상태마다 행동 하나를 돌려주는 정책 <InlineMath math="\mu_\theta"/>를 생각하자. 이 정책의 성능은 초기 상태 분포에서
                        출발해 얻는 discounted return의 기댓값이다. Silver et al.(2014)은 이 값의 기울기가 다음처럼 간단하다는 것을 보였다.
                    </p>
                    <BlockMath math="\begin{gathered} J(\theta) = \int_{\mathcal{S}} p_0(s)\, V^{\mu_\theta}(s)\, ds \\[4pt] \nabla_\theta J(\theta) = \int_{\mathcal{S}} \rho^{\mu}(s)\, \nabla_\theta\, \mu_\theta(s)\, \nabla_a Q^{\mu}(s, a)\big|_{a = \mu_\theta(s)}\, ds \end{gathered}"/>
                    <Terms items={[
                        ["J(\\theta)", "정책이 얻는 discounted return의 기댓값"],
                        ["p_0(s)", "초기 상태의 확률밀도"],
                        ["V^{\\mu}, Q^{\\mu}", "이 정책을 따를 때의 true value"],
                        ["\\mu_\\theta(s)", <><strong>새로 추가된 항</strong>. 상태 s에서 무작위성 없이 고르는 행동</>],
                        ["\\theta", "정책의 가중치"],
                        ["\\rho^{\\mu}(s)", <>discount를 적용한 방문 밀도. t번째 스텝에 s에 있을 밀도에 <InlineMath math="\gamma^t"/>을 곱해 모든 t에 대해 더한 값</>],
                        ["\\nabla_a Q^{\\mu}", <><strong>새로 추가된 항</strong>. 행동에 대한 action value의 기울기</>],
                        ["\\nabla_\\theta \\mu_\\theta(s)", "가중치에 대한 행동의 Jacobian(가중치 수 x 행동 차원)"],
                    ]}/>
                    <p>
                        <InlineMath math="\theta"/>를 바꾸면 행동이 바뀌고, 그 때문에 나중에 방문하는 상태도 바뀐다. 그런데 이 식에는{" "}
                        <InlineMath math="\rho^\mu"/>의 미분이 없다. 방문하는 상태가 바뀌는 효과는 <InlineMath math="Q^\mu"/>에 이미 들어
                        있기 때문이다. 아래 유도에서 확인할 수 있다. Stochastic policy의 기울기와 비교하면 행동에 대한 평균도,{" "}
                        <InlineMath math="\log \pi"/>도 나오지 않는다.
                    </p>
                    <p>
                        이 정리에는 조건이 있다. 상태 공간이 compact하고, transition <em>density</em> <InlineMath math="p(s' \mid s, a)"/>와 보상,
                        정책, 그리고 이들의 일차 미분이 연속이어야 한다. 밀도와 보상, 그리고 행동에 대한 이들의 미분은 유계여야 한다. 진자의
                        운동은 deterministic해서 transition density가 없고, ReLU 신경망에는 꺾이는 점이 있다. 정리는 이 방법이 왜 나왔는지를 설명해 주지만,
                        엄밀히 말하면 이 데모에 그대로 적용되지는 않는다.
                    </p>
                </>}
            />
            <Proof title={t("Derivation of the theorem", "정리의 유도")}>
                <T
                    en={<>
                        <p>
                            Assume the conditions above and <InlineMath math="\gamma < 1"/>. They allow derivatives and integrals to
                            be exchanged.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Because the policy is deterministic,{" "}
                            <InlineMath math="V^\mu(s) = Q^\mu(s, \mu_\theta(s))"/>. Write out one step and differentiate. The weights
                            enter through the action and through the value of the next state:
                        </p>
                        <BlockMath math="\begin{gathered} V^\mu(s) = r(s, \mu_\theta(s)) + \gamma \int p(s' \mid s, \mu_\theta(s))\, V^\mu(s')\, ds' \\[4pt] \nabla_\theta V^\mu(s) = \underbrace{\nabla_\theta \mu_\theta(s)\, \nabla_a Q^\mu(s, a)\big|_{a = \mu_\theta(s)}}_{g(s)} + \gamma \int p(s' \mid s, \mu_\theta(s))\, \nabla_\theta V^\mu(s')\, ds' \end{gathered}"/>
                        <Terms items={[
                            ["r(s, a)", "expected reward"],
                            ["p(s' \\mid s, a)", "transition density"],
                            ["\\gamma", "discount factor"],
                            ["V^\\mu, Q^\\mu", "values of the policy"],
                            ["g(s)", "effect of changing only the action taken in s"],
                        ]}/>
                        <p>
                            The derivatives of <InlineMath math="r"/> and <InlineMath math="p"/> with respect to the action were
                            collected into <InlineMath math="\nabla_a Q^\mu = \nabla_a \big(r + \gamma \int p\, V^\mu\big)"/>.
                        </p>
                        <p>
                            <strong>Step 2.</strong> The same expression holds for <InlineMath math="\nabla_\theta V^\mu(s')"/>.
                            Substituting it <InlineMath math="n"/> times leaves a remainder of order{" "}
                            <InlineMath math="\gamma^n"/>, which vanishes because the gradient is bounded:
                        </p>
                        <BlockMath math="\nabla_\theta V^\mu(s) = \sum_{t=0}^{\infty} \gamma^t \int p_t(s \to x)\, g(x)\, dx"/>
                        <Terms items={[
                            ["p_t(s \\to x)", "density of being in x after t steps of the policy, starting in s"],
                            ["g(x)", "effect of changing the action in x, defined in step 1"],
                            ["\\gamma^t", "discount after t steps"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> Integrate over the start distribution, exchange the order of integration, and
                            define <InlineMath math="\rho^\mu(x) = \sum_t \gamma^t \int p_0(s)\, p_t(s \to x)\, ds"/>. This gives{" "}
                            <InlineMath math="\nabla_\theta J = \int \rho^\mu(x)\, g(x)\, dx"/>, which is the stated formula.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            위의 조건과 <InlineMath math="\gamma < 1"/>을 가정한다. 그러면 미분과 적분의 순서를 바꿀 수 있다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 정책이 deterministic하므로 <InlineMath math="V^\mu(s) = Q^\mu(s, \mu_\theta(s))"/>이다. 한
                            스텝을 풀어 쓰고 미분한다. 가중치는 행동과 다음 상태의 value, 두 곳을 통해 영향을 준다.
                        </p>
                        <BlockMath math="\begin{gathered} V^\mu(s) = r(s, \mu_\theta(s)) + \gamma \int p(s' \mid s, \mu_\theta(s))\, V^\mu(s')\, ds' \\[4pt] \nabla_\theta V^\mu(s) = \underbrace{\nabla_\theta \mu_\theta(s)\, \nabla_a Q^\mu(s, a)\big|_{a = \mu_\theta(s)}}_{g(s)} + \gamma \int p(s' \mid s, \mu_\theta(s))\, \nabla_\theta V^\mu(s')\, ds' \end{gathered}"/>
                        <Terms items={[
                            ["r(s, a)", "보상의 기댓값"],
                            ["p(s' \\mid s, a)", "transition density"],
                            ["\\gamma", "discount factor"],
                            ["V^\\mu, Q^\\mu", "이 정책의 value"],
                            ["g(s)", "s에서 하는 행동만 바꿨을 때의 효과"],
                        ]}/>
                        <p>
                            행동에 대한 <InlineMath math="r"/>과 <InlineMath math="p"/>의 미분은{" "}
                            <InlineMath math="\nabla_a Q^\mu = \nabla_a \big(r + \gamma \int p\, V^\mu\big)"/>로 묶었다.
                        </p>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="\nabla_\theta V^\mu(s')"/>에도 같은 식이 성립한다. 이 식을{" "}
                            <InlineMath math="n"/>번 대입하면 <InlineMath math="\gamma^n"/>에 비례하는 나머지가 남는다. 기울기가
                            유계이므로 이 나머지는 0으로 간다.
                        </p>
                        <BlockMath math="\nabla_\theta V^\mu(s) = \sum_{t=0}^{\infty} \gamma^t \int p_t(s \to x)\, g(x)\, dx"/>
                        <Terms items={[
                            ["p_t(s \\to x)", "s에서 출발해 정책을 t스텝 따른 뒤 x에 있을 밀도"],
                            ["g(x)", "1단계에서 정의한, x에서 하는 행동을 바꾼 효과"],
                            ["\\gamma^t", "t스텝 뒤의 discount"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 초기 상태 분포로 적분하고 적분 순서를 바꾼다.{" "}
                            <InlineMath math="\rho^\mu(x) = \sum_t \gamma^t \int p_0(s)\, p_t(s \to x)\, ds"/>로 정의하면{" "}
                            <InlineMath math="\nabla_\theta J = \int \rho^\mu(x)\, g(x)\, dx"/>가 되고, 이것이 정리의 식이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Actor, Critic, and Soft Target Updates", "Actor, critic, soft target update")}</h2>
            <T
                en={<>
                    <p>
                        The true <InlineMath math="Q^\mu"/> is unknown, so a network <InlineMath math="Q_w"/> takes its place. It is
                        fitted by regression as in DQN. The maximum over next actions is replaced by the output of a target actor:
                    </p>
                    <BlockMath math="\begin{gathered} y = r + \gamma\,(1 - d)\; Q_{w'}\big(s', \mu_{\theta'}(s')\big) \\[4pt] L(w) = \mathbb{E}_{D}\big[(Q_w(s, a) - y)^2\big], \qquad L(\theta) = -\,\mathbb{E}_{s \sim D}\big[Q_w(s, \mu_\theta(s))\big] \end{gathered}"/>
                    <Terms items={[
                        ["y", "regression target, treated as a constant"],
                        ["w, \\theta", "weights of the critic and the actor"],
                        ["w', \\theta'", <><strong>new term</strong>: weights of the target critic and the target actor</>],
                        ["d", "1 if the episode truly ended at s', otherwise 0"],
                        ["D", "replay buffer"],
                        ["r, \\gamma", "reward and discount factor"],
                        ["L(w), L(\\theta)", "losses of the critic and the actor"],
                    ]}/>
                    <p>
                        Differentiating <InlineMath math="L(\theta)"/> by the chain rule gives minus{" "}
                        <InlineMath math="\nabla_\theta \mu_\theta(s)\, \nabla_a Q_w(s, a)"/>, the expression from the theorem. Two
                        things differ from it. The slope comes from <InlineMath math="Q_w"/> and not from{" "}
                        <InlineMath math="Q^\mu"/>. The states come from the buffer, so they follow the distribution of older, noisy
                        policies and not <InlineMath math="\rho^\mu"/>. The result is a useful direction, but it is not an unbiased
                        gradient of <InlineMath math="J"/>.
                    </p>
                    <p>
                        DQN copies the weights to the target network periodically. DDPG moves the targets a little at every
                        update:
                    </p>
                    <BlockMath math="w' \leftarrow \tau\, w + (1 - \tau)\, w', \qquad \theta' \leftarrow \tau\, \theta + (1 - \tau)\, \theta'"/>
                    <Terms items={[
                        ["\\tau", <><strong>new term</strong>: fraction mixed in per update, between 0 and 1</>],
                        ["w, \\theta", "trained weights"],
                        ["w', \\theta'", "target weights, an exponential average of the trained ones"],
                    ]}/>
                    <p>
                        The average has a time constant of about <InlineMath math="1/\tau"/> updates. The target then has no jumps, but it lags.
                        A small <InlineMath math="\tau"/> slows learning, because reward information travels through the target
                        network. With <InlineMath math="\tau = 1"/> the targets are the trained networks themselves.
                    </p>
                </>}
                ko={<>
                    <p>
                        실제 value <InlineMath math="Q^\mu"/>는 알 수 없으므로 신경망 <InlineMath math="Q_w"/>로 대신한다. DQN처럼 회귀로
                        학습하되, 다음 행동에 대한 최댓값 자리에는 target actor의 출력을 넣는다.
                    </p>
                    <BlockMath math="\begin{gathered} y = r + \gamma\,(1 - d)\; Q_{w'}\big(s', \mu_{\theta'}(s')\big) \\[4pt] L(w) = \mathbb{E}_{D}\big[(Q_w(s, a) - y)^2\big], \qquad L(\theta) = -\,\mathbb{E}_{s \sim D}\big[Q_w(s, \mu_\theta(s))\big] \end{gathered}"/>
                    <Terms items={[
                        ["y", "회귀의 target. 상수로 본다"],
                        ["w, \\theta", "critic과 actor의 가중치"],
                        ["w', \\theta'", <><strong>새로 추가된 항</strong>. target critic과 target actor의 가중치</>],
                        ["d", "s'에서 episode가 정말로 끝났으면 1, 아니면 0"],
                        ["D", "replay buffer"],
                        ["r, \\gamma", "보상과 discount factor"],
                        ["L(w), L(\\theta)", "critic과 actor의 손실"],
                    ]}/>
                    <p>
                        <InlineMath math="L(\theta)"/>를 chain rule로 미분하면 정리에 나온{" "}
                        <InlineMath math="\nabla_\theta \mu_\theta(s)\, \nabla_a Q_w(s, a)"/>에 음의 부호가 붙은 식이 된다. 다만 정리와
                        다른 점이 둘 있다. 기울기를 <InlineMath math="Q^\mu"/>가 아니라 <InlineMath math="Q_w"/>에서 얻는다. 또 상태를
                        buffer에서 뽑으므로, 그 분포는 <InlineMath math="\rho^\mu"/>가 아니라 noise를 섞어 행동하던 예전 정책들의 분포다. 쓸
                        만한 방향이기는 하지만 <InlineMath math="J"/>의 unbiased 기울기는 아니다.
                    </p>
                    <p>
                        DQN은 가끔 한 번씩 가중치를 target network에 복사한다. DDPG는 갱신할 때마다 target을 조금씩 옮긴다.
                    </p>
                    <BlockMath math="w' \leftarrow \tau\, w + (1 - \tau)\, w', \qquad \theta' \leftarrow \tau\, \theta + (1 - \tau)\, \theta'"/>
                    <Terms items={[
                        ["\\tau", <><strong>새로 추가된 항</strong>. 갱신할 때마다 섞는 비율. 0과 1 사이의 값이다</>],
                        ["w, \\theta", "학습하는 가중치"],
                        ["w', \\theta'", "target의 가중치. 학습하는 가중치의 exponential moving average다"],
                    ]}/>
                    <p>
                        이 평균에는 최근 <InlineMath math="1/\tau"/>번 정도의 갱신이 반영된다. Target이 갑자기 튀지 않는 대신 뒤처진다.
                        보상 정보는 target network를 거쳐 퍼지므로 <InlineMath math="\tau"/>가 작으면 학습이 느려진다.{" "}
                        <InlineMath math="\tau = 1"/>이면 학습하는 신경망을 그대로 target으로 쓰는 것과 같다.
                    </p>
                </>}
            />

            <h2>{t("Exploration Noise", "Exploration noise")}</h2>
            <T
                en={<>
                    <p>
                        A deterministic policy always takes the same action in a given state. DDPG explores by adding noise to the action during
                        training. This is allowed because the critic is learned off-policy: the target uses{" "}
                        <InlineMath math="\mu_{\theta'}(s')"/>, whatever the action in the buffer was. The paper used
                        Ornstein-Uhlenbeck noise, whose consecutive values are correlated:
                    </p>
                    <BlockMath math="a_t = \operatorname{clip}\big(\mu_\theta(s_t) + n_t,\, -1,\, 1\big), \qquad n_t = (1 - \kappa)\, n_{t-1} + c\,\varepsilon_t"/>
                    <Terms items={[
                        ["a_t", "action sent to the environment, scaled to [-1, 1]"],
                        ["n_t", <><strong>new term</strong>: exploration noise, set to 0 when an episode starts</>],
                        ["\\kappa", "pull toward zero per step, 0.15 as in the paper"],
                        ["\\varepsilon_t", "independent standard normal number"],
                        ["c", <>step of the noise. The code sets <InlineMath math="c = \sigma \sqrt{1 - (1-\kappa)^2}"/>, so the long-run standard deviation is <InlineMath math="\sigma"/></>],
                    ]}/>
                    <p>
                        Setting <InlineMath math="\kappa = 1"/> gives independent Gaussian noise. Correlated noise pushes a joint in
                        one direction for several steps, about <InlineMath math="1/\kappa \approx 7"/> here, which moves a heavy
                        mechanism further than pushes that cancel. The authors of TD3 compared the two on their benchmark tasks and
                        report no benefit from the correlated kind.
                    </p>
                </>}
                ko={<>
                    <p>
                        Deterministic policy는 스스로 다른 행동을 해 보지 않는다. 그래서 DDPG는 학습하는 동안 행동에 noise를 더해 exploration을 한다. Critic을
                        off-policy로 배우기 때문에 이렇게 해도 된다. Buffer에 든 행동이 무엇이든 target에는{" "}
                        <InlineMath math="\mu_{\theta'}(s')"/>를 쓴다. 논문은 이웃한 값끼리 상관이 있는 Ornstein-Uhlenbeck noise를 썼다.
                    </p>
                    <BlockMath math="a_t = \operatorname{clip}\big(\mu_\theta(s_t) + n_t,\, -1,\, 1\big), \qquad n_t = (1 - \kappa)\, n_{t-1} + c\,\varepsilon_t"/>
                    <Terms items={[
                        ["a_t", "환경에 보내는 행동. [-1, 1]로 맞춘 값이다"],
                        ["n_t", <><strong>새로 추가된 항</strong>. exploration noise. Episode를 시작할 때 0으로 되돌린다</>],
                        ["\\kappa", "스텝마다 0으로 되돌아가는 비율. 논문처럼 0.15를 쓴다"],
                        ["\\varepsilon_t", "서로 독립인 표준정규 난수"],
                        ["c", <>noise가 한 스텝에 변하는 크기. 코드는 <InlineMath math="c = \sigma \sqrt{1 - (1-\kappa)^2}"/>로 두어 장기적인 표준편차가 <InlineMath math="\sigma"/>가 되게 한다</>],
                    ]}/>
                    <p>
                        <InlineMath math="\kappa = 1"/>이면 서로 독립인 Gaussian noise가 된다. 상관이 있는 noise는 관절을 여러 스텝 동안 같은
                        방향으로 민다. 여기서는 <InlineMath math="1/\kappa \approx 7"/>스텝 정도다. 그래서 방향이 매번 바뀌어 상쇄되는
                        noise보다 무거운 기구를 멀리 움직인다. TD3의 저자들은 벤치마크 과제에서 두 noise를 비교했고, 상관이 있는 쪽이 더
                        낫지는 않았다고 보고했다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No convergence guarantee.</strong> The theorem concerns the exact gradient with the true critic. With
                        two networks trained against each other on off-policy data, performance can oscillate or collapse.</li>
                    <li><strong>The critic tends to overestimate.</strong> The actor moves toward actions that the critic rates too
                        highly. The TD3 page measures this effect and reduces it.</li>
                    <li><strong>Data efficiency.</strong> Every transition can be used many times, and one update follows every
                        environment step.</li>
                    <li><strong>Local search.</strong> The actor follows the slope of <InlineMath math="Q_w"/> and can stay on a
                        poor local maximum.</li>
                    <li><strong>Cost per update</strong> with batch size <InlineMath math="B"/>: one critic regression and one pass
                        through both networks and back for the actor, that is <InlineMath math="O(B\,|w| + B\,|\theta|)"/>. The cost
                        of choosing an action does not grow exponentially with the number of joints.</li>
                </ul>}
                ko={<ul>
                    <li><strong>수렴이 보장되지 않는다.</strong> 정리는 실제 value를 알 때의 정확한 기울기에 관한 것이다. Off-policy
                        데이터로 두 신경망이 서로를 기준 삼아 학습하면 성능이 진동하거나 무너질 수 있다.</li>
                    <li><strong>Critic이 overestimation을 일으키는 경향이 있다.</strong> Actor는 critic이 지나치게 높게 매긴 행동 쪽으로 움직인다. TD3
                        페이지에서 이 현상을 측정하고 줄인다.</li>
                    <li><strong>데이터를 아껴 쓴다.</strong> Transition 하나를 여러 번 쓸 수 있고, 환경을 한 스텝 진행할 때마다 한 번씩
                        갱신한다.</li>
                    <li><strong>Local search다.</strong> Actor는 <InlineMath math="Q_w"/>의 기울기를 따르므로 좋지 않은 local maximum에 머무를
                        수 있다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 batch 크기가 <InlineMath math="B"/>일 때{" "}
                        <InlineMath math="O(B\,|w| + B\,|\theta|)"/>다. Critic을 한 번 회귀하고, actor를 위해 두 신경망을 forward pass와 backward pass로
                        한 번씩 지난다. 행동을 고르는 비용이 관절 수에 따라 지수적으로 늘지 않는다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Four networks and one buffer. The first 1,000 steps use uniformly random actions so that the critic sees varied
                    data before the first update.
                </p>}
                ko={<p>
                    신경망 네 개와 buffer 하나를 쓴다. 처음 1,000스텝에는 균등하게 뽑은 무작위 행동을 한다. 첫 갱신 전에 critic이 볼 데이터를
                    다양하게 모으기 위해서다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Act with the current actor plus noise, and clip to the valid range. Store the clipped action, since that is
                        the one the environment executed.</li>
                    <li>Store true termination only. The pendulum never terminates, so its time limit of 200 steps must not set the
                        flag.</li>
                    <li>Both networks in the target are target networks. Using the trained actor here is a common slip.</li>
                    <li>Regress the critic on the actions that were taken.</li>
                    <li>Now the action comes from the actor and the critic&apos;s weights stay fixed. The sign is negative because the
                        optimizer minimizes. An optimizer that also updates <InlineMath math="w"/> here would train the critic to output large values.</li>
                    <li>Move both targets by the fraction <InlineMath math="\tau"/>.</li>
                </ol>}
                ko={<ol>
                    <li>현재 actor의 출력에 noise를 더하고 허용 범위로 자른다. 환경이 실제로 실행한 것은 잘린 행동이므로 buffer에도 그 값을
                        저장한다.</li>
                    <li>진짜 종료만 기록한다. 진자는 종료하는 일이 없으므로, 200스텝의 시간 제한에 걸렸다고 종료로 표시하면 안 된다.</li>
                    <li>Target에 쓰는 신경망은 둘 다 target network다. 여기에 학습 중인 actor를 넣는 실수가 흔하다.</li>
                    <li>실제로 한 행동에 대해 critic을 회귀한다.</li>
                    <li>이번에는 행동이 actor에서 나오고 critic의 가중치는 고정한다. Optimizer가 최소화를 하므로 부호가 음수다. 이때{" "}
                        <InlineMath math="w"/>까지 함께 갱신하면 critic은 무조건 큰 값을 내놓도록 배운다.</li>
                    <li>두 target을 <InlineMath math="\tau"/>의 비율만큼 옮긴다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The motor gives at most 2 N·m, and holding the pendulum horizontal would take 5 N·m. It has to swing back and
                        forth to gain energy. The reward is a penalty for the angle, the speed, and the torque. Every 200 steps the
                        actor is evaluated without noise from four fixed starting states. The map shows its torque for every angle
                        and angular velocity, and the black line is the path of the latest swing-up.
                    </p>
                    <p>
                        The return of the untrained actor is about −133. With the default settings it rose above −30 after 2,600 to
                        4,400 steps on all eight seeds we ran, and every run ended between −19 and −21. The second chart compares the critic&apos;s average
                        prediction with the discounted return that was then observed. After learning, the prediction stayed too high
                        by 0.6 to 1.6 on all eight seeds.
                    </p>
                    <p>
                        Set <code>tau</code> to 1 to remove the target networks. The return then keeps oscillating, and no seed held
                        the solution at the end of the run. With 0.001, the value used in the paper for far longer runs, the critic
                        lags so much that 12,000 steps are not enough. Turning the noise off does little here: all five seeds still
                        learned, because the random warmup and the random starting angles already visit the whole state space. The
                        two kinds of noise also gave similar curves. Tasks with sparse rewards are more sensitive to these settings.
                    </p>
                </>}
                ko={<>
                    <p>
                        모터가 내는 토크는 최대 2 N·m인데, 진자를 수평으로 들고 있는 데만 5 N·m가 필요하다. 그래서 앞뒤로 흔들어 에너지를
                        모아야 한다. 보상은 각도, 속도, 토크에 대한 penalty다. 200스텝마다 noise를 끄고 정해진 네 상태에서 출발해 actor를
                        평가한다. 지도는 각도와 각속도에 따라 actor가 내는 토크를 색으로 나타내고, 검은 선은 가장 최근에 진자가 움직인
                        경로다.
                    </p>
                    <p>
                        학습하기 전의 return은 약 −133이다. 기본 설정으로 seed 여덟 개를 돌렸을 때 모두 2,600~4,400스텝에서 −30을 넘었고,
                        학습이 끝날 때는 −19와 −21 사이였다. 두 번째 그래프는 critic이 예측한 값의 평균과 그 뒤 실제로 얻은 discounted return을 비교한다. 다
                        배운 뒤에도 여덟 seed 모두 예측이 0.6~1.6만큼 높았다.
                    </p>
                    <p>
                        <code>tau</code>를 1로 두면 target network가 없는 것과 같다. 이때는 return이 계속 진동했고, 끝까지 진자를 세운 seed가
                        하나도 없었다. 0.001은 논문이 훨씬 긴 학습에 쓴 값이다. 여기서는 critic이 너무 뒤처져서 12,000스텝으로는 모자란다.
                        반면 noise는 꺼도 별 차이가 없었다. 다섯 seed 모두 학습에 성공했다. 처음의 무작위 행동과 무작위 출발 각도만으로도 상태
                        공간 전체를 돌아보기 때문이다. 두 가지 noise의 학습 곡선도 비슷했다. 보상이 드물게 주어지는 과제에서는 사정이 다르다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="ddpg"
                label={t("DDPG on pendulum swing-up", "진자 세우기를 배우는 DDPG")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "tau", values: [0.001, 0.01, 1]},
                    {name: "noise", values: [0, 0.1, 0.5]},
                    {name: "noise_kind", values: ["gaussian", "ou"]},
                ]}
                charts={[
                    {
                        title: {en: "Return without noise", ko: "noise 없이 얻은 return"}, yRange: [-180, 0],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Critic and observed return", ko: "critic의 예측과 실제 return"}, yRange: [-45, 5],
                        series: [
                            {metric: "predicted", label: {en: "predicted Q", ko: "예측한 Q"}},
                            {metric: "observed", label: {en: "observed discounted return", ko: "실제 discounted return"}},
                        ],
                    },
                ]}
                scene={({frame}) => <SwingUpScene poses={frame.arrays.poses} policy={frame.arrays.policy}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The evaluation and the pass through the fixed critic are in <code>common.py</code> and <code>common.ts</code>,
                    shared with TD3 and SAC. Compared with the paper, the networks are smaller (two layers of 32 units instead of 400
                    and 300), the action enters at the first layer of the critic, there is no batch normalization or weight decay, the
                    step sizes and <InlineMath math="\tau"/> are larger, and <InlineMath math="\gamma"/> is 0.98 instead of 0.99.
                </p>}
                ko={<p>
                    평가 코드와 고정한 critic을 통과하는 코드는 <code>common.py</code>와 <code>common.ts</code>에 있고 TD3, SAC와 함께 쓴다.
                    논문과 다른 점은 다음과 같다. 신경망이 작다(400과 300 대신 32개짜리 두 layer). 행동을 critic의 첫 layer에 넣는다. Batch
                    normalization과 weight decay를 쓰지 않는다. Step size와 <InlineMath math="\tau"/>가 크고,{" "}
                    <InlineMath math="\gamma"/>는 0.99 대신 0.98이다.
                </p>}
            />
            <Source section="continuous" slug="ddpg" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    T. P. Lillicrap et al.,{" "}
                    <a href="https://arxiv.org/abs/1509.02971" target="_blank" rel="noopener noreferrer">
                        <em>Continuous control with deep reinforcement learning</em></a>, ICLR 2016.
                </li>
                <li>
                    D. Silver, G. Lever, N. Heess, T. Degris, D. Wierstra, M. Riedmiller,{" "}
                    <a href="https://proceedings.mlr.press/v32/silver14.html" target="_blank" rel="noopener noreferrer">
                        <em>Deterministic Policy Gradient Algorithms</em></a>, ICML 2014.
                </li>
                <li>
                    S. Fujimoto, H. van Hoof, D. Meger,{" "}
                    <a href="https://arxiv.org/abs/1802.09477" target="_blank" rel="noopener noreferrer">
                        <em>Addressing Function Approximation Error in Actor-Critic Methods</em></a>, ICML 2018.
                </li>
            </ul>
        </>
    )
}

export default DdpgPage
