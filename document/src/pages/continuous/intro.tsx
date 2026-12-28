import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

// 행동 하나짜리 critic의 단면. 격자로 나눈 행동과 기울기를 따라 옮기는 행동을 비교한다.
const q = (a: number) => 0.9 * Math.exp(-((a - 0.37) ** 2) / 0.09) + 0.35 * Math.exp(-((a + 0.55) ** 2) / 0.12)
const slope = (a: number) => (q(a + 1e-4) - q(a - 1e-4)) / 2e-4
const px = (a: number) => 230 + a * 200
const py = (v: number) => 150 - v * 120

const CriticSlice = () => {
    const t = useTr()
    const curve = Array.from({length: 121}, (_, i) => -1 + i / 60)
    const bins = [-1, -0.5, 0, 0.5, 1]
    const steps = [0.02]
    for (let k = 0; k < 4; k++) steps.push(steps[k] + 0.055 * slope(steps[k]))
    return (
        <figure className="my-5">
            <svg viewBox="0 0 460 190" className="w-full h-auto block mx-auto" style={{maxWidth: 560}} role="img"
                 aria-label={t("critic value along one action dimension", "행동 한 차원을 따라 본 critic의 값")}>
                <line x1={px(-1)} x2={px(1)} y1="150" y2="150" stroke="var(--border)"/>
                {bins.map((a) => (
                    <g key={a}>
                        <line x1={px(a)} x2={px(a)} y1="150" y2={py(q(a))} stroke="var(--muted)" strokeDasharray="3 4"/>
                        <circle cx={px(a)} cy={py(q(a))} r="4.5" fill="var(--bg)" stroke="var(--muted)" strokeWidth="2"/>
                        <text x={px(a)} y="165" textAnchor="middle" fontSize="11" fill="var(--muted)">{a}</text>
                    </g>
                ))}
                <polyline points={curve.map((a) => `${px(a)},${py(q(a))}`).join(" ")} fill="none" stroke="var(--accent-2)"
                          strokeWidth="2.4"/>
                <polyline points={steps.map((a) => `${px(a)},${py(q(a)) - 9}`).join(" ")} fill="none" stroke="var(--accent)"
                          strokeWidth="1.8"/>
                {steps.map((a) => <circle key={a} cx={px(a)} cy={py(q(a)) - 9} r="3.5" fill="var(--accent)"/>)}
                <text x={px(-1)} y="24" fontSize="12" fill="var(--accent-2)">Q(s, a)</text>
                <text x="230" y="184" textAnchor="middle" fontSize="11" fill="var(--muted)">{t("action a", "행동 a")}</text>
            </svg>
            <figcaption className="text-sm text-muted text-center mt-1">
                {t("Open circles: five discrete actions. Filled dots: an action moved step by step along the slope of Q.",
                    "빈 원은 다섯 개로 나눈 이산 행동이고, 채운 점은 Q의 기울기를 따라 조금씩 옮긴 행동이다.")}
            </figcaption>
        </figure>
    )
}

const ContinuousIntro = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A motor takes a torque, a mobile robot takes a velocity, and a gripper takes a width. These commands are real
                    numbers. DQN cannot output them, because it compares one value per action. This section covers three methods that
                    keep the replay buffer and the learned Q function and replace the comparison with a second network.
                </p>}
                ko={<p>
                    모터는 토크를, 이동 로봇은 속도를, 그리퍼는 벌릴 폭을 명령으로 받는다. 모두 실수다. DQN은 행동마다 값을 하나씩 내놓고
                    비교하는 방법이라 이런 명령을 만들지 못한다. 이 대분류의 세 방법은 replay buffer와 학습한 Q 함수를 그대로 쓰면서, 행동을
                    비교하는 일을 두 번째 신경망에 맡긴다.
                </p>}
            />

            <h2>{t("Why the Maximum over Actions Fails", "행동에 대한 최댓값을 구하기 어려운 이유")}</h2>
            <T
                en={<>
                    <p>
                        Q-learning needs the largest Q value twice: to act, and to build the target of every transition in the
                        minibatch.
                    </p>
                    <BlockMath math="a = \operatorname*{arg\,max}_{a'} Q(s, a') \qquad y = r + \gamma \max_{a'} Q(s', a')"/>
                    <Terms items={[
                        ["Q(s, a)", "estimated return after taking action a in state s"],
                        ["a'", "candidate action, now any point of a continuous set"],
                        ["s, r, s'", "state, reward, and next state"],
                        ["y", "regression target of the critic"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        With a real-valued action the network takes <InlineMath math="a"/> as an input, and each maximum is a
                        nonconvex optimization problem. One update with a batch of 64 would have to solve 64 of them. Dividing each
                        action dimension into bins brings the enumeration back, but the number of combinations grows exponentially:
                        11 bins for each of the 7 joints of an arm give <InlineMath math="11^7 \approx 1.9 \times 10^7"/> actions. Bins also ignore the fact that neighbouring torques have similar effects, and the best action usually lies
                        between two of them.
                    </p>
                </>}
                ko={<>
                    <p>
                        Q-learning은 가장 큰 Q 값을 두 군데에서 쓴다. 행동을 고를 때, 그리고 minibatch에 든 transition마다 target을 만들 때다.
                    </p>
                    <BlockMath math="a = \operatorname*{arg\,max}_{a'} Q(s, a') \qquad y = r + \gamma \max_{a'} Q(s', a')"/>
                    <Terms items={[
                        ["Q(s, a)", "상태 s에서 행동 a를 한 뒤 얻을 return의 추정값"],
                        ["a'", "후보 행동. 여기서는 연속 집합의 아무 점이나 될 수 있다"],
                        ["s, r, s'", "상태, 보상, 다음 상태"],
                        ["y", "critic이 맞혀야 하는 회귀 target"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        행동이 실수이면 신경망은 <InlineMath math="a"/>를 입력으로 받고, 최댓값 하나를 구할 때마다 non-convex 최적화 문제를
                        풀어야 한다. Batch가 64이면 갱신 한 번에 이런 문제가 64개 나온다. 행동을 구간으로 나누면 다시 하나씩 비교할 수
                        있지만, 조합의 수가 차원에 따라 지수적으로 늘어난다. 7축 로봇 팔의 관절마다 구간을 11개 두면 행동은{" "}
                        <InlineMath math="11^7 \approx 1.9 \times 10^7"/>개가 된다. 게다가 비슷한 토크가 비슷한 결과를 낸다는 사실을 쓰지
                        못하고, 가장 좋은 행동은 대개 두 구간 사이에 있다.
                    </p>
                </>}
            />
            <CriticSlice/>

            <h2>{t("Differentiating the Critic", "Critic을 행동으로 미분하기")}</h2>
            <T
                en={<>
                    <p>
                        A network that takes the action as an input can be differentiated with respect to it. The slope tells in
                        which direction a slightly different command would have been better. A second network, the actor, is trained
                        to follow that slope, and its output takes the place of the maximum:
                    </p>
                    <BlockMath math="\mu_\theta(s) \approx \operatorname*{arg\,max}_{a} Q(s, a), \qquad \Delta\theta \propto \nabla_\theta\, \mu_\theta(s)\; \nabla_a Q(s, a)\big|_{a = \mu_\theta(s)}"/>
                    <Terms items={[
                        ["\\mu_\\theta(s)", "actor: a network that maps a state to an action"],
                        ["\\theta", "weights of the actor"],
                        ["\\nabla_a Q", "slope of the critic with respect to the action"],
                        ["\\nabla_\\theta \\mu_\\theta(s)", "how the action changes with the weights"],
                        ["\\Delta\\theta", "change of the weights in one update"],
                    ]}/>
                    <p>
                        The search is local, so the actor can settle on a local maximum of <InlineMath math="Q"/>, such as the left one
                        in the figure. It also follows the slope of the critic where the critic is wrong. Much of
                        this section deals with that second difficulty.
                    </p>
                </>}
                ko={<>
                    <p>
                        행동을 입력으로 받는 신경망은 행동으로 미분할 수 있다. 기울기는 명령을 어느 쪽으로 조금 바꾸면 더 나았을지를 알려
                        준다. 두 번째 신경망인 actor는 이 기울기를 따르도록 학습하고, actor의 출력이 최댓값을 주는 행동을 대신한다.
                    </p>
                    <BlockMath math="\mu_\theta(s) \approx \operatorname*{arg\,max}_{a} Q(s, a), \qquad \Delta\theta \propto \nabla_\theta\, \mu_\theta(s)\; \nabla_a Q(s, a)\big|_{a = \mu_\theta(s)}"/>
                    <Terms items={[
                        ["\\mu_\\theta(s)", "상태를 받아 행동을 내놓는 신경망인 actor"],
                        ["\\theta", "actor의 가중치"],
                        ["\\nabla_a Q", "행동에 대한 critic의 기울기"],
                        ["\\nabla_\\theta \\mu_\\theta(s)", "가중치를 바꿀 때 행동이 바뀌는 정도"],
                        ["\\Delta\\theta", "갱신 한 번에 가중치가 바뀌는 양"],
                    ]}/>
                    <p>
                        Actor는 지금 행동의 주변에서만 더 나은 쪽을 찾는다. 그래서 그림의 왼쪽처럼 <InlineMath math="Q"/>의 local maximum에 머무를 수 있다.
                        또 actor는 critic이 배운 것이면 무엇이든 따라 올라간다. Critic이 틀린 곳도 마찬가지다. 이 대분류의 내용은 상당 부분이
                        이 두 번째 어려움에 관한 것이다.
                    </p>
                </>}
            />

            <h2>{t("Two Ways to Estimate the Slope", "기울기를 추정하는 두 가지 방법")}</h2>
            <T
                en={<>
                    <p>
                        The common problem of the section is to find a policy with a large expected return when the actions form
                        a box <InlineMath math="[-1, 1]^m"/>, the environment is unknown, and past transitions may be reused.
                        Policy gradient methods can also handle such actions. They use the score function, which needs only the
                        value of the sampled action. The methods here differentiate a learned critic, which gives a slope at the
                        action itself.
                    </p>
                    <p>
                        A small calculation shows the difference in noise. Let <InlineMath math="Q(a) = -(a - 0.3)^2"/>, and let
                        the policy draw <InlineMath math="a = \mu + \sigma \epsilon"/> with <InlineMath math="\mu = 0"/>,{" "}
                        <InlineMath math="\sigma = 0.1"/> and standard normal <InlineMath math="\epsilon"/>. The derivative of
                        the expected value with respect to <InlineMath math="\mu"/> is <InlineMath math="-2(\mu - 0.3) = 0.6"/>.
                        Both estimators have this mean:
                    </p>
                </>}
                ko={<>
                    <p>
                        이 대분류의 공통 문제는 행동이 상자 <InlineMath math="[-1, 1]^m"/> 안의 벡터이고, 환경을 모르며, 지난 transition을 다시 쓸 수 있을 때 기대
                        return이 큰 정책을 찾는 것이다. Policy gradient 방법도 이런 행동을 다룰 수 있다. 이때는 score function을 쓰고, 뽑은 행동의 값만 있으면 된다. 여기서
                        다루는 방법은 학습한 critic을 미분해 그 행동에서의 기울기를 직접 얻는다.
                    </p>
                    <p>
                        간단한 계산으로 noise의 차이를 볼 수 있다. <InlineMath math="Q(a) = -(a - 0.3)^2"/>이고 정책은{" "}
                        <InlineMath math="a = \mu + \sigma \epsilon"/>으로 행동을 뽑는다. <InlineMath math="\mu = 0"/>,{" "}
                        <InlineMath math="\sigma = 0.1"/>이고 <InlineMath math="\epsilon"/>은 표준정규분포를 따른다. 기댓값을{" "}
                        <InlineMath math="\mu"/>로 미분하면 <InlineMath math="-2(\mu - 0.3) = 0.6"/>이다. 두 추정량의 평균은 모두 이 값이다.
                    </p>
                </>}
            />
            <BlockMath math="\hat g_{\text{score}} = \frac{\epsilon}{\sigma}\, Q(\mu + \sigma\epsilon), \qquad \hat g_{\text{path}} = \nabla_a Q(a)\big|_{a = \mu + \sigma\epsilon}"/>
            <Terms items={[
                ["\\hat g_{\\text{score}}", t("estimate with the score function of a Gaussian policy", "Gaussian 정책의 score function을 쓴 추정값")],
                ["\\hat g_{\\text{path}}", t("estimate that differentiates Q through the action", "행동을 통해 Q를 미분한 추정값")],
                ["\\mu, \\sigma", t("mean and standard deviation of the policy", "정책의 평균과 표준편차")],
                ["\\epsilon", t("standard normal noise", "표준정규분포의 noise")],
                ["Q", t("value of an action", "행동의 value")],
            ]}/>
            <T
                en={<>
                    <p>
                        In a simulation with two million samples, a single sample of the first estimator had a standard
                        deviation of 1.49, or 0.93 after subtracting the baseline <InlineMath math="Q(\mu)"/>. For the second it
                        was 0.20. To reach the same accuracy the first needs about <InlineMath math="(1.49/0.20)^2 \approx 55"/>{" "}
                        times as many samples. In higher dimensions the score function also collects the noise of all other
                        action components.
                    </p>
                    <p>
                        The price is bias. The second estimator is only as good as the slope of the critic. A critic can predict
                        values well and still have a wrong slope, because the regression never sees slopes. This is why the
                        pages of this section spend so much effort on the critic.
                    </p>
                </>}
                ko={<>
                    <p>
                        Sample 200만 개로 시뮬레이션하면 sample 하나의 표준편차가 첫 번째 추정량에서는 1.49이고, baseline <InlineMath math="Q(\mu)"/>를 빼면
                        0.93이다. 두 번째 추정량에서는 0.20이다. 정확도를 똑같이 맞추려면 첫 번째 방법에는 sample이 약{" "}
                        <InlineMath math="(1.49/0.20)^2 \approx 55"/>배 필요하다. 행동의 차원이 높으면 score function에는 다른 성분의 noise까지 모두
                        들어온다.
                    </p>
                    <p>
                        대신 편향이 생긴다. 두 번째 추정량은 critic의 기울기만큼만 정확하다. Critic이 value를 잘 예측해도 기울기는 틀릴 수 있다. 회귀에서 기울기를 직접 맞춰 보지는 않기
                        때문이다. 이 대분류의 페이지들이 critic을 많이 다루는 이유가 여기에 있다.
                    </p>
                </>}
            />

            <h2>{t("How the Methods Differ", "방법들의 차이")}</h2>
            <T
                en={<>
                    <table>
                        <thead>
                        <tr><th></th><th>DDPG</th><th>TD3</th><th>SAC</th></tr>
                        </thead>
                        <tbody>
                        <tr><td>Policy</td><td>deterministic</td><td>deterministic</td><td>Gaussian squashed by tanh</td></tr>
                        <tr><td>Exploration</td><td>noise added to the action</td><td>noise added to the action</td><td>the policy
                            is random</td></tr>
                        <tr><td>Critics</td><td>one</td><td>two, smaller value</td><td>two, smaller value</td></tr>
                        <tr><td>Next action in the target</td><td>target actor</td><td>target actor plus clipped
                            noise</td><td>sample of the current actor</td></tr>
                        <tr><td>Extra term in the target</td><td>none</td><td>none</td><td>entropy</td></tr>
                        <tr><td>Actor updates</td><td>every critic update</td><td>every second critic update</td><td>every critic
                            update</td></tr>
                        </tbody>
                    </table>
                    <p>
                        TD3 is DDPG with three changes, so read DDPG first. SAC shares the two critics with TD3 and optimizes a
                        different objective, in which the randomness of the policy counts as reward. All three pages train on the same
                        pendulum with networks of the same size. SAC also drives a disc robot around obstacles.
                    </p>
                </>}
                ko={<>
                    <table>
                        <thead>
                        <tr><th></th><th>DDPG</th><th>TD3</th><th>SAC</th></tr>
                        </thead>
                        <tbody>
                        <tr><td>정책</td><td>deterministic</td><td>deterministic</td><td>tanh를 씌운 Gaussian</td></tr>
                        <tr><td>Exploration</td><td>행동에 noise를 더한다</td><td>행동에 noise를 더한다</td><td>정책 자체가 stochastic하다</td></tr>
                        <tr><td>critic</td><td>하나</td><td>둘 중 작은 값</td><td>둘 중 작은 값</td></tr>
                        <tr><td>target에 쓰는 다음 행동</td><td>target actor의 출력</td><td>target actor의 출력에 제한된 noise를 더한 값</td><td>현재
                            actor에서 뽑은 sample</td></tr>
                        <tr><td>target에 더하는 항</td><td>없음</td><td>없음</td><td>entropy</td></tr>
                        <tr><td>actor 갱신</td><td>critic과 같은 횟수</td><td>critic을 두 번 갱신할 때 한 번</td><td>critic과 같은 횟수</td></tr>
                        </tbody>
                    </table>
                    <p>
                        TD3는 DDPG에서 세 군데를 바꾼 것이므로 DDPG를 먼저 읽는 것이 좋다. SAC는 critic을 둘 쓴다는 점이 TD3와 같지만
                        objective가 다르다. 정책의 무작위성도 보상으로 친다. 세 페이지 모두 같은 크기의 신경망으로 같은 진자를 배운다. SAC
                        페이지에서는 원판 로봇이 장애물을 피해 달리는 과제도 다룬다.
                    </p>
                </>}
            />
            <h3>{t("What each method assumes", "방법마다 필요한 가정")}</h3>
            <T
                en={<p>
                    None of the three has a convergence proof with neural networks. The table lists what each one relies on
                    and how it typically fails.
                </p>}
                ko={<p>
                    신경망을 쓸 때 수렴한다는 증명은 세 방법 모두 없다. 표에는 각 방법이 무엇에 의존하고 보통 어떻게 실패하는지 정리했다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Relies on", "의존하는 것")}</th><th>{t("Typical failure", "흔한 실패")}</th><th>{t("Parameter to set first", "먼저 정할 값")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>DDPG</td>
                        <td>{t("a critic whose slope is right near the current action", "지금 행동 근처에서 critic의 기울기가 맞을 것")}</td>
                        <td>{t("values grow too large and the actor follows them", "Value가 지나치게 커지고 actor가 그 값을 따라간다")}</td>
                        <td>{t("exploration noise, step sizes", "Exploration noise와 step size")}</td>
                    </tr>
                    <tr>
                        <td>TD3</td>
                        <td>{t("errors of two critics that are not identical", "두 critic의 오차가 똑같지 않을 것")}</td>
                        <td>{t("too little exploration, since the policy is deterministic", "정책이 deterministic해서 exploration이 부족하다")}</td>
                        <td>{t("exploration noise", "Exploration noise")}</td>
                    </tr>
                    <tr>
                        <td>SAC</td>
                        <td>{t("a reward scale that fits the entropy term", "Entropy 항과 맞는 보상의 크기")}</td>
                        <td>{t("too random or too greedy if the temperature is wrong; automatic adjustment helps", "Temperature가 맞지 않으면 너무 무작위이거나 너무 greedy하다. 자동 조절이 도움이 된다")}</td>
                        <td>{t("target entropy, reward scale", "Target entropy와 보상의 크기")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>

            <h2>{t("Robots and the Cost of Samples", "로봇과 sample의 비용")}</h2>
            <T
                en={<>
                    <p>
                        Policy gradient methods discard their data after an update or a few epochs. The methods here are off-policy:
                        a transition stays in the buffer and is used many times. On a physical robot, where 10,000 transitions at
                        20 Hz take more than eight minutes and wear the hardware, this is often the deciding argument. In a simulator that produces
                        thousands of transitions per second, a method such as PPO may finish sooner even though it uses more of them.
                    </p>
                    <p>
                        Some practical points apply to all three. Scale every action dimension to{" "}
                        <InlineMath math="[-1, 1]"/> and convert to newton-metres or metres per second inside the environment, so that
                        one noise level suits every joint. Keep the observations at a similar scale as well. White noise on a torque
                        shakes the gearbox, so real systems often filter the command or explore with correlated noise. An episode that
                        ends because time ran out has not reached a terminal state, and its last target must keep the bootstrap term.
                    </p>
                </>}
                ko={<>
                    <p>
                        Policy gradient 방법은 데이터를 한 번 또는 몇 epoch만 쓰고 버린다. 여기서 다루는 방법은 off-policy라서 transition을 buffer에 두고
                        여러 번 쓴다. 실제 로봇에서 20 Hz로 transition 10,000개를 모으려면 8분 넘게 기계를 움직여야 한다. 이럴 때는 데이터를 아끼는
                        점이 방법을 고르는 가장 큰 이유가 된다. 반대로 시뮬레이터가 초당 수천 개의 transition을 만들어 준다면, PPO 같은 방법이
                        데이터를 더 쓰고도 먼저 끝날 수 있다.
                    </p>
                    <p>
                        세 방법에 공통인 실무 사항이 있다. 행동은 차원마다 <InlineMath math="[-1, 1]"/>로 맞추고, N·m나 m/s로 바꾸는 일은 환경
                        안에서 한다. 그래야 noise의 크기 하나를 모든 관절에 쓸 수 있다. 관측값의 크기도 비슷하게 맞춘다. 토크에 white noise를 넣으면
                        감속기가 떨리므로, 실제 시스템에서는 명령을 필터에 통과시키거나 시간 상관이 있는 noise로 exploration을 하는 일이 많다. 시간이
                        다 되어 끊긴 episode는 terminal state에 도달한 것이 아니므로 마지막 target에도 bootstrap 항을 남겨야 한다.
                    </p>
                </>}
            />

            <h2>{t("Notation and Background", "표기와 배경")}</h2>
            <T
                en={<>
                    <ul>
                        <li><InlineMath math="\mu_\theta(s)"/> is a deterministic policy and{" "}
                            <InlineMath math="\pi_\phi(a \mid s)"/> a stochastic one. For real-valued actions{" "}
                            <InlineMath math="\pi_\phi(a \mid s)"/> is a density and can exceed 1.</li>
                        <li><InlineMath math="Q_w(s, a)"/> is the critic with weights <InlineMath math="w"/>. Weights with a prime,{" "}
                            <InlineMath math="w'"/> and <InlineMath math="\theta'"/>, belong to target networks.</li>
                        <li><InlineMath math="d"/> is 1 only when the episode truly ended, and <InlineMath math="D"/> is the replay
                            buffer.</li>
                        <li><InlineMath math="\mathcal{H}(\pi) = -\mathbb{E}[\log \pi(a \mid s)]"/> is the entropy. For densities it
                            can be negative: a uniform density on an interval of length 0.1 has entropy{" "}
                            <InlineMath math="\log 0.1 \approx -2.3"/>.</li>
                    </ul>
                    <p>
                        You need the DQN page for replay buffers and target networks, and the actor-critic page for the roles of the two networks. From calculus, the chain rule and the change of variables of a probability
                        density are enough.
                    </p>
                </>}
                ko={<>
                    <ul>
                        <li><InlineMath math="\mu_\theta(s)"/>는 deterministic policy이고 <InlineMath math="\pi_\phi(a \mid s)"/>는 stochastic
                            policy다. 행동이 실수이면 <InlineMath math="\pi_\phi(a \mid s)"/>는 확률밀도이므로 1보다 클 수 있다.</li>
                        <li><InlineMath math="Q_w(s, a)"/>는 가중치가 <InlineMath math="w"/>인 critic이다. 프라임이 붙은{" "}
                            <InlineMath math="w'"/>와 <InlineMath math="\theta'"/>은 target network의 가중치다.</li>
                        <li><InlineMath math="d"/>는 episode가 정말로 끝났을 때만 1이고, <InlineMath math="D"/>는 replay buffer다.</li>
                        <li><InlineMath math="\mathcal{H}(\pi) = -\mathbb{E}[\log \pi(a \mid s)]"/>는 entropy다. 확률밀도의 entropy는
                            음수가 될 수 있다. 길이 0.1인 구간의 균등분포라면{" "}
                            <InlineMath math="\log 0.1 \approx -2.3"/>이다.</li>
                    </ul>
                    <p>
                        Replay buffer와 target network는 DQN 페이지에서, actor와 critic의 역할 분담은 actor-critic 페이지에서 다룬다.
                        미적분에서는 chain rule과 확률밀도의 변수 변환을 알면 충분하다.
                    </p>
                </>}
            />
        </>
    )
}

export default ContinuousIntro
