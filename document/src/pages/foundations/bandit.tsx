import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {BANDIT_AGENTS, BanditScene} from "../../components/lab/scenes_foundations";
import python from "../../../../python/rl/foundations/bandit.py?raw";
import typescript from "../../libs/rl/algorithms/foundations/bandit.ts?raw";

const PSEUDOCODE = `(UCB first pulls every arm once)
for t = 1, 2, ..., T:
    choose an arm A                                                  # 1
        epsilon-greedy:  random arm with probability epsilon, else argmax Q
        optimistic:      argmax Q, where Q started at a large q0
        UCB:             argmax Q[a] + sqrt(rho * ln(t - 1) / N[a])
        Thompson:        argmax of one sample from every Beta(1 + wins, 1 + losses)
        gradient:        sample from pi = softmax(H)
    R = pull(A)                                                      # 2
    update the statistics of the agent                               # 3
        epsilon-greedy, UCB:  N[A] += 1;  Q[A] += (R - Q[A]) / N[A]
        optimistic:           Q[A] += alpha * (R - Q[A])
        Thompson:             wins[A] += R;  losses[A] += 1 - R
        gradient:             all H[a] += alpha * (R - baseline) * ((a == A) - pi[a])`

const REGRET = "\\mathcal{R}_T = T\\mu_* - \\mathbb{E}\\Big[\\sum_{t=1}^{T} \\mu_{A_t}\\Big] = \\sum_{a=1}^{K} \\Delta_a\\, \\mathbb{E}[N_a(T)]"
const MEAN = "Q_{n+1} = Q_n + \\frac{1}{n}\\big[R_n - Q_n\\big]"
const UCB = "A_t = \\arg\\max_a \\Big[ Q_{t-1}(a) + \\sqrt{\\frac{\\rho \\ln (t-1)}{N_a(t-1)}} \\,\\Big]"
const BETA = "\\theta_a \\sim \\mathrm{Beta}(1 + W_a,\\; 1 + L_a), \\qquad A_t = \\arg\\max_a \\theta_a"
const GRADIENT = "\\begin{gathered} \\pi_t(a) = \\frac{e^{H_t(a)}}{\\sum_b e^{H_t(b)}} \\\\[4pt] H_{t+1}(a) = H_t(a) + \\alpha\\, (R_t - \\bar R_t)\\big(\\mathbb{1}\\{a = A_t\\} - \\pi_t(a)\\big) \\end{gathered}"
const LAI = "\\liminf_{T \\to \\infty} \\frac{\\mathcal{R}_T}{\\ln T} \\;\\ge\\; \\sum_{a:\\, \\Delta_a > 0} \\frac{\\Delta_a}{\\mathrm{kl}(\\mu_a, \\mu_*)}"
const KL = "\\mathrm{kl}(p, q) = p \\ln\\frac{p}{q} + (1 - p) \\ln\\frac{1 - p}{1 - q}"
const BOUND = "\\mathcal{R}_T \\;\\le\\; \\sum_{a:\\, \\Delta_a > 0} \\frac{8 \\ln T}{\\Delta_a} + \\Big(1 + \\frac{\\pi^2}{3}\\Big) \\sum_{a} \\Delta_a"
const P_SPLIT = "N_a(T) \\le \\ell + \\sum_{t=K+1}^{T} \\mathbb{1}\\{A_t = a,\\; N_a(t-1) \\ge \\ell\\}"
const P_EVENTS = "\\begin{gathered} \\text{(i)}\\;\\; \\hat\\mu_{*,s} \\le \\mu_* - c_{u,s} \\\\[2pt] \\text{(ii)}\\;\\; \\hat\\mu_{a,s'} \\ge \\mu_a + c_{u,s'} \\\\[2pt] \\text{(iii)}\\;\\; \\mu_* < \\mu_a + 2 c_{u,s'} \\end{gathered}"
const P_HOEFF = "\\mathbb{P}(\\text{i}) \\le e^{-2 s\\, c_{u,s}^2} = e^{-4 \\ln u} = u^{-4}, \\qquad \\mathbb{P}(\\text{ii}) \\le u^{-4}"
const P_SUM = "\\mathbb{E}[N_a(T)] \\le \\Big\\lceil \\frac{8 \\ln T}{\\Delta_a^2} \\Big\\rceil + \\sum_{u=1}^{\\infty} \\sum_{s=1}^{u} \\sum_{s'=1}^{u} 2u^{-4} \\le \\frac{8 \\ln T}{\\Delta_a^2} + 1 + \\frac{\\pi^2}{3}"
const G_GRAD = "\\frac{\\partial\\, \\mathbb{E}[R]}{\\partial H(a)} = \\sum_x \\mu_x \\frac{\\partial \\pi(x)}{\\partial H(a)} = \\sum_x (\\mu_x - b)\\, \\pi(x) \\big(\\mathbb{1}\\{a = x\\} - \\pi(a)\\big)"
const G_SAMPLE = "\\frac{\\partial\\, \\mathbb{E}[R]}{\\partial H(a)} = \\mathbb{E}\\Big[(R - b)\\big(\\mathbb{1}\\{a = A\\} - \\pi(a)\\big)\\Big]"

const BanditPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A gripper can pick up an object with one of five grasps, and nobody knows how often each one succeeds. Every
                    attempt gives a success or a failure of the grasp that was tried and says nothing about the other four.
                    Trying the uncertain grasps costs successes now, and never trying them may hide the best one. This is the
                    multi-armed bandit, named after slot machines. It has no states and no delayed consequences, so the choice
                    between exploring and exploiting can be studied alone.
                </p>}
                ko={<p>
                    그리퍼가 물체를 잡는 방법이 다섯 가지 있고, 각각의 성공률은 아무도 모른다. 한 번 시도하면 그 방법이 성공했는지만
                    알 수 있고 나머지 넷에 대해서는 아무 정보도 얻지 못한다. 불확실한 방법을 시험하면 당장의 성공을 잃고, 시험하지
                    않으면 가장 좋은 방법을 영영 모를 수 있다. 슬롯머신에서 이름을 따 온 multi-armed bandit 문제다. 상태도 없고
                    나중에 나타나는 결과도 없어서, exploration과 exploitation 사이의 선택만 따로 공부할 수 있다.
                </p>}
            />

            <h2>{t("Arms, Rewards, and Regret", "Arm, 보상, regret")}</h2>
            <T
                en={<>
                    <p>
                        There are <InlineMath math="K"/> arms. Pulling arm <InlineMath math="a"/> gives a reward drawn independently
                        from a fixed distribution with mean <InlineMath math="\mu_a"/>. On this page a reward is 1 with
                        probability <InlineMath math="\mu_a"/> and 0 otherwise. An agent that knew the means would always pull the
                        arm with the largest one, <InlineMath math="\mu_*"/>. The <strong>regret</strong> is how much reward an
                        agent loses, on average, compared with that choice:
                    </p>
                    <BlockMath math={REGRET}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "regret after T pulls"],
                        ["\\mu_a,\\; \\mu_* = \\max_a \\mu_a", "mean reward of arm a, and the best mean"],
                        ["A_t", "arm pulled at time t"],
                        ["K", "number of arms"],
                        ["\\Delta_a = \\mu_* - \\mu_a", "gap: the loss of one pull of arm a"],
                        ["N_a(T)", "number of times arm a was pulled during the first T pulls"],
                        ["\\mathbb{E}", "average over the rewards and the choices of the agent"],
                    ]}/>
                    <p>
                        The second equality is the <strong>regret decomposition</strong>. Each pull of arm{" "}
                        <InlineMath math="a"/> loses <InlineMath math="\Delta_a"/>, and the counts add up to{" "}
                        <InlineMath math="T"/>, so grouping the sum over time by arm gives the sum over arms. To bound the regret it
                        is enough to bound how often each suboptimal arm is pulled. An arm with a large gap must be dropped quickly.
                        An arm with a tiny gap is hard to recognize but costs little per pull.
                    </p>
                    <p>
                        If every suboptimal arm keeps a fixed share of the pulls, the regret grows linearly in{" "}
                        <InlineMath math="T"/>. A good agent has <em>sublinear</em> regret: its loss per pull goes to zero.
                    </p>
                </>}
                ko={<>
                    <p>
                        Arm이 <InlineMath math="K"/>개 있다. Arm <InlineMath math="a"/>를 당기면 평균이 <InlineMath math="\mu_a"/>인 고정된
                        분포에서 보상이 독립적으로 나온다. 이 페이지에서 보상은 확률 <InlineMath math="\mu_a"/>로 1이고 아니면 0이다.
                        평균을 모두 아는 agent라면 언제나 평균이 가장 큰 arm(<InlineMath math="\mu_*"/>)을 당길 것이다. 이 선택과 비교해
                        평균적으로 잃은 보상이 <strong>regret</strong>이다.
                    </p>
                    <BlockMath math={REGRET}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "T번 당긴 뒤의 regret"],
                        ["\\mu_a,\\; \\mu_* = \\max_a \\mu_a", "arm a의 평균 보상과 가장 큰 평균"],
                        ["A_t", "시각 t에 당긴 arm"],
                        ["K", "arm의 개수"],
                        ["\\Delta_a = \\mu_* - \\mu_a", "gap. arm a를 한 번 당길 때 잃는 양"],
                        ["N_a(T)", "처음 T번 가운데 arm a를 당긴 횟수"],
                        ["\\mathbb{E}", "보상과 agent의 선택에 대한 평균"],
                    ]}/>
                    <p>
                        두 번째 등식을 <strong>regret 분해</strong>라고 한다. Arm <InlineMath math="a"/>를 당길 때마다{" "}
                        <InlineMath math="\Delta_a"/>를 잃고 횟수의 합은 <InlineMath math="T"/>이므로, 시간에 대한 합을 arm별로 묶으면 arm에
                        대한 합이 된다. 따라서 suboptimal arm을 몇 번 당기는지만 제한하면 regret도 제한된다. Gap이 큰 arm은 빨리 버려야
                        한다. Gap이 아주 작은 arm은 구별하기 어렵지만 한 번 당겨서 잃는 양도 적다.
                    </p>
                    <p>
                        Suboptimal arm이 당기는 횟수의 일정한 비율을 계속 차지하면 regret은 <InlineMath math="T"/>에 비례해 커진다. 좋은
                        agent의 regret은 <InlineMath math="T"/>보다 느리게 자라고, 한 번 당길 때의 손실은 0으로 간다.
                    </p>
                </>}
            />

            <h2>{t("Exploration Strategies", "Exploration 방법")}</h2>
            <h3>{t("ε-greedy", "ε-greedy")}</h3>
            <T
                en={<>
                    <p>
                        Estimate each mean by the average of the rewards seen so far. The average can be updated in place, without
                        storing the rewards:
                    </p>
                    <BlockMath math={MEAN}/>
                    <Terms items={[
                        ["Q_n", "average of the first n − 1 rewards of the arm"],
                        ["R_n", "its n-th reward"],
                        ["1/n", "step size; a constant α instead gives recent rewards more weight"],
                    ]}/>
                    <p>
                        The form <em>old estimate + step size × (target − old estimate)</em> returns in every value-based method on
                        this site. With probability <InlineMath math="1 - \varepsilon"/> the agent pulls the arm with the largest
                        estimate, and with probability <InlineMath math="\varepsilon"/> a uniformly random one. The random pulls
                        never stop, so each arm receives at least <InlineMath math="\varepsilon T / K"/> pulls on average and the
                        regret is at least <InlineMath math="(\varepsilon T / K) \sum_a \Delta_a"/>, which is linear. Letting{" "}
                        <InlineMath math="\varepsilon"/> decay like <InlineMath math="1/t"/> gives logarithmic regret, but the right
                        constant depends on the unknown gaps (Auer et al., 2002).
                    </p>
                </>}
                ko={<>
                    <p>
                        각 arm의 평균을 이제껏 받은 보상의 평균으로 추정한다. 보상을 저장하지 않고 평균만 고쳐 나갈 수 있다.
                    </p>
                    <BlockMath math={MEAN}/>
                    <Terms items={[
                        ["Q_n", "그 arm에서 받은 처음 n − 1개 보상의 평균"],
                        ["R_n", "그 arm의 n번째 보상"],
                        ["1/n", "step size. 상수 α로 바꾸면 최근 보상에 더 큰 가중치를 준다"],
                    ]}/>
                    <p>
                        <em>이전 추정 + step size × (target − 이전 추정)</em>이라는 꼴은 이 사이트의 모든 value-based 방법에 다시 나온다.
                        Agent는 확률 <InlineMath math="1 - \varepsilon"/>로 추정값이 가장 큰 arm을, 확률{" "}
                        <InlineMath math="\varepsilon"/>으로 아무 arm이나 당긴다. 무작위 선택이 끝나지 않으므로 모든 arm을 평균{" "}
                        <InlineMath math="\varepsilon T / K"/>번 이상 당기고, regret은 적어도{" "}
                        <InlineMath math="(\varepsilon T / K) \sum_a \Delta_a"/>이다. <InlineMath math="T"/>에 비례한다.{" "}
                        <InlineMath math="\varepsilon"/>을 <InlineMath math="1/t"/>처럼 줄이면 regret이 로그로 자라지만, 알맞은 상수가
                        미리 알 수 없는 gap에 따라 달라진다(Auer et al., 2002).
                    </p>
                </>}
            />

            <h3>{t("Optimistic Initial Values", "optimistic initial value")}</h3>
            <T
                en={<p>
                    Start every estimate at a value <InlineMath math="q_0"/> larger than any possible reward and act greedily. The reward of the pulled arm is below its estimate, so the estimate drops and another arm becomes the largest. All arms are tried many
                    times without any randomness. This requires a constant step size: with <InlineMath math="1/n"/> the first
                    reward replaces the initial value completely. The exploration happens only at the beginning. If the estimate of
                    the best arm falls below the others by chance, nothing forces the agent to try it again soon.
                </p>}
                ko={<p>
                    모든 추정값을 나올 수 있는 보상보다 큰 <InlineMath math="q_0"/>에서 시작하고 greedy하게 행동한다. 당긴 arm은 기대에
                    못 미쳐 추정값이 내려가고, 그러면 다른 arm이 가장 큰 값이 된다. 무작위성이 없어도 모든 arm을 여러 번 시험하게 된다.
                    Step size는 상수여야 한다. <InlineMath math="1/n"/>을 쓰면 첫 보상이 초깃값을 통째로 덮어쓴다. Exploration은 초반에만
                    일어난다. 우연히 가장 좋은 arm의 추정값이 다른 arm보다 낮아지면, 그 arm을 곧 다시 시험하게 만드는 장치가 없다.
                </p>}
            />

            <h3>{t("Upper Confidence Bounds (UCB1)", "upper confidence bound (UCB1)")}</h3>
            <T
                en={<>
                    <p>
                        Random exploration spends as many pulls on an arm that is clearly bad as on one that is merely uncertain. UCB
                        adds to each estimate a bonus that measures the uncertainty, and pulls the arm with the largest sum:
                    </p>
                    <BlockMath math={UCB}/>
                    <Terms items={[
                        ["A_t", "arm pulled at time t; every arm is pulled once before the formula is used"],
                        ["Q_{t-1}(a)", "average reward of arm a so far"],
                        ["N_a(t-1)", "number of times arm a has been pulled so far"],
                        ["\\rho", "width of the bonus; UCB1 uses 2"],
                    ]}/>
                    <p>
                        The sum is an upper confidence bound: by Hoeffding's inequality the true mean exceeds it with probability at
                        most <InlineMath math="(t-1)^{-2\rho}"/> for a fixed count. An arm is chosen either because it is good or
                        because little is known about it, and in the second case the pull shrinks the bonus. The logarithm keeps the
                        bonus of a neglected arm growing slowly, so no arm is abandoned forever.
                    </p>
                </>}
                ko={<>
                    <p>
                        무작위 exploration은 나쁜 것이 분명한 arm에도 아직 불확실한 arm만큼 기회를 준다. UCB는 추정값에 불확실한 정도를 나타내는
                        bonus를 더하고 합이 가장 큰 arm을 당긴다.
                    </p>
                    <BlockMath math={UCB}/>
                    <Terms items={[
                        ["A_t", "시각 t에 당기는 arm. 이 식을 쓰기 전에 모든 arm을 한 번씩 당긴다"],
                        ["Q_{t-1}(a)", "이제껏 arm a에서 받은 보상의 평균"],
                        ["N_a(t-1)", "이제껏 arm a를 당긴 횟수"],
                        ["\\rho", "bonus의 폭. UCB1은 2를 쓴다"],
                    ]}/>
                    <p>
                        이 합은 upper confidence bound다. 당긴 횟수를 고정하면 Hoeffding 부등식에 따라 실제 평균이 이 값을 넘을 확률은{" "}
                        <InlineMath math="(t-1)^{-2\rho}"/> 이하다. 어떤 arm이 뽑혔다면 좋은 arm이거나 아직 잘 모르는 arm이고, 잘 모르는
                        arm이었다면 당긴 만큼 bonus가 줄어든다. 로그 때문에 오래 당기지 않은 arm의 bonus는 천천히 커진다. 그래서 영영
                        버려지는 arm은 없다.
                    </p>
                </>}
            />

            <h3>{t("Thompson Sampling", "Thompson sampling")}</h3>
            <T
                en={<>
                    <p>
                        Keep a probability distribution over each unknown mean instead of a point estimate. For rewards 0 and 1 a
                        uniform prior leads to a Beta posterior, whose two parameters are counters. Draw one sample per arm and pull
                        the arm with the largest sample:
                    </p>
                    <BlockMath math={BETA}/>
                    <Terms items={[
                        ["\\theta_a", "a plausible value of the mean of arm a, sampled from its posterior"],
                        ["W_a, L_a", "number of rewards 1 and 0 received from arm a"],
                        ["\\mathrm{Beta}(1, 1)", "the uniform prior on [0, 1], before any data"],
                        ["A_t", "arm pulled at time t"],
                    ]}/>
                    <p>
                        Each arm is pulled with exactly the posterior probability that it is the best one. An uncertain arm has a wide
                        posterior and sometimes produces the largest sample. As data accumulate the posteriors narrow and the
                        exploration fades without a parameter to tune. The idea is from Thompson (1933).
                    </p>
                </>}
                ko={<>
                    <p>
                        모르는 평균마다 추정값 하나가 아니라 확률분포를 둔다. 보상이 0과 1이고 prior가 균등하면 posterior는 Beta
                        분포이고, 그 파라미터 두 개는 횟수를 세는 카운터다. Arm마다 sample을 하나씩 뽑아 가장 큰 sample이 나온 arm을 당긴다.
                    </p>
                    <BlockMath math={BETA}/>
                    <Terms items={[
                        ["\\theta_a", "posterior에서 뽑은, arm a의 평균으로 그럴듯한 값"],
                        ["W_a, L_a", "arm a에서 보상 1과 0을 받은 횟수"],
                        ["\\mathrm{Beta}(1, 1)", "데이터가 없을 때의 prior. [0, 1]의 균등분포다"],
                        ["A_t", "시각 t에 당기는 arm"],
                    ]}/>
                    <p>
                        각 arm을 당길 확률은 그 arm이 가장 좋을 posterior 확률과 정확히 같다. 불확실한 arm은 posterior가 넓어서 가끔 가장 큰 sample을
                        낸다. 데이터가 쌓이면 분포가 좁아지고 exploration도 저절로 줄어든다. 조절할 파라미터가 없다. Thompson(1933)이 낸
                        생각이다.
                    </p>
                </>}
            />

            <h3>{t("Gradient Bandit", "Gradient bandit")}</h3>
            <T
                en={<>
                    <p>
                        The last agent does not estimate means at all. It keeps a preference <InlineMath math="H(a)"/> per arm, turns
                        the preferences into probabilities, and moves them along a sampled gradient of the expected reward:
                    </p>
                    <BlockMath math={GRADIENT}/>
                    <Terms items={[
                        ["H_t(a)", "preference for arm a; only differences between arms matter"],
                        ["\\pi_t(a)", "probability of pulling arm a at time t (softmax)"],
                        ["A_t, R_t", "arm pulled and reward received"],
                        ["\\bar R_t", "baseline: average of the rewards received before time t"],
                        ["\\alpha", "step size"],
                        ["\\mathbb{1}\\{a = A_t\\}", "1 for the arm that was pulled, 0 for the others"],
                    ]}/>
                    <p>
                        A reward above the baseline raises the probability of the arm that produced it, and one below lowers it. The
                        baseline does not change the expected step, only its variance. This is the one-state case of the policy
                        gradient methods, which use the same update with a neural network in place of the preferences.
                    </p>
                </>}
                ko={<>
                    <p>
                        마지막 agent는 평균을 추정하지 않는다. Arm마다 preference <InlineMath math="H(a)"/>를 두고 확률로 바꾼 다음, 기대 보상의
                        기울기를 sample로 추정해 그 방향으로 움직인다.
                    </p>
                    <BlockMath math={GRADIENT}/>
                    <Terms items={[
                        ["H_t(a)", "arm a의 preference. Arm 사이의 차이만 의미가 있다"],
                        ["\\pi_t(a)", "시각 t에 arm a를 당길 확률 (softmax)"],
                        ["A_t, R_t", "당긴 arm과 받은 보상"],
                        ["\\bar R_t", "baseline. 시각 t 전에 받은 보상의 평균"],
                        ["\\alpha", "step size"],
                        ["\\mathbb{1}\\{a = A_t\\}", "당긴 arm이면 1, 아니면 0"],
                    ]}/>
                    <p>
                        보상이 baseline보다 크면 그 arm의 확률이 올라가고 작으면 내려간다. Baseline은 갱신량의 평균을 바꾸지 않고 분산만
                        바꾼다. 상태가 하나뿐인 policy gradient라고 볼 수 있다. Policy gradient 방법들은 preference 자리에 신경망을 놓고 같은
                        갱신을 한다.
                    </p>
                </>}
            />
            <Proof title={t("The update is an unbiased gradient sample", "갱신량이 기울기의 unbiased sample인 이유")}>
                <T
                    en={<>
                        <p>
                            <strong>Step 1.</strong> The objective is <InlineMath math="\mathbb{E}[R] = \sum_x \mu_x \pi(x)"/>. The
                            softmax derivative is{" "}
                            <InlineMath math="\partial \pi(x) / \partial H(a) = \pi(x)(\mathbb{1}\{a = x\} - \pi(a))"/>. Because the
                            probabilities sum to 1, these derivatives sum to 0 over <InlineMath math="x"/>, and any number{" "}
                            <InlineMath math="b"/> can be subtracted:
                        </p>
                        <BlockMath math={G_GRAD}/>
                        <Terms items={[
                            ["\\mu_x", "mean reward of arm x"],
                            ["\\pi(x)", "probability of arm x under the current preferences"],
                            ["H(a)", "preference for arm a"],
                            ["b", "any baseline that does not depend on x"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The sum over <InlineMath math="x"/> weighted by <InlineMath math="\pi(x)"/> is an
                            expectation over the arm <InlineMath math="A"/> that the agent draws, and{" "}
                            <InlineMath math="\mu_A = \mathbb{E}[R \mid A]"/>:
                        </p>
                        <BlockMath math={G_SAMPLE}/>
                        <Terms items={[
                            ["A", "arm drawn from the policy"],
                            ["R", "reward of that arm"],
                            ["b", "baseline"],
                            ["\\pi(a), H(a)", "probability and preference of arm a"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> <InlineMath math="\bar R_t"/> depends only on earlier rewards, so it is a valid{" "}
                            <InlineMath math="b"/> at time <InlineMath math="t"/>. The quantity inside the expectation is the update
                            divided by <InlineMath math="\alpha"/>. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>1단계.</strong> Objective는 <InlineMath math="\mathbb{E}[R] = \sum_x \mu_x \pi(x)"/>이다. Softmax를
                            미분하면 <InlineMath math="\partial \pi(x) / \partial H(a) = \pi(x)(\mathbb{1}\{a = x\} - \pi(a))"/>이다.
                            확률의 합은 언제나 1이므로 이 미분을 <InlineMath math="x"/>에 대해 더하면 0이 되고, 임의의 수{" "}
                            <InlineMath math="b"/>를 빼도 값이 같다.
                        </p>
                        <BlockMath math={G_GRAD}/>
                        <Terms items={[
                            ["\\mu_x", "arm x의 평균 보상"],
                            ["\\pi(x)", "현재 preference에서 arm x를 고를 확률"],
                            ["H(a)", "arm a의 preference"],
                            ["b", "x에 의존하지 않는 임의의 baseline"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="\pi(x)"/>를 가중치로 한 합은 agent가 뽑는 arm{" "}
                            <InlineMath math="A"/>에 대한 기댓값이고, <InlineMath math="\mu_A = \mathbb{E}[R \mid A]"/>이다.
                        </p>
                        <BlockMath math={G_SAMPLE}/>
                        <Terms items={[
                            ["A", "정책에서 뽑은 arm"],
                            ["R", "그 arm에서 받은 보상"],
                            ["b", "baseline"],
                            ["\\pi(a), H(a)", "arm a의 확률과 preference"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="\bar R_t"/>는 지난 보상에만 의존하므로 시각{" "}
                            <InlineMath math="t"/>의 <InlineMath math="b"/>로 쓸 수 있다. 기댓값 안의 양은 갱신량을{" "}
                            <InlineMath math="\alpha"/>로 나눈 것이다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Lower and Upper Bounds on Regret", "Regret의 하한과 상한")}</h2>
            <T
                en={<>
                    <p>
                        Telling two similar arms apart takes many samples, and this gives a lower bound on the regret. Call an agent{" "}
                        <em>consistent</em> if on every Bernoulli bandit, for every suboptimal arm and every power{" "}
                        <InlineMath math="p > 0"/>, <InlineMath math="\mathbb{E}[N_a(T)] / T^p \to 0"/>. The condition excludes agents
                        that do well on one problem by chance, such as one that always pulls arm 1. For every consistent agent and every
                        Bernoulli bandit with <InlineMath math="0 < \mu_a"/> and <InlineMath math="\mu_* < 1"/>, Lai and Robbins (1985)
                        proved
                    </p>
                    <BlockMath math={LAI}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "regret after T pulls"],
                        ["\\mu_a, \\mu_*", "mean of arm a and the best mean"],
                        ["\\Delta_a", "gap of arm a"],
                        ["\\mathrm{kl}(\\mu_a, \\mu_*)", "relative entropy between the two Bernoulli rewards, defined below"],
                        ["\\liminf", "the statement concerns the limit T → ∞, not a fixed T"],
                    ]}/>
                    <BlockMath math={KL}/>
                    <Terms items={[
                        ["p, q", "success probabilities of two Bernoulli variables"],
                        ["\\mathrm{kl}(p, q)", "average evidence per toss against q when the true probability is p; zero only for p = q"],
                    ]}/>
                    <p>
                        So the regret must grow at least like <InlineMath math="\ln T"/>, with a constant <InlineMath math="C"/> set by
                        the problem. The result is asymptotic. At a finite <InlineMath math="T"/> an agent may well be below{" "}
                        <InlineMath math="C \ln T"/>, and in the demo Thompson sampling is.
                    </p>
                    <p>
                        UCB1 reaches the logarithmic rate, and its guarantee holds at every <InlineMath math="T"/> and for any rewards
                        in <InlineMath math="[0, 1]"/> (Auer et al., 2002):
                    </p>
                    <BlockMath math={BOUND}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "regret of UCB1 (ρ = 2) after T pulls"],
                        ["\\Delta_a", "gap of arm a"],
                        ["\\ln T", "the only dependence on time"],
                    ]}/>
                    <p>
                        Pinsker's inequality gives <InlineMath math="\mathrm{kl}(\mu_a, \mu_*) \ge 2\Delta_a^2"/>, so each term of the
                        lower bound is at most <InlineMath math="1/(2\Delta_a)"/>. The constant 8 in the upper bound is therefore at
                        least 16 times too large. Thompson sampling with the uniform prior does reach the Lai–Robbins constant on
                        Bernoulli bandits (Kaufmann et al., 2012).
                    </p>
                </>}
                ko={<>
                    <p>
                        비슷한 두 arm을 구별하려면 sample이 많이 필요하고, 그래서 regret은 어느 수준 아래로 내려갈 수 없다. 모든 Bernoulli
                        bandit에서, 모든 suboptimal arm과 모든 지수 <InlineMath math="p > 0"/>에 대해{" "}
                        <InlineMath math="\mathbb{E}[N_a(T)] / T^p \to 0"/>인 agent를 <em>consistent</em>하다고 하자. 항상 1번 arm만 당기는
                        agent처럼 특정 문제에서만 우연히 잘하는 경우를 제외하는 조건이다. <InlineMath math="0 < \mu_a"/>이고{" "}
                        <InlineMath math="\mu_* < 1"/>인 모든 Bernoulli bandit에서 consistent한 agent는 다음을 만족한다(Lai &amp; Robbins,
                        1985).
                    </p>
                    <BlockMath math={LAI}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "T번 당긴 뒤의 regret"],
                        ["\\mu_a, \\mu_*", "arm a의 평균과 가장 큰 평균"],
                        ["\\Delta_a", "arm a의 gap"],
                        ["\\mathrm{kl}(\\mu_a, \\mu_*)", "두 Bernoulli 보상 사이의 relative entropy. 바로 아래에서 정의한다"],
                        ["\\liminf", "고정된 T가 아니라 T → ∞의 극한에 대한 명제다"],
                    ]}/>
                    <BlockMath math={KL}/>
                    <Terms items={[
                        ["p, q", "두 Bernoulli 변수의 성공 확률"],
                        ["\\mathrm{kl}(p, q)", "실제 확률이 p일 때 한 번 던질 때마다 쌓이는, q가 아니라는 증거의 평균. p = q일 때만 0이다"],
                    ]}/>
                    <p>
                        Regret은 적어도 <InlineMath math="\ln T"/>만큼 자라고, 앞에 붙는 상수 <InlineMath math="C"/>는 문제가 정한다. 이
                        결과는 점근적이다. 유한한 <InlineMath math="T"/>에서는 <InlineMath math="C \ln T"/>보다 작을 수 있고, 데모의
                        Thompson sampling이 실제로 그렇다.
                    </p>
                    <p>
                        UCB1의 regret도 로그로 자란다. 이 보장은 모든 <InlineMath math="T"/>에서, <InlineMath math="[0, 1]"/> 안의 어떤
                        보상에 대해서도 성립한다(Auer et al., 2002).
                    </p>
                    <BlockMath math={BOUND}/>
                    <Terms items={[
                        ["\\mathcal{R}_T", "T번 당긴 뒤 UCB1(ρ = 2)의 regret"],
                        ["\\Delta_a", "arm a의 gap"],
                        ["\\ln T", "시간에 의존하는 유일한 부분"],
                    ]}/>
                    <p>
                        Pinsker 부등식에 따라 <InlineMath math="\mathrm{kl}(\mu_a, \mu_*) \ge 2\Delta_a^2"/>이므로 하한의 각 항은{" "}
                        <InlineMath math="1/(2\Delta_a)"/>을 넘지 않는다. 상한의 상수 8은 하한보다 적어도 16배 크다는 뜻이다. 균등
                        prior를 쓰는 Thompson sampling은 Bernoulli bandit에서 Lai–Robbins의 상수를 달성한다(Kaufmann et al., 2012).
                    </p>
                </>}
            />
            <Proof title={t("Proof of the UCB1 bound", "UCB1 상한의 증명")}>
                <T
                    en={<>
                        <p>
                            Assume independent rewards in <InlineMath math="[0, 1]"/> and <InlineMath math="\rho = 2"/>. By the regret
                            decomposition it is enough to bound <InlineMath math="\mathbb{E}[N_a(T)]"/> for one suboptimal arm{" "}
                            <InlineMath math="a"/>. Write <InlineMath math="c_{u,s} = \sqrt{2 \ln u / s}"/> for the bonus after{" "}
                            <InlineMath math="u"/> pulls in total and <InlineMath math="s"/> pulls of the arm.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Set aside the first <InlineMath math="\ell \ge 1"/> pulls of the arm and count the
                            rest:
                        </p>
                        <BlockMath math={P_SPLIT}/>
                        <Terms items={[
                            ["N_a(T)", "pulls of arm a during the first T"],
                            ["\\ell", "a threshold, chosen in step 3"],
                            ["\\mathbb{1}\\{\\cdot\\}", "1 if the event happens, otherwise 0"],
                            ["A_t", "arm pulled at time t"],
                            ["K", "number of arms; the first K pulls try each arm once"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Suppose arm <InlineMath math="a"/> is pulled at time <InlineMath math="t = u + 1"/>,
                            when the best arm has been pulled <InlineMath math="s"/> times and arm <InlineMath math="a"/>{" "}
                            <InlineMath math="s' \ge \ell"/> times. Its index was at least that of the best arm,{" "}
                            <InlineMath math="\hat\mu_{a,s'} + c_{u,s'} \ge \hat\mu_{*,s} + c_{u,s}"/>. Then at least one of these holds,
                            since if all three failed the index of the best arm would be strictly larger:
                        </p>
                        <BlockMath math={P_EVENTS}/>
                        <Terms items={[
                            ["\\hat\\mu_{*,s}", "average of the first s rewards of the best arm"],
                            ["\\hat\\mu_{a,s'}", "average of the first s′ rewards of arm a"],
                            ["\\mu_*, \\mu_a", "the true means"],
                            ["c_{u,s}", "bonus after u pulls in total and s pulls of the arm"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> Choose <InlineMath math="\ell = \lceil 8 \ln T / \Delta_a^2 \rceil"/>. For{" "}
                            <InlineMath math="s' \ge \ell"/> and <InlineMath math="u \le T"/> we get{" "}
                            <InlineMath math="2 c_{u,s'} \le 2\sqrt{2 \ln T / \ell} \le \Delta_a"/>, so (iii) is impossible.
                        </p>
                        <p>
                            <strong>Step 4.</strong> For fixed <InlineMath math="s"/> and <InlineMath math="s'"/>, Hoeffding's inequality
                            bounds the other two events:
                        </p>
                        <BlockMath math={P_HOEFF}/>
                        <Terms items={[
                            ["\\mathbb{P}(\\text{i}), \\mathbb{P}(\\text{ii})", "probability that the best arm looks too bad, or arm a too good"],
                            ["s", "number of rewards in the average"],
                            ["c_{u,s}", "bonus, chosen so that s cancels"],
                            ["u", "total number of pulls so far"],
                        ]}/>
                        <p>
                            <strong>Step 5.</strong> The counts <InlineMath math="s"/> and <InlineMath math="s'"/> are random and depend on
                            the rewards, so we sum over all their possible values between 1 and <InlineMath math="u"/>:
                        </p>
                        <BlockMath math={P_SUM}/>
                        <Terms items={[
                            ["\\mathbb{E}[N_a(T)]", "expected number of pulls of arm a"],
                            ["\\Delta_a", "gap of arm a"],
                            ["2u^{-4}", "probability of (i) or (ii) for one pair s, s′"],
                            ["\\pi^2/3", "value of the sum of 2/u² over all u; here π is the number"],
                        ]}/>
                        <p>
                            <strong>Step 6.</strong> Multiply by <InlineMath math="\Delta_a"/> and sum over the arms.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            보상은 독립이고 <InlineMath math="[0, 1]"/> 안에 있으며 <InlineMath math="\rho = 2"/>라고 가정한다. Regret 분해에
                            따라, suboptimal arm <InlineMath math="a"/> 하나의 <InlineMath math="\mathbb{E}[N_a(T)]"/>만 제한하면 된다. 전체를{" "}
                            <InlineMath math="u"/>번, 그 arm을 <InlineMath math="s"/>번 당긴 뒤의 bonus를{" "}
                            <InlineMath math="c_{u,s} = \sqrt{2 \ln u / s}"/>로 쓴다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 그 arm을 당긴 처음 <InlineMath math="\ell \ge 1"/>번은 따로 떼고 나머지를 센다.
                        </p>
                        <BlockMath math={P_SPLIT}/>
                        <Terms items={[
                            ["N_a(T)", "처음 T번 가운데 arm a를 당긴 횟수"],
                            ["\\ell", "3단계에서 정할 threshold"],
                            ["\\mathbb{1}\\{\\cdot\\}", "사건이 일어나면 1, 아니면 0"],
                            ["A_t", "시각 t에 당긴 arm"],
                            ["K", "arm의 개수. 처음 K번은 모든 arm을 한 번씩 당긴다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 가장 좋은 arm을 <InlineMath math="s"/>번, arm <InlineMath math="a"/>를{" "}
                            <InlineMath math="s' \ge \ell"/>번 당긴 상태에서 시각 <InlineMath math="t = u + 1"/>에 arm{" "}
                            <InlineMath math="a"/>를 당겼다고 하자. 그 arm의 지수가 가장 좋은 arm의 지수보다 작지 않았으므로{" "}
                            <InlineMath math="\hat\mu_{a,s'} + c_{u,s'} \ge \hat\mu_{*,s} + c_{u,s}"/>이다. 그러면 다음 셋 중 적어도 하나가
                            성립한다. 셋 다 거짓이면 가장 좋은 arm의 지수가 더 커지기 때문이다.
                        </p>
                        <BlockMath math={P_EVENTS}/>
                        <Terms items={[
                            ["\\hat\\mu_{*,s}", "가장 좋은 arm에서 받은 처음 s개 보상의 평균"],
                            ["\\hat\\mu_{a,s'}", "arm a에서 받은 처음 s′개 보상의 평균"],
                            ["\\mu_*, \\mu_a", "실제 평균"],
                            ["c_{u,s}", "전체를 u번, 그 arm을 s번 당긴 뒤의 bonus"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="\ell = \lceil 8 \ln T / \Delta_a^2 \rceil"/>로 정한다.{" "}
                            <InlineMath math="s' \ge \ell"/>이고 <InlineMath math="u \le T"/>이면{" "}
                            <InlineMath math="2 c_{u,s'} \le 2\sqrt{2 \ln T / \ell} \le \Delta_a"/>이므로 (iii)은 일어날 수 없다.
                        </p>
                        <p>
                            <strong>4단계.</strong> <InlineMath math="s"/>와 <InlineMath math="s'"/>를 고정하면 나머지 두 사건의 확률은
                            Hoeffding 부등식으로 제한된다.
                        </p>
                        <BlockMath math={P_HOEFF}/>
                        <Terms items={[
                            ["\\mathbb{P}(\\text{i}), \\mathbb{P}(\\text{ii})", "가장 좋은 arm이 너무 나빠 보일 확률과 arm a가 너무 좋아 보일 확률"],
                            ["s", "평균을 낸 보상의 개수"],
                            ["c_{u,s}", "s가 약분되도록 정한 bonus"],
                            ["u", "이제껏 당긴 전체 횟수"],
                        ]}/>
                        <p>
                            <strong>5단계.</strong> 횟수 <InlineMath math="s"/>와 <InlineMath math="s'"/>는 보상에 따라 달라지는
                            확률변수다. 그래서 1과 <InlineMath math="u"/> 사이의 가능한 값을 모두 더한다.
                        </p>
                        <BlockMath math={P_SUM}/>
                        <Terms items={[
                            ["\\mathbb{E}[N_a(T)]", "arm a를 당기는 횟수의 기댓값"],
                            ["\\Delta_a", "arm a의 gap"],
                            ["2u^{-4}", "s, s′ 한 쌍에서 (i)이나 (ii)가 일어날 확률의 상한"],
                            ["\\pi^2/3", "모든 u에 대해 2/u²을 더한 값. 여기서 π는 원주율이다"],
                        ]}/>
                        <p>
                            <strong>6단계.</strong> <InlineMath math="\Delta_a"/>를 곱하고 arm에 대해 더한다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<>
                    <table>
                        <thead><tr><th>Agent</th><th>Regret</th><th>Memory per arm</th><th>Needs</th></tr></thead>
                        <tbody>
                        <tr><td>ε-greedy, fixed ε</td><td>linear</td><td>average, count</td><td>ε</td></tr>
                        <tr><td>Optimistic, constant step</td><td>no logarithmic guarantee</td><td>estimate</td><td>upper limit of the reward, step size</td></tr>
                        <tr><td>UCB1</td><td>logarithmic, for every T</td><td>average, count</td><td>rewards in a known range</td></tr>
                        <tr><td>Thompson sampling</td><td>logarithmic with the optimal constant (Bernoulli)</td><td>two counters</td><td>a prior and a likelihood</td></tr>
                        <tr><td>Gradient bandit</td><td>depends on the step size</td><td>preference</td><td>step size</td></tr>
                        </tbody>
                    </table>
                    <p>
                        Every agent takes <InlineMath math="O(K)"/> time per pull. The guarantees assume that the means never change.
                        If they drift, as when a gripper pad wears down, sample averages react more and more slowly and a constant step
                        size is the better choice.
                    </p>
                </>}
                ko={<>
                    <table>
                        <thead><tr><th>Agent</th><th>Regret</th><th>arm마다 저장하는 것</th><th>필요한 것</th></tr></thead>
                        <tbody>
                        <tr><td>ε-greedy, ε 고정</td><td>T에 비례</td><td>평균, 횟수</td><td>ε</td></tr>
                        <tr><td>optimistic initial value, 상수 step size</td><td>로그 보장 없음</td><td>추정값</td><td>보상의 상한, step size</td></tr>
                        <tr><td>UCB1</td><td>모든 T에서 로그</td><td>평균, 횟수</td><td>보상의 범위</td></tr>
                        <tr><td>Thompson sampling</td><td>로그, 상수도 최적 (Bernoulli)</td><td>카운터 두 개</td><td>prior와 likelihood</td></tr>
                        <tr><td>Gradient bandit</td><td>step size에 따라 다름</td><td>preference</td><td>step size</td></tr>
                        </tbody>
                    </table>
                    <p>
                        모든 agent가 한 번 당길 때 <InlineMath math="O(K)"/> 시간을 쓴다. 위의 보장은 평균이 변하지 않는다고 가정한다.
                        그리퍼 패드가 닳는 경우처럼 평균이 조금씩 변하면, sample mean은 갈수록 둔하게 반응하므로 상수 step size가 낫다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>All five agents share one loop. They differ in how they choose and in what they remember.</p>}
                ko={<p>다섯 agent는 같은 반복문을 쓴다. Arm을 고르는 방법과 기억하는 통계가 다르다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Choose. Ties are broken at random, otherwise the first arm gets an advantage at the start. UCB must try every arm
                        once before the division by <InlineMath math="N_a"/> is defined.</li>
                    <li>Pull. Only the reward of the chosen arm is observed.</li>
                    <li>Update. The gradient bandit changes the preferences of all arms, the others only touch arm{" "}
                        <InlineMath math="A"/>. A common mistake in the gradient bandit is to compute the new probabilities before all
                        preferences have been updated with the old ones.</li>
                </ol>}
                ko={<ol>
                    <li>고른다. 동점은 무작위로 정한다. 그러지 않으면 처음에 앞 번호의 arm이 유리하다. UCB는{" "}
                        <InlineMath math="N_a"/>로 나누므로 모든 arm을 먼저 한 번씩 당겨야 한다.</li>
                    <li>당긴다. 고른 arm의 보상만 볼 수 있다.</li>
                    <li>통계를 고친다. Gradient bandit은 모든 arm의 preference를 고치고, 나머지 agent는 arm <InlineMath math="A"/>의 통계만
                        고친다. Gradient bandit에서는 옛 확률로 preference를 전부 고치기 전에 새 확률을 계산해 버리는 실수가 흔하다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The five agents play the same bandit, each in 200 independent runs. The curves are averages over the runs. The
                        bars show the first run only, and the tabs above them select the agent. The best arm always has mean 0.7 and{" "}
                        <code>gap</code> is the distance to the second best. A new seed draws new means for the remaining arms.
                    </p>
                    <ul>
                        <li>At the default settings Thompson sampling has the lowest regret. UCB1 has the highest at 3000 pulls, but its
                            curve bends while that of ε-greedy approaches a straight line. With <code>steps</code> at 10000 the two
                            curves cross on most seeds, between 7000 and 9000 pulls.</li>
                        <li>Set <code>rho</code> to 0.5: the regret of UCB drops to less than half. The proof above needs a wide bonus,
                            and on this problem a narrower one is enough.</li>
                        <li>Set <code>epsilon</code> to 0: the agent settles on whichever arm had the highest estimate early on, and its average regret
                            is about four times as large or more.</li>
                        <li>Switch <code>baseline</code> off: the gradient bandit loses more, because its steps have a larger
                            variance.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        다섯 agent가 같은 bandit을 각각 200번 독립적으로 실행한다. 곡선은 200번의 평균이다. 막대는 첫 번째 실행만
                        보여 주고, 위의 탭으로 agent를 고른다. 가장 좋은 arm의 평균은 항상 0.7이고 <code>gap</code>은 두 번째로 좋은 arm과의
                        차이다. Seed를 바꾸면 나머지 arm의 평균이 새로 정해진다.
                    </p>
                    <ul>
                        <li>기본 설정에서는 Thompson sampling의 regret이 가장 작다. 3000번 당겼을 때 regret이 가장 큰 것은 UCB1이지만, UCB1의
                            곡선은 점점 완만해지고 ε-greedy의 곡선은 직선에 가까워진다. <code>steps</code>를 10000으로 늘리면 대부분의
                            seed에서 7000번과 9000번 사이에 두 곡선이 엇갈린다.</li>
                        <li><code>rho</code>를 0.5로 줄이면 UCB의 regret이 절반 아래로 떨어진다. 위의 증명에는 넓은 bonus가 필요하지만 이
                            문제에서는 더 좁아도 충분하다.</li>
                        <li><code>epsilon</code>을 0으로 두면 처음에 좋아 보인 arm에 눌러앉는다. 평균 regret이 네 배 안팎이나 그 이상으로
                            커진다.</li>
                        <li><code>baseline</code>을 끄면 갱신량의 분산이 커져서 gradient bandit의 regret이 늘어난다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="bandit" fps={12}
                label={t("Five agents on one bandit", "bandit 하나를 푸는 다섯 agent")}
                xLabel={{en: "pulls", ko: "당긴 횟수"}}
                controls={[
                    {name: "arms", values: [2, 5, 10]},
                    {name: "gap", values: [0.03, 0.1, 0.3]},
                    {name: "steps", values: [3000, 10000]},
                    {name: "epsilon", values: [0, 0.01, 0.1]},
                    {name: "rho", values: [0.5, 2]},
                    {name: "q0", values: [1, 5]},
                    {name: "baseline", values: [true, false]},
                ]}
                charts={[
                    {
                        title: {en: "Cumulative regret", ko: "누적 regret"},
                        series: BANDIT_AGENTS.map((a) => ({metric: `regret_${a.metric}`, label: a.label})),
                    },
                    {
                        title: {en: "Share of pulls of the best arm", ko: "가장 좋은 arm을 당긴 비율"}, smooth: 5, yRange: [0, 1],
                        series: BANDIT_AGENTS.map((a) => ({metric: `optimal_${a.metric}`, label: a.label})),
                    },
                ]}
                scene={({frame}) => <BanditScene frame={frame}/>}
            />

            <h2>Implementation</h2>
            <Source section="foundations" slug="bandit" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    T. L. Lai, H. Robbins,{" "}
                    <a href="https://doi.org/10.1016/0196-8858(85)90002-8" target="_blank" rel="noopener noreferrer">
                        <em>Asymptotically Efficient Adaptive Allocation Rules</em></a>, Advances in Applied Mathematics 6(1), 1985.
                </li>
                <li>
                    P. Auer, N. Cesa-Bianchi, P. Fischer,{" "}
                    <a href="https://doi.org/10.1023/A:1013689704352" target="_blank" rel="noopener noreferrer">
                        <em>Finite-time Analysis of the Multiarmed Bandit Problem</em></a>, Machine Learning 47, 2002.
                </li>
                <li>
                    W. R. Thompson,{" "}
                    <a href="https://doi.org/10.1093/biomet/25.3-4.285" target="_blank" rel="noopener noreferrer">
                        <em>On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two
                            Samples</em></a>, Biometrika 25, 1933.
                </li>
                <li>
                    E. Kaufmann, N. Korda, R. Munos,{" "}
                    <a href="https://arxiv.org/abs/1205.4217" target="_blank" rel="noopener noreferrer">
                        <em>Thompson Sampling: An Asymptotically Optimal Finite Time Analysis</em></a>, ALT 2012.
                </li>
                <li>
                    G. Marsaglia, W. W. Tsang,{" "}
                    <a href="https://doi.org/10.1145/358407.358414" target="_blank" rel="noopener noreferrer">
                        <em>A Simple Method for Generating Gamma Variables</em></a>, ACM Transactions on Mathematical Software 26(3),
                    2000. {t("Used to sample the Beta posteriors.", "Beta posterior의 sample을 뽑는 데 쓴다.")}
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. {t("Chapter 2.", "2장.")}
                </li>
            </ul>
        </>
    )
}

export default BanditPage
