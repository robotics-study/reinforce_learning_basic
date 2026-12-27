import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {RobustnessScene} from "../../components/lab/scenes_frontier";
import {NOMINAL} from "../../libs/rl/envs/variable_cartpole";
import Ref from "./Ref";
import python from "../../../../python/rl/frontier/domain_randomization.py?raw";
import typescript from "../../libs/rl/algorithms/frontier/domain_randomization.ts?raw";

const PSEUDOCODE = `choose a range [low, high] for every uncertain constant
repeat:
    for N steps:
        at the start of an episode: draw xi from the range, build that simulator   # 1
        act with pi(a | o), where o does not contain xi                            # 2
    update pi with PPO on the whole batch                                          # 3
    now and then: test pi on a grid of fixed xi, one by one                        # 4`

const SYSID = "\\hat\\xi = \\arg\\min_{\\xi} \\sum_t \\big\\lVert s^{\\mathrm{real}}_{t+1} - f_\\xi(s^{\\mathrm{real}}_t, a_t) \\big\\rVert^2"
const DR = "J(\\pi) = \\mathbb{E}_{\\xi \\sim p}\\big[J_\\xi(\\pi)\\big], \\qquad J_\\xi(\\pi) = \\mathbb{E}_{\\pi,\\, P_\\xi}\\Big[\\sum_t \\gamma^t r_t\\Big]"
const ROBUST = "\\max_\\pi\\; \\min_{\\xi \\in \\Xi}\\; J_\\xi(\\pi)"
const RMA = "z_t = \\mu(e_t), \\qquad \\hat z_t = \\phi(s_{t-k:t-1}, a_{t-k:t-1}), \\qquad \\min_\\phi\\; \\mathbb{E}\\,\\lVert \\hat z_t - z_t \\rVert^2"
const REGRET = "\\Delta(\\xi) = J^*_\\xi - J_\\xi(\\pi) \\ge 0, \\qquad \\varepsilon = \\mathbb{E}_{\\xi \\sim p}[\\Delta(\\xi)]"
const SHIFT = "\\mathbb{E}_{\\xi \\sim q}[\\Delta(\\xi)] = \\sum_\\xi q(\\xi)\\Delta(\\xi) \\le \\kappa \\sum_\\xi p(\\xi)\\Delta(\\xi) = \\kappa\\,\\varepsilon"
const POINT = "\\Delta(\\xi_0) \\le \\frac{\\varepsilon}{p(\\xi_0)}"

const DomainRandomizationPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Reinforcement learning needs more trial and error than a real robot can withstand, so robots are trained in
                    simulation. The simulator is never exactly right. Masses, friction, motor strength, and delays differ, and a
                    policy that was tuned to one set of constants can fail on another. Domain randomization trains on many sets at
                    once, so that the real system looks like one more sample.
                </p>}
                ko={<p>
                    강화학습에 필요한 시행착오를 실제 로봇은 견디지 못한다. 그래서 시뮬레이션에서 학습시킨다. 시뮬레이터가 정확히 맞는 경우는 없다.
                    질량, 마찰, 모터의 힘, 지연이 실제와 다르고, 한 벌의 상수에 맞춘 정책은 다른 상수에서 실패할 수 있다. Domain
                    Randomization은 상수를 여러 벌로 바꿔 가며 학습한다. 실제 시스템도 그중 하나처럼 보이게 하려는 것이다.
                </p>}
            />

            <h2>{t("The Reality Gap", "Reality gap")}</h2>
            <T
                en={<>
                    <p>
                        Write <InlineMath math="\xi"/> for everything the simulator has to assume: lengths, masses, friction
                        coefficients, latencies. Each value defines a different MDP with transition probabilities{" "}
                        <InlineMath math="P_\xi"/>. The drop in return between the simulated and the real MDP is called the{" "}
                        <em>reality gap</em> or sim-to-real gap.
                    </p>
                    <p>
                        The first response is to measure better. <em>System identification</em> records trajectories on the robot and
                        fits the constants:
                    </p>
                    <BlockMath math={SYSID}/>
                    <Terms items={[
                        ["\\xi, \\hat\\xi", "physical constants of the simulator, and their estimate"],
                        ["s^{\\mathrm{real}}_t", "state recorded on the real system"],
                        ["a_t", "action that was applied"],
                        ["f_\\xi", "one step of the simulator with the constants ξ"],
                    ]}/>
                    <p>
                        This is worth doing, and it has limits. Friction changes with the floor, batteries drain, and some effects have
                        no parameter in the simulator at all. Hwangbo et al. (2019) measured what they could, learned a network model of
                        the actuators from real data, and randomized what was left.
                    </p>
                </>}
                ko={<>
                    <p>
                        시뮬레이터가 가정해야 하는 것을 모두 묶어 <InlineMath math="\xi"/>로 쓰자. 길이, 질량, 마찰 계수, 지연 시간 같은 것이다. 값마다
                        transition probability <InlineMath math="P_\xi"/>가 다른 MDP가 하나씩 생긴다. 시뮬레이션의 MDP와 실제 MDP에서 얻는 return의 차이를{" "}
                        <em>reality gap</em> 또는 sim-to-real gap이라고 한다.
                    </p>
                    <p>
                        먼저 더 정확히 재는 방법이 있다. <em>System identification</em>은 로봇의 trajectory를 기록하고 거기에 상수를 맞춘다.
                    </p>
                    <BlockMath math={SYSID}/>
                    <Terms items={[
                        ["\\xi, \\hat\\xi", "시뮬레이터의 물리 상수와 그 추정값"],
                        ["s^{\\mathrm{real}}_t", "실제 시스템에서 기록한 상태"],
                        ["a_t", "그때 준 행동"],
                        ["f_\\xi", "상수가 ξ인 시뮬레이터의 한 스텝"],
                    ]}/>
                    <p>
                        해 볼 가치가 있지만 한계도 있다. 마찰은 바닥에 따라 바뀌고 배터리는 닳는다. 시뮬레이터에 해당하는 상수가 아예 없는 현상도 있다.
                        Hwangbo et al.(2019)은 잴 수 있는 것은 재고, actuator는 실제 데이터로 신경망 모델을 학습하고, 남은 것은 randomize했다.
                    </p>
                </>}
            />

            <h2>{t("Randomizing the Dynamics", "Dynamics randomization")}</h2>
            <T
                en={<>
                    <p>
                        Domain randomization admits that <InlineMath math="\xi"/> is unknown and optimizes the average over a
                        distribution of plausible values:
                    </p>
                    <BlockMath math={DR}/>
                    <Terms items={[
                        ["\\pi", "policy; it does not see ξ"],
                        ["p", <><strong>new term</strong>: distribution of the constants during training, chosen by the designer</>],
                        ["J_\\xi(\\pi)", "expected return of π in the system with constants ξ"],
                        ["P_\\xi", "transition probabilities of that system"],
                        ["r_t, \\gamma", "reward at step t, and discount factor"],
                        ["J(\\pi)", "the objective: average return over the distribution"],
                    ]}/>
                    <p>
                        Tobin et al. (2017) introduced the name for textures, lights, and camera positions, to train an object detector
                        on synthetic images. Peng et al. (2017) randomized the dynamics of a pushing task. The strict alternative
                        is robust control, which optimizes the worst case:
                    </p>
                    <BlockMath math={ROBUST}/>
                    <Terms items={[
                        ["\\pi", "policy"],
                        ["\\Xi", "set of constants that must be handled"],
                        ["J_\\xi(\\pi)", "expected return of π in the system with constants ξ"],
                    ]}/>
                    <p>
                        The average is easier, because every episode is an unbiased sample of it and any RL algorithm applies unchanged.
                        The price is that it accepts a rare failure. EPOpt (Rajeswaran et al., 2017) lies between the two and trains
                        on the worst fraction of the sampled episodes.
                    </p>
                    <p>
                        The width of <InlineMath math="p"/> is the main decision. If it is too narrow, the real system lies outside. If it is too wide, one
                        policy has to serve incompatible systems, becomes cautious, and may learn nothing. Automatic domain
                        randomization (OpenAI, 2019) starts narrow and widens the range whenever the policy performs well enough.
                        SimOpt (Chebotar et al., 2018) shifts the distribution toward a few real trajectories.
                    </p>
                </>}
                ko={<>
                    <p>
                        Domain Randomization은 <InlineMath math="\xi"/>를 모른다고 인정하고, 그럴듯한 값들의 분포에 대한 평균을 최대화한다.
                    </p>
                    <BlockMath math={DR}/>
                    <Terms items={[
                        ["\\pi", "정책. ξ를 보지 못한다"],
                        ["p", <><strong>새로 추가된 항</strong>. 학습할 때 쓰는 상수의 분포. 설계자가 정한다</>],
                        ["J_\\xi(\\pi)", "상수가 ξ인 시스템에서 π가 얻는 return의 기댓값"],
                        ["P_\\xi", "그 시스템의 transition probability"],
                        ["r_t, \\gamma", "스텝 t의 보상과 discount factor"],
                        ["J(\\pi)", "objective. 분포에 대한 return의 평균이다"],
                    ]}/>
                    <p>
                        이 이름은 Tobin et al.(2017)이 붙였다. 합성 영상으로 물체 검출기를 학습시키면서 무늬, 조명, 카메라 위치를 무작위로 바꿨다.
                        Peng et al.(2017)은 물체를 미는 과제의 dynamics를 randomize했다. 더 엄격한 대안은 최악의 경우를 최적화하는 robust control이다.
                    </p>
                    <BlockMath math={ROBUST}/>
                    <Terms items={[
                        ["\\pi", "정책"],
                        ["\\Xi", "감당해야 하는 상수들의 집합"],
                        ["J_\\xi(\\pi)", "상수가 ξ인 시스템에서 π가 얻는 return의 기댓값"],
                    ]}/>
                    <p>
                        평균 쪽이 다루기 쉽다. Episode 하나하나가 평균의 편향 없는 sample이라 어떤 RL 알고리즘이든 그대로 쓸 수 있다. 대신 드물게 일어나는
                        실패를 눈감아 준다. EPOpt(Rajeswaran et al., 2017)는 둘의 중간이다. 뽑은 episode 가운데 성적이 가장 나쁜 일부로만
                        학습한다.
                    </p>
                    <p>
                        가장 중요한 결정은 <InlineMath math="p"/>의 폭이다. 너무 좁으면 실제 시스템이 범위 밖에 놓인다. 너무 넓으면 서로 맞지 않는
                        시스템들을 정책 하나로 감당해야 해서 움직임이 소극적으로 변하고, 아예 배우지 못하기도 한다. Automatic domain
                        randomization(OpenAI, 2019)은 좁은 범위에서 시작해 정책이 충분히 잘할 때마다 넓힌다. SimOpt(Chebotar et al.,
                        2018)는 실제 trajectory 몇 개를 보고 분포를 옮긴다.
                    </p>
                </>}
            />

            <h2>{t("Teacher Policies and Online Adaptation", "Teacher policy와 online adaptation")}</h2>
            <T
                en={<>
                    <p>
                        A single policy for all systems is a compromise. A recurrent or history-based policy can do better: a few steps of motion reveal
                        how the robot responds, and the policy can adjust. In simulation the constants are known, so this can be
                        turned into supervised learning. A <em>teacher</em> is trained with access to privileged information, and a{" "}
                        <em>student</em> learns to reproduce it from sensor history (Lee et al., 2020). Rapid Motor Adaptation (Kumar et
                        al., 2021) does this with a latent vector:
                    </p>
                    <BlockMath math={RMA}/>
                    <Terms items={[
                        ["e_t", "true constants of the simulated episode: friction, payload, motor strength, …"],
                        ["\\mu", "encoder trained together with the policy π(a | s, a_prev, z) by RL"],
                        ["z_t", "latent vector (extrinsics) that the policy receives"],
                        ["\\phi", <><strong>new term</strong>: adaptation module, which estimates z from recent motion</>],
                        ["\\hat z_t", "estimate that replaces z on the robot, where e is unknown"],
                        ["s_{t-k:t-1}, a_{t-k:t-1}", "the last k states and actions"],
                    ]}/>
                    <p>
                        On the quadruped the adaptation module runs at 10 Hz and the policy at 100 Hz. Recent work on humanoids adds
                        real data. ASAP (He et al., 2025) learns a residual action model that corrects the
                        simulator and then fine-tunes the policy in it. FADA (Xie et al., 2026) keeps the planning part of the policy
                        frozen and adapts only an inverse dynamics model, with about two minutes of data from the target system.
                        Randomization remains the starting point of such pipelines, and the real data corrects the remaining difference.
                    </p>
                </>}
                ko={<>
                    <p>
                        모든 시스템에 같은 반응을 하는 정책은 절충안이다. 기억이 있는 정책은 더 잘할 수 있다. 몇 스텝만 움직여 보면 로봇이 어떻게
                        반응하는지 드러나므로 거기에 맞춰 행동을 바꾼다. 시뮬레이션에서는 상수를 알고 있으니 이것을 supervised learning으로 만들 수 있다. privileged information을 볼 수 있는 <em>teacher</em>를 먼저 학습시키고, <em>student</em>가 센서 기록만으로 teacher를 따라 하게 한다(Lee et
                        al., 2020). Rapid Motor Adaptation(Kumar et al., 2021)은 latent vector를 써서 이 일을 한다.
                    </p>
                    <BlockMath math={RMA}/>
                    <Terms items={[
                        ["e_t", "시뮬레이션 episode의 실제 상수. 마찰, 짐의 무게, 모터의 힘 등"],
                        ["\\mu", "정책 π(a | s, a_prev, z)와 함께 RL로 학습하는 encoder"],
                        ["z_t", "정책이 받는 latent vector(extrinsics)"],
                        ["\\phi", <><strong>새로 추가된 항</strong>. 최근 움직임으로 z를 추정하는 adaptation module</>],
                        ["\\hat z_t", "e를 모르는 실제 로봇에서 z 대신 쓰는 추정값"],
                        ["s_{t-k:t-1}, a_{t-k:t-1}", "최근 k스텝의 상태와 행동"],
                    ]}/>
                    <p>
                        사족 로봇에서 adaptation module은 10 Hz, 정책은 100 Hz로 돈다. 최근의 휴머노이드 연구들은 실제 데이터를 더한다.
                        ASAP(He et al., 2025)는 시뮬레이터를 보정하는 residual 행동 모델을 학습하고, 보정된 시뮬레이터에서 정책을 다시 다듬는다.
                        FADA(Xie et al., 2026)는 정책의 planning 부분을 고정하고 inverse dynamics model만 바꾸는데, 대상 시스템의 데이터 2분 정도를 쓴다. 이런
                        방법들도 출발점은 domain randomization이고, 거기서 해결되지 않은 차이를 실제 데이터로 메운다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No data from the real system is needed</strong> for training. This also means that nothing in training
                        tells you whether the range contains it.</li>
                    <li><strong>The guarantee is about the average.</strong> A small average regret bounds the regret at one value only
                        through the probability of that value (proof below).</li>
                    <li><strong>Only what is modelled can be randomized.</strong> Noise on the friction does not help against a flexible
                        gearbox that the simulator lacks. Random forces are often added as a rough substitute.</li>
                    <li><strong>Cost</strong>: the algorithm is unchanged, but the problem is harder and usually needs more samples.
                        Simulators that run thousands of robots in parallel make this affordable.</li>
                    <li><strong>The hidden constant makes the problem partially observable.</strong> The best response in general
                        depends on the history, so a memoryless policy can fall short of the best possible one.</li>
                </ul>}
                ko={<ul>
                    <li><strong>학습에 실제 시스템의 데이터가 필요 없다.</strong> 그래서 정한 범위에 실제 시스템이 들어 있는지도 학습 과정에서는 알 수
                        없다.</li>
                    <li><strong>보장은 평균에 대한 것이다.</strong> 평균 regret이 작아도 어떤 한 값에서의 regret은 그 값의 확률을 통해서만
                        제한된다(아래 증명).</li>
                    <li><strong>모델에 있는 것만 randomize할 수 있다.</strong> 시뮬레이터에 기어박스의 유연성이 없다면 마찰을 아무리 흔들어도 소용이
                        없다. 대충이나마 대신하려고 무작위 외력을 더하는 일이 많다.</li>
                    <li><strong>비용</strong>: 알고리즘은 그대로지만 문제가 어려워져 대개 sample이 더 든다. 로봇 수천 대를 병렬로 돌리는
                        시뮬레이터가 이 비용을 감당하게 해 준다.</li>
                    <li><strong>상수가 숨어 있으므로 partially observable 문제가 된다.</strong> 최선의 반응은 일반적으로 지난 기록에 따라 달라진다. 기억이 없는
                        정책은 최선에 못 미칠 수 있다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Any RL algorithm works. Only the reset of the environment changes. We use PPO with small networks.
                </p>}
                ko={<p>어떤 RL 알고리즘이든 쓸 수 있다. 바뀌는 것은 환경을 초기화하는 부분뿐이다. 여기서는 작은 신경망과 PPO를 쓴다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Draw once per episode and keep the value until the episode ends. A new value in every step would act like noise that
                        averages out, and no policy could adapt to it. Lengths and forces are drawn uniformly in the logarithm,
                        because half and double are comparable changes.</li>
                    <li>The policy must not receive anything it will not have on the robot. The critic may, since it is
                        discarded after training (<em>asymmetric actor-critic</em>). Our critic sees only the state.</li>
                    <li>A batch mixes many systems. Harder systems give short episodes and therefore few samples, so they are
                        underrepresented in the batch.</li>
                    <li>Look at the whole curve and not at the mean return in training. The average hides a narrow region of failure.</li>
                </ol>}
                ko={<ol>
                    <li>상수는 episode마다 한 번 뽑고 episode가 끝날 때까지 유지한다. 스텝마다 새로 뽑으면 평균으로 지워지는 noise가 될 뿐이고, 어떤 정책도
                        거기에 적응할 수 없다. 길이와 힘은 절반과 두 배가 비슷한 크기의 변화이므로 log 위에서 균등하게 뽑는다.</li>
                    <li>실제 로봇에서 얻을 수 없는 정보를 정책에 주면 안 된다. Critic에는 줘도 된다. 학습이 끝나면 버리기
                        때문이다(<em>asymmetric actor-critic</em>). 이 구현의 critic은 상태만 본다.</li>
                    <li>Batch 하나에 여러 시스템이 섞인다. 어려운 시스템은 episode가 짧아 sample이 적게 모이고, batch에서 차지하는 몫도 작아진다.</li>
                    <li>학습 중의 평균 return 대신 곡선 전체를 본다. 평균만 보면 좁은 구간의 실패가 드러나지 않는다.</li>
                </ol>}
            />

            <Proof title={t("What a small average regret says about the real system", "평균 regret이 작을 때 실제 시스템에 대해 말할 수 있는 것")}>
                <T
                    en={<>
                        <p>
                            Assume finitely many constants <InlineMath math="\xi"/> with training probabilities{" "}
                            <InlineMath math="p(\xi)"/>. For a trained policy define
                        </p>
                        <BlockMath math={REGRET}/>
                        <Terms items={[
                            ["J^*_\\xi", "best return possible in system ξ by a policy that knows ξ"],
                            ["J_\\xi(\\pi)", "return of the trained policy in system ξ"],
                            ["\\Delta(\\xi)", "regret in system ξ"],
                            ["\\varepsilon", "average regret over the training distribution p"],
                        ]}/>
                        <p>
                            <strong>Step 1.</strong> Let the real systems follow another distribution <InlineMath math="q"/> with{" "}
                            <InlineMath math="q(\xi) \le \kappa\, p(\xi)"/> for all <InlineMath math="\xi"/>. The regret is
                            nonnegative, so
                        </p>
                        <BlockMath math={SHIFT}/>
                        <Terms items={[
                            ["q", "distribution of the systems met after training"],
                            ["\\kappa", "largest ratio q(ξ)/p(ξ)"],
                            ["p, \\Delta, \\varepsilon", "training distribution, regret, and its average under p"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> One particular robot <InlineMath math="\xi_0"/> is the case where{" "}
                            <InlineMath math="q"/> puts all its mass there, and <InlineMath math="\kappa = 1/p(\xi_0)"/>:
                        </p>
                        <BlockMath math={POINT}/>
                        <Terms items={[
                            ["\\xi_0", "constants of the real robot"],
                            ["\\Delta(\\xi_0)", "regret on that robot"],
                            ["\\varepsilon", "average regret in training"],
                            ["p(\\xi_0)", "probability of these constants in training"],
                        ]}/>
                        <p>
                            <strong>Conclusion.</strong> The bound gets weaker as the distribution spreads out, and it says nothing if{" "}
                            <InlineMath math="p(\xi_0) = 0"/>. Both ways of choosing the range badly are visible in it. Also note that{" "}
                            <InlineMath math="\varepsilon"/> cannot in general be made zero, because <InlineMath math="\pi"/> does not
                            know <InlineMath math="\xi"/>. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            상수 <InlineMath math="\xi"/>가 유한 개이고 학습할 때의 확률이 <InlineMath math="p(\xi)"/>라고 가정한다. 학습한
                            정책에 대해 다음과 같이 정의한다.
                        </p>
                        <BlockMath math={REGRET}/>
                        <Terms items={[
                            ["J^*_\\xi", "ξ를 아는 정책이 시스템 ξ에서 얻을 수 있는 가장 큰 return"],
                            ["J_\\xi(\\pi)", "학습한 정책이 시스템 ξ에서 얻는 return"],
                            ["\\Delta(\\xi)", "시스템 ξ에서의 regret"],
                            ["\\varepsilon", "학습 분포 p에 대한 regret의 평균"],
                        ]}/>
                        <p>
                            <strong>1단계.</strong> 실제 시스템이 다른 분포 <InlineMath math="q"/>를 따르고, 모든{" "}
                            <InlineMath math="\xi"/>에서 <InlineMath math="q(\xi) \le \kappa\, p(\xi)"/>라고 하자. Regret은 음수가 아니므로
                            다음이 성립한다.
                        </p>
                        <BlockMath math={SHIFT}/>
                        <Terms items={[
                            ["q", "학습이 끝난 뒤 만나는 시스템의 분포"],
                            ["\\kappa", "비율 q(ξ)/p(ξ)의 최댓값"],
                            ["p, \\Delta, \\varepsilon", "학습 분포, regret, p에 대한 regret의 평균"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 로봇 한 대 <InlineMath math="\xi_0"/>만 생각하는 것은 <InlineMath math="q"/>의 확률이
                            모두 그 값에 몰린 경우다. 이때 <InlineMath math="\kappa = 1/p(\xi_0)"/>이다.
                        </p>
                        <BlockMath math={POINT}/>
                        <Terms items={[
                            ["\\xi_0", "실제 로봇의 상수"],
                            ["\\Delta(\\xi_0)", "그 로봇에서의 regret"],
                            ["\\varepsilon", "학습할 때의 평균 regret"],
                            ["p(\\xi_0)", "학습할 때 이 상수가 나올 확률"],
                        ]}/>
                        <p>
                            <strong>결론.</strong> 분포를 넓게 펼칠수록 상한이 느슨해지고, <InlineMath math="p(\xi_0) = 0"/>이면 아무것도 말해
                            주지 못한다. 범위를 잘못 정하는 두 경우가 모두 이 식에 나타난다. <InlineMath math="\pi"/>는{" "}
                            <InlineMath math="\xi"/>를 모르므로 <InlineMath math="\varepsilon"/>을 0으로 만들 수 없는 것이 보통이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Two policies learn to balance a cart-pole for 200 steps with the same number of samples. One always trains on
                        the nominal pole, the other gets a new pole in every episode. The curve tests both on poles with a half length
                        between 0.1 m and 5 m. It stands in for the real robot whose constant we do not know. In six seeds the randomized
                        policy averaged 179 to 197 steps over the whole range. The fixed one averaged 118 to 138 and dropped the
                        longest poles after about 30 steps.
                    </p>
                    <ul>
                        <li>Set <code>iters</code> to 100. The fixed policy keeps its 200 steps on the nominal pole and usually gets{" "}
                            <em>worse</em> elsewhere: its average fell to between 86 and 155 in five seeds. The randomized one
                            reached 195 to 200.</li>
                        <li>Set <code>width</code> to 0.3. The range is too small and most seeds weaken or fail at 4 to 5 m.</li>
                        <li>Set <code>axis</code> to <code>delay</code>. The gain is smaller, and with six steps of delay both policies
                            fail. No choice of training distribution makes an almost uncontrollable system easy.</li>
                        <li>Set <code>axis</code> to <code>force</code>. Both policies are good nearly everywhere. This constant hardly
                            matters here, and randomizing it brings no benefit.</li>
                        <li><code>privileged</code> tells the randomized policy the true constant. In this task it did not help and
                            learning was slower, because one reaction already suits all poles.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        두 정책이 같은 수의 sample로 cart-pole을 200스텝 동안 세우는 법을 배운다. 하나는 항상 기준 막대로만 학습하고, 다른 하나는 episode마다
                        새 막대를 받는다. 그래프는 길이의 절반이 0.1 m에서 5 m 사이인 막대들로 두 정책을 시험한 결과다. 상수를 모르는 실제 로봇을 대신하는
                        시험이다. Seed 여섯 개에서 randomize한 정책은 전 범위에서 평균 179~197스텝을 버텼다. 고정된 막대로 배운 정책은 평균 118~138스텝이었고,
                        가장 긴 막대는 30스텝쯤 만에 쓰러뜨렸다.
                    </p>
                    <ul>
                        <li><code>iters</code>를 100으로 늘리면 고정 정책은 기준 막대에서는 200스텝을 유지하지만 다른 막대에서는 대개 오히려{" "}
                            <em>나빠진다</em>. Seed 다섯 개에서 평균이 86~155스텝으로 떨어졌다. Randomize한 정책은 195~200스텝까지 올랐다.</li>
                        <li><code>width</code>를 0.3으로 두면 범위가 너무 좁다. 대부분의 seed가 4~5 m 막대에서 약해지거나 실패한다.</li>
                        <li><code>axis</code>를 <code>delay</code>로 바꾸면 randomization의 효과가 줄고, 지연이 6스텝이면 둘 다 실패한다. 거의 제어할 수 없는
                            시스템은 학습 분포를 어떻게 정해도 쉬워지지 않는다.</li>
                        <li><code>axis</code>를 <code>force</code>로 바꾸면 두 정책 모두 거의 모든 곳에서 잘한다. 이 과제에서는 별로 중요하지 않은
                            상수라서 randomize해도 얻는 것이 없다.</li>
                        <li><code>privileged</code>는 randomize한 정책에 실제 상수를 알려 준다. 이 과제에서는 도움이 되지 않았고 학습이 느려졌다. 한 가지
                            반응만으로 이미 모든 막대를 다룰 수 있기 때문이다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="domain_randomization" fps={6}
                label={t("One pole against many poles", "막대 하나로 배운 정책과 여러 막대로 배운 정책")}
                xLabel={{en: "environment steps per policy", ko: "정책마다 쓴 환경 스텝"}}
                controls={[
                    {name: "axis", values: ["length", "force", "delay"]},
                    {name: "width", values: [0, 0.3, 1]},
                    {name: "iters", values: [40, 100]},
                    {name: "privileged", values: [false, true]},
                ]}
                charts={[
                    {
                        title: {en: "Steps survived, averaged over the test range", ko: "시험 범위 전체의 평균 스텝 수"}, yRange: [0, 200],
                        series: [
                            {metric: "random_mean", label: {en: "randomized", ko: "randomized"}},
                            {metric: "fixed_mean", label: {en: "fixed", ko: "고정"}},
                        ],
                    },
                    {
                        title: {en: "Steps survived on the nominal system", ko: "기준 시스템에서 버틴 스텝 수"}, yRange: [0, 200],
                        series: [
                            {metric: "random_nominal", label: {en: "randomized", ko: "randomized"}},
                            {metric: "fixed_nominal", label: {en: "fixed", ko: "고정"}},
                        ],
                    },
                ]}
                scene={({frame, params}) => {
                    const axis = String(params.axis) as keyof typeof NOMINAL
                    return (
                        <RobustnessScene values={frame.arrays.values} fixed={frame.arrays.fixed} random={frame.arrays.random}
                                         range={frame.arrays.range} nominal={NOMINAL[axis]} axis={axis}/>
                    )
                }}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    Simplifications: one constant at a time instead of dozens, no sensor noise, no memory in the policy, and a second
                    simulator setting plays the part of the real robot. Real transfer also has to cope with effects that no parameter
                    describes.
                </p>}
                ko={<p>
                    단순화한 점은 다음과 같다. 상수를 수십 개가 아니라 한 번에 하나만 바꾼다. 센서 noise가 없고 정책에 기억이 없다. 실제 로봇 대신 상수가 다른
                    시뮬레이터로 시험한다. 실제로 옮길 때는 어떤 상수로도 표현되지 않는 현상까지 감당해야 한다.
                </p>}
            />
            <Source section="frontier" slug="domain_randomization" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <Ref authors="J. Tobin et al." title="Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World"
                     href="https://doi.org/10.1109/IROS.2017.8202133" venue="IROS 2017"/>
                <Ref authors="X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel" title="Sim-to-Real Transfer of Robotic Control with Dynamics Randomization"
                     href="https://arxiv.org/abs/1710.06537" venue="2017"/>
                <Ref authors="A. Rajeswaran et al." title="EPOpt: Learning Robust Neural Network Policies Using Model Ensembles"
                     href="https://arxiv.org/abs/1610.01283" venue="ICLR 2017"/>
                <Ref authors="Y. Chebotar et al." title="Closing the Sim-to-Real Loop: Adapting Simulation Randomization with Real World Experience"
                     href="https://arxiv.org/abs/1810.05687" venue="2018"/>
                <Ref authors="J. Hwangbo et al." title="Learning agile and dynamic motor skills for legged robots"
                     href="https://arxiv.org/abs/1901.08652" venue="Science Robotics, 2019"/>
                <Ref authors="OpenAI et al." title="Solving Rubik's Cube with a Robot Hand"
                     href="https://arxiv.org/abs/1910.07113" venue="2019"/>
                <Ref authors="J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter" title="Learning Quadrupedal Locomotion over Challenging Terrain"
                     href="https://doi.org/10.1126/scirobotics.abc5986" venue="Science Robotics, 2020"/>
                <Ref authors="A. Kumar, Z. Fu, D. Pathak, J. Malik" title="RMA: Rapid Motor Adaptation for Legged Robots"
                     href="https://arxiv.org/abs/2107.04034" venue="RSS 2021"/>
                <Ref authors="T. He et al." title="ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills"
                     href="https://arxiv.org/abs/2502.01143" venue="RSS 2025"/>
                <Ref authors="A. Xie et al." title="FADA: Few-Shot Domain Adaptation via Dynamics Alignment for Humanoid Control"
                     href="https://arxiv.org/abs/2606.28476" venue="2026"/>
            </ul>
        </>
    )
}

export default DomainRandomizationPage
