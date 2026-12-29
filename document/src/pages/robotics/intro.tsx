import PageLink from "../../components/PageLink";
import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

const RoboticsIntro = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The earlier sections used small tasks so that one idea could be seen at a time. Here the same ideas control robots with twelve or more motors, whose feet hit and leave the ground many times per second. The robots are simulated in
                    three dimensions while the page is open.
                </p>}
                ko={<p>
                    앞의 대분류에서는 개념을 하나씩 보려고 작은 과제를 썼다. 여기서는 같은 개념으로 모터가 열두 개 이상 달린 로봇을 움직인다. 발은
                    1초에도 몇 번씩 땅을 딛고 뗀다. 로봇은 페이지를 열어 둔 동안 3차원으로 시뮬레이션된다.
                </p>}
            />

            <h2>{t("The Control Problem", "제어 문제")}</h2>
            <T
                en={<p>
                    Given are a simulator of the robot and a command, for example a forward speed. A policy is sought that
                    maps sensor readings to joint commands and maximizes the expected return
                </p>}
                ko={<p>
                    주어진 것은 로봇의 시뮬레이터와 전진 속도 같은 command다. 센서 값을 관절 명령으로 바꾸면서 기대 return을 최대로 만드는 정책을 찾는다.
                </p>}
            />
            <BlockMath math="\max_\theta\; \mathbb{E}\Big[\sum_{t=0}^{T-1} \gamma^t\, r(x_t, a_t, c)\Big], \qquad a_t \sim \pi_\theta(\cdot \mid o_t, c), \quad o_t = h(x_t)"/>
            <Terms items={[
                ["\\theta", t("weights of the policy", "정책의 가중치")],
                ["x_t", t("state of the simulation: position, orientation, joint angles, and all velocities", "시뮬레이션의 상태. 위치, 자세, 관절 각도와 모든 속도")],
                ["o_t", <T en={<><strong>new term</strong>: observation, the part of the state that the policy receives</>} ko={<><strong>새로 추가된 항</strong>. 관측. 상태 가운데 정책이 받는 부분</>}/>],
                ["h", <T en={<><strong>new term</strong>: map from state to observation</>} ko={<><strong>새로 추가된 항</strong>. 상태를 관측으로 바꾸는 함수</>}/>],
                ["a_t", t("action, one number per controlled joint", "행동. 제어하는 관절마다 숫자 하나")],
                ["c", <T en={<><strong>new term</strong>: command: requested speed and turning rate</>} ko={<><strong>새로 추가된 항</strong>. command. 요청한 속도와 회전 속도</>}/>],
                ["r", t("reward: follows the command, and subtracts costs for posture and effort", "보상. Command를 잘 따르면 크고, 자세와 힘에 대한 penalty를 뺀다")],
                ["\\gamma", "discount factor"],
                ["T", t("steps until the time limit or a fall", "시간 제한이나 넘어짐까지의 스텝 수")],
                ["\\pi_\\theta", t("policy", "정책")],
            ]}/>
            <T
                en={<p>
                    The observation is not the full state, so strictly this is a partially observable problem. A real robot
                    does not measure the speed of its trunk or the friction of the floor. The inputs therefore include
                    quantities from which such things can be inferred, such as the previous action.
                </p>}
                ko={<p>
                    관측은 상태 전체가 아니므로 엄밀히 말하면 partially observable한 문제다. 실제 로봇은 몸통의 속도나 바닥의 마찰을 직접 재지 못한다. 그래서 직전 행동처럼 그런 값을
                    짐작하게 해 주는 양을 입력에 넣는다.
                </p>}
            />
            <h3>{t("Actions are joint targets", "행동은 관절의 목표 각도다")}</h3>
            <T
                en={<p>
                    The policy runs at 50 Hz and does not output torques. It sets a target angle, and a
                    proportional-derivative controller at every joint computes the torque in each simulation step:
                </p>}
                ko={<p>
                    정책은 50 Hz로 돌고 토크를 직접 내지 않는다. 목표 각도를 정하면 관절마다 있는 PD 제어기가 시뮬레이션 스텝마다 토크를 계산한다.
                </p>}
            />
            <BlockMath math="\tau = \mathrm{clip}\big(k_p\, (q^{\mathrm{target}} - q) - k_d\, \dot q,\; -\tau_{\max},\; \tau_{\max}\big)"/>
            <Terms items={[
                ["\\tau", <T en={<><strong>new term</strong>: torque of the joint</>} ko={<><strong>새로 추가된 항</strong>. 관절의 토크</>}/>],
                ["k_p, k_d", <T en={<><strong>new term</strong>: proportional and derivative gains</>} ko={<><strong>새로 추가된 항</strong>. 비례 gain과 미분 gain</>}/>],
                ["q^{\\mathrm{target}}", t("target angle set by the policy", "정책이 정한 목표 각도")],
                ["q, \\dot q", t("angle and velocity of the joint", "관절의 각도와 속도")],
                ["\\tau_{\\max}", <T en={<><strong>new term</strong>: torque limit of the motor</>} ko={<><strong>새로 추가된 항</strong>. 모터의 토크 한계</>}/>],
            ]}/>
            <T
                en={<p>
                    For the hip joints of the Go2 the model of this repository uses <InlineMath math="k_p = 50"/> N·m/rad,{" "}
                    <InlineMath math="k_d = 0.5"/> N·m·s/rad and a limit of 24 N·m. The action 1 shifts the target by 0.4
                    rad. If the joint is at rest at its nominal angle, the torque is <InlineMath math="50 \cdot 0.4 = 20"/>{" "}
                    N·m, just below the limit. For the hip and knee joints of the G1, <InlineMath math="k_p = 75"/>,{" "}
                    <InlineMath math="k_d = 2"/>, and an action of 1 shifts the target by 0.25 rad, which gives 18.75 N·m of
                    at least 88 N·m. The scale of the action thus decides how much of the motor the policy can use at first.
                    The controller also reacts to a disturbance within 4 ms, while the policy waits for its next step after
                    20 ms. A policy that outputs torques directly has to learn this stabilization itself.
                </p>}
                ko={<p>
                    이 저장소의 Go2 모델에서 hip 관절은 <InlineMath math="k_p = 50"/> N·m/rad, <InlineMath math="k_d = 0.5"/>{" "}
                    N·m·s/rad이고 토크 한계는 24 N·m다. 행동 1은 목표를 0.4 rad 옮긴다. 관절이 기준 각도에 멈춰 있다면 토크는{" "}
                    <InlineMath math="50 \cdot 0.4 = 20"/> N·m로 한계보다 조금 작다. G1의 hip과 무릎 관절은 <InlineMath math="k_p = 75"/>,{" "}
                    <InlineMath math="k_d = 2"/>이고, 행동 1은 목표를 0.25 rad 옮긴다. 토크는 18.75 N·m이고 한계는 88 N·m 이상이다. 학습 초반에 정책이 모터의
                    힘을 얼마나 쓸 수 있는지는 이렇게 행동의 크기에 따라 정해진다. 또 제어기는 4 ms 안에 외란에 반응하지만, 정책은 20 ms 뒤의 다음 스텝을 기다려야 한다. 토크를 직접 내는
                    정책은 이 안정화까지 스스로 배워야 한다.
                </p>}
            />

            <h2>{t("Why Walking Is Difficult", "보행이 어려운 이유")}</h2>
            <T
                en={<ul>
                    <li><strong>The trunk has no motor.</strong> Six degrees of freedom, the position and orientation of
                        the trunk, can only be moved by pushing the feet against the ground.</li>
                    <li><strong>Contacts switch.</strong> The equations of motion change whenever a foot lands or lifts, so a small
                        change of the policy can change the outcome of a rollout completely.</li>
                    <li><strong>A mistake ends the attempt.</strong> After a fall there is nothing more to learn from that
                        rollout.</li>
                    <li><strong>The reward does not describe the motion.</strong> It says how fast to move, not which leg to lift.
                        Standing still can be a local optimum.</li>
                </ul>}
                ko={<ul>
                    <li><strong>몸통에는 모터가 없다.</strong> 몸통의 위치와 자세를 정하는 6 DoF는 발로 땅을 밀어야만 움직인다.</li>
                    <li><strong>접촉이 바뀐다.</strong> 발이 닿거나 떨어질 때마다 운동 방정식이 달라진다. 그래서 정책을 조금만 바꿔도
                        rollout의 결과가 완전히 달라질 수 있다.</li>
                    <li><strong>실수하면 거기서 끝난다.</strong> 넘어진 뒤에는 그 rollout에서 더 배울 것이 없다.</li>
                    <li><strong>보상은 동작을 알려 주지 않는다.</strong> 얼마나 빨리 가야 하는지만 말하고, 어느 다리를 들어야 하는지는 말하지
                        않는다. 가만히 서 있는 것이 그럴듯한 local optimum이 되기도 한다.</li>
                </ul>}
            />
            <h2>{t("The Simulator", "시뮬레이터")}</h2>
            <T
                en={<p>
                    MuJoCo solves the joint and contact forces every 4 ms. The version compiled to WebAssembly runs inside the page
                    and simulates the Go2 more than a hundred times faster than real time on a laptop. The masses, joint limits and
                    torque limits are those of the public Go2 model. The file is about 6 MB and is downloaded only when a demo needs
                    it.
                </p>}
                ko={<p>
                    MuJoCo는 4 ms마다 관절의 힘과 접촉력을 푼다. WebAssembly로 빌드한 버전이 페이지 안에서 돌고, 노트북에서 Go2를 실제
                    시간보다 백 배 넘게 빠르게 시뮬레이션한다. 질량, 관절의 가동 범위, 토크 한계는 공개된 Go2 모델의 값이다. 파일이 약 6 MB라서
                    데모에 필요할 때만 받는다.
                </p>}
            />
            <h2>{t("Methods Used for Legged Robots", "다리 로봇에 쓰는 방법")}</h2>
            <T
                en={<p>
                    <PageLink slug="go2_walk">Go2 Walking with ARS</PageLink> uses a small linear policy and random search, which is enough
                    for a quadruped on flat ground and fits in a browser. A humanoid falls much more easily.{" "}
                    <PageLink slug="g1_walk">G1 Humanoid Walking with PPO</PageLink> uses a neural network, hundreds of simulated robots
                    and <PageLink slug="ppo">PPO</PageLink>, which is also the usual choice in research. For a real robot,{" "}
                    <PageLink slug="domain_randomization">domain randomization</PageLink> is added so that the policy tolerates the
                    differences between simulation and hardware.
                </p>}
                ko={<p>
                    <PageLink slug="go2_walk">ARS로 배우는 Go2 보행</PageLink>에서는 작은 선형 정책과 random search를 쓴다. 사족보행 로봇이
                    평지를 걷는 데에는 이것으로 충분하고 브라우저에서도 돌아간다. 휴머노이드는 훨씬 쉽게 넘어진다.{" "}
                    <PageLink slug="g1_walk">PPO로 배운 G1 휴머노이드 보행</PageLink>에서는 신경망과 시뮬레이션 로봇 수백 대,{" "}
                    <PageLink slug="ppo">PPO</PageLink>를 쓴다. 연구에서도 보통 이렇게 한다. 실제 로봇에 올릴 때는 시뮬레이션과 다른 점을 견디도록{" "}
                    <PageLink slug="domain_randomization">domain randomization</PageLink>을 더한다.
                </p>}
            />

            <h3>{t("Comparison of the two pages", "두 페이지의 비교")}</h3>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Property", "항목")}</th><th>{t("Go2 with ARS", "ARS로 배우는 Go2")}</th><th>{t("G1 with PPO", "PPO로 배운 G1")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("Policy", "정책")}</td>
                        <td>{t("matrix with 78 weights", "가중치 78개짜리 행렬")}</td>
                        <td>{t("neural network with about 24,000 weights", "가중치 약 24,000개짜리 신경망")}</td>
                    </tr>
                    <tr>
                        <td>{t("Inputs", "입력")}</td>
                        <td>{t("13, including the velocity of the trunk", "13개. 몸통의 속도가 들어 있다")}</td>
                        <td>{t("47, all measurable on a real robot", "47개. 모두 실제 로봇에서 잴 수 있다")}</td>
                    </tr>
                    <tr>
                        <td>{t("Outputs", "출력")}</td>
                        <td>{t("targets of 12 joints", "관절 12개의 목표")}</td>
                        <td>{t("targets of 12 leg joints; the arms follow the gait phase", "다리 관절 12개의 목표. 팔은 gait phase를 따른다")}</td>
                    </tr>
                    <tr>
                        <td>Exploration</td>
                        <td>{t("noise on the weights, fixed during a rollout", "가중치의 noise. Rollout 동안 고정")}</td>
                        <td>{t("noise on every action", "행동마다 noise")}</td>
                    </tr>
                    <tr>
                        <td>{t("Learning signal", "학습에 쓰는 신호")}</td>
                        <td>{t("return of a whole rollout", "Rollout 전체의 return")}</td>
                        <td>{t("advantage of every step", "스텝마다의 advantage")}</td>
                    </tr>
                    <tr>
                        <td>Value function</td>
                        <td>{t("none", "없음")}</td>
                        <td>{t("critic that also sees velocity and foot heights", "Critic. 속도와 발 높이도 받는다")}</td>
                    </tr>
                    <tr>
                        <td>{t("Control steps", "제어 스텝 수")}</td>
                        <td>{t("450,000 (2.5 hours of robot time)", "450,000 (로봇 시간으로 2.5시간)")}</td>
                        <td>{t("about 30 million (about a week)", "약 3천만 (약 일주일)")}</td>
                    </tr>
                    <tr>
                        <td>{t("Assumes", "가정")}</td>
                        <td>{t("flat floor, exact model, velocity known", "평평한 바닥, 정확한 모델, 속도를 앎")}</td>
                        <td>{t("flat floor, exact model", "평평한 바닥, 정확한 모델")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    Random search ignores which step of a rollout was good. With 78 weights this is affordable, since every
                    rollout still tells something about every weight. With tens of thousands of weights the information of
                    one return is spread too thin, and the advantage of every single step is worth the effort of learning a
                    critic.
                </p>}
                ko={<p>
                    Random search는 rollout의 어느 스텝이 좋았는지 보지 않는다. 가중치가 78개라면 그래도 괜찮다. Rollout 하나가 모든 가중치에 대해 조금씩은 알려 주기 때문이다.
                    가중치가 수만 개라면 return 하나의 정보로는 부족하다. 이때는 critic을 학습해서라도 스텝마다 advantage를 구할 만하다.
                </p>}
            />
            <h3>{t("Notation and reading order", "표기와 읽는 순서")}</h3>
            <T
                en={<>
                    <ul>
                        <li>
                            <InlineMath math="q"/> is a joint angle and <InlineMath math="\dot q"/> its velocity.{" "}
                            <InlineMath math="Q"/> is never used for a value here.
                        </li>
                        <li>
                            <InlineMath math="\phi"/> is the gait phase, a clock that tells the policy where it is in the
                            stride.
                        </li>
                        <li>
                            The reference motion is a fixed function of the phase to which the action is added. It is not a
                            recorded motion to be imitated.
                        </li>
                    </ul>
                    <p>
                        Read the Go2 page first. It introduces the action, the reference motion and the reward terms with a
                        policy that fits in one matrix. The G1 page assumes PPO and generalized advantage estimation, and adds
                        the critic with extra inputs, mirrored samples, and a reward that had to be repaired several times.
                        Domain Randomization in the previous section covers what neither page does: a model that differs from
                        the real robot.
                    </p>
                </>}
                ko={<>
                    <ul>
                        <li>
                            <InlineMath math="q"/>는 관절 각도, <InlineMath math="\dot q"/>는 관절 속도다. 여기서는 <InlineMath math="Q"/>를
                            value의 뜻으로 쓰지 않는다.
                        </li>
                        <li>
                            <InlineMath math="\phi"/>는 gait phase다. 걸음의 어느 순간인지 정책에 알려 주는 시계다.
                        </li>
                        <li>
                            Reference motion은 phase의 정해진 함수이고, 여기에 행동을 더한다. 흉내 내야 할 기록된 동작이 아니다.
                        </li>
                    </ul>
                    <p>
                        Go2 페이지를 먼저 읽는다. 행렬 하나로 된 정책으로 행동, reference motion, 보상의 각 항을 소개한다. G1 페이지는 PPO와 generalized advantage
                        estimation을 안다고 가정한다. 입력을 더 받는 critic, 좌우를 뒤집은 sample, 여러 번 고쳐야 했던 보상이 추가된다. 두 페이지 모두 모델이 실제 로봇과 다른 경우는
                        다루지 않는다. 앞 대분류의 Domain Randomization에서 이 문제를 다룬다.
                    </p>
                </>}
            />
        </>
    )
}

export default RoboticsIntro
