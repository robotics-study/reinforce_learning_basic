import PageLink from "../../components/PageLink";
import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import CodeTabs from "../../components/CodeTabs";
import HumanoidLab from "../../components/lab/HumanoidLab";
import trainer from "../../../../python/rl/robotics/g1_train.py?raw";
import python from "../../../../python/rl/robotics/g1_walk.py?raw";
import typescript from "../../libs/rl/algorithms/robotics/g1_walk.ts?raw";

const REPO = "https://github.com/robotics-study/reinforce_learning_basic/blob/main"
const FILES = {
    trainer: "python/rl/robotics/g1_train.py",
    python: "python/rl/robotics/g1_walk.py",
    typescript: "document/src/libs/rl/algorithms/robotics/g1_walk.ts",
}

const PSEUDOCODE = `actor(47 inputs), critic(53 inputs), log_std
repeat:
    difficulty = min(1, 3 * steps done / steps planned)                       # 1
    672 robots walk 24 control steps each with a ~ N(actor(o), std)           # 2
        now and then: push the robot, change the command
    A = GAE of the rewards, bootstrapping at time limits                      # 3
    append the mirrored copy of every sample                                  # 4
    old = log pi(a | o) of the original samples, used for both halves         # 5
    for 3 epochs, 4 minibatches each:
        actor  <- ascend min(rho * A, clip(rho, 0.8, 1.2) * A)
        critic <- descend (V(x) - return)^2
        adapt the step size so that KL(old, new) stays near 0.01              # 6`

const G1WalkPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The Unitree G1 is a humanoid robot, 1.3 m tall, with 29 joints in this model. Two feet give it a small base of
                    support, so it has to keep stepping in order not to fall. On this page <PageLink slug="ppo">PPO</PageLink> teaches it
                    to walk at a requested speed and to recover from pushes. The policy was trained beforehand with the Python code
                    of this repository, because it needs about 30 million control steps. The simulation below is not a recording. MuJoCo
                    and the policy run in your browser, and you can steer and push the robot.
                </p>}
                ko={<p>
                    Unitree G1은 키 1.3 m의 휴머노이드 로봇이고, 이 모델에는 관절이 29개 있다. 두 발이 받쳐 주는 면적이 작아서 넘어지지 않으려면
                    계속 발을 디뎌야 한다. 이 페이지에서는 <PageLink slug="ppo">PPO</PageLink>로 요청한 속도로 걷고, 밀려도 균형을 되찾는 법을 가르친다.
                    제어 스텝이 3천만 번쯤 필요해서 정책은 이 저장소의 Python 코드로 미리 학습해 두었다. 아래 화면은 녹화가 아니다. MuJoCo와 정책이
                    브라우저에서 실시간으로 돌고, 로봇을 조종하거나 밀어 볼 수 있다.
                </p>}
            />

            <h2>{t("Demo", "Demo")}</h2>
            <T
                en={<p>
                    Set a speed with the sliders and push the robot with the arrows. Drag the picture to look around. The buttons under
                    “trained for” load the policy as it was at earlier points of the same training run.
                </p>}
                ko={<p>
                    슬라이더로 속도를 정하고 화살표로 로봇을 밀 수 있다. 그림을 끌면 다른 방향에서 볼 수 있다. “학습량”의 버튼은 같은 학습에서 더 일찍
                    저장한 정책을 불러온다.
                </p>}
            />
            <HumanoidLab/>
            <T
                en={<>
                    <p>
                        These numbers come from 100 simulated runs of 10 seconds per setting. In the runs with pushes, the robot was
                        pushed three times from random directions.
                    </p>
                    <ul>
                        <li>Without pushes the final policy never fell. It walked at 0.62 m/s for a request of 0.6 and at 0.93 m/s for
                            1.0. At a request of 0 it stands still.</li>
                        <li>While walking at 0.6 m/s, it stayed up in 98 runs with pushes that change its velocity by 0.4 m/s, in 54
                            with 0.6 m/s, in 5 with 1 m/s, and in none with 1.5 m/s.</li>
                        <li>It is easier to topple while standing: 75 runs survived pushes of 0.2 m/s, and none survived 0.5 m/s. A
                            walking robot is about to take a step anyway, while a standing one has to start one.</li>
                        <li>The policy at 3 million steps stands safely, but falls after 1.5 seconds of walking at 0.6 m/s.</li>
                        <li>The policy at 8 million steps walks at 0.3 m/s without falling. At 0.6 m/s it falls after about 4.6
                            seconds.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        설정마다 10초짜리 시뮬레이션을 100번씩 돌려 잰 결과다. 미는 실험에서는 무작위 방향으로 세 번 밀었다.
                    </p>
                    <ul>
                        <li>밀지 않으면 최종 정책은 한 번도 넘어지지 않았다. 0.6 m/s를 요청하면 0.62 m/s, 1.0 m/s를 요청하면 0.93 m/s로
                            걷는다. 0을 요청하면 제자리에 선다.</li>
                        <li>0.6 m/s로 걷는 동안 속도가 0.4 m/s 바뀌도록 밀면 100번 중 98번을 버텼다. 0.6 m/s에서는 54번, 1 m/s에서는 5번
                            버텼고, 1.5 m/s에서는 한 번도 버티지 못했다.</li>
                        <li>서 있을 때는 더 쉽게 넘어진다. 0.2 m/s로 밀면 75번 버텼지만 0.5 m/s에서는 한 번도 버티지 못했다. 걷는 로봇은 어차피
                            다음 발을 디디지만, 서 있는 로봇은 발을 새로 떼어야 한다.</li>
                        <li>3백만 스텝의 정책은 서 있는 것은 잘하지만, 0.6 m/s로 걸으면 1.5초 만에 넘어진다.</li>
                        <li>8백만 스텝의 정책은 0.3 m/s로는 넘어지지 않고 걷는다. 0.6 m/s에서는 4.6초쯤 뒤에 넘어진다.</li>
                    </ul>
                </>}
            />

            <h2>{t("Observation, Action, and Reference Motion", "관측, 행동, reference motion")}</h2>
            <T
                en={<>
                    <p>
                        The policy reads 47 numbers that sensors of a real robot can provide. It does not see its own velocity, which
                        a walking robot cannot measure directly. The critic is used only during training, so it may see more:
                    </p>
                    <BlockMath math="\begin{gathered} o_t = \big(\omega,\; g,\; c,\; q - \bar q,\; \dot q,\; a_{t-1},\; \sin 2\pi\phi_t,\; \cos 2\pi\phi_t\big) \\[4pt] x_t = \big(o_t,\; v,\; h,\; z^{\mathrm{L}},\; z^{\mathrm{R}}\big) \end{gathered}"/>
                    <Terms items={[
                        ["o_t", "input of the policy, 47 numbers"],
                        ["x_t", <><strong>new term</strong>: input of the critic, 53 numbers (an asymmetric actor-critic)</>],
                        ["\\omega, g", "turning rates of the pelvis and the direction of gravity seen from it"],
                        ["c", "command: forward speed, sideways speed, turning rate"],
                        ["q, \\dot q", "angles and velocities of the 12 leg joints"],
                        ["\\bar q", "joint angles of a standing pose with slightly bent knees"],
                        ["a_{t-1}", "previous action"],
                        ["\\phi_t", "gait phase, 0 to 1 in 0.8 s. While the robot is asked to stand, both phase inputs are 0"],
                        ["v, h", "velocity and height of the pelvis"],
                        ["z^{\\mathrm{L}}, z^{\\mathrm{R}}", "heights of the left and right foot"],
                    ]}/>
                    <p>
                        The action shifts the targets of the leg joints around a reference motion, as in{" "}
                        <PageLink slug="go2_walk">Go2 walking</PageLink>. The reference motion bends one leg and then the other. On its own it makes the
                        robot topple within about a second, since nothing shifts the weight onto the standing foot. Waist and arms are not controlled by the policy.
                        The arms swing at the same gait phase.
                    </p>
                    <BlockMath math="q^{\mathrm{target}}_t = \bar q + r(\phi_t) + 0.25\, a_t"/>
                    <Terms items={[
                        ["q^{\\mathrm{target}}_t", "target angles of the joint position controllers"],
                        ["\\bar q", "standing pose"],
                        ["r(\\phi_t)", "reference motion: hip, knee and ankle of the swing leg bend by up to 0.25, 0.5 and 0.25 rad"],
                        ["a_t", "action of the policy, 12 numbers"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        정책은 실제 로봇의 센서로 얻을 수 있는 숫자 47개를 읽는다. 자기 속도는 보지 못한다. 걷는 로봇이 직접 잴 수 없는 값이기
                        때문이다. Critic은 학습할 때만 쓰므로 더 많은 것을 보아도 된다.
                    </p>
                    <BlockMath math="\begin{gathered} o_t = \big(\omega,\; g,\; c,\; q - \bar q,\; \dot q,\; a_{t-1},\; \sin 2\pi\phi_t,\; \cos 2\pi\phi_t\big) \\[4pt] x_t = \big(o_t,\; v,\; h,\; z^{\mathrm{L}},\; z^{\mathrm{R}}\big) \end{gathered}"/>
                    <Terms items={[
                        ["o_t", "정책의 입력. 숫자 47개"],
                        ["x_t", <><strong>새로 추가된 항</strong>. critic의 입력. 숫자 53개(asymmetric actor-critic)</>],
                        ["\\omega, g", "골반의 회전 속도와 골반에서 본 중력 방향"],
                        ["c", "command. 전진 속도, 옆걸음 속도, 회전 속도"],
                        ["q, \\dot q", "다리 관절 12개의 각도와 속도"],
                        ["\\bar q", "무릎을 살짝 굽히고 선 자세의 관절 각도"],
                        ["a_{t-1}", "직전 행동"],
                        ["\\phi_t", "gait phase. 0.8초에 0에서 1까지 간다. 서 있으라고 할 때는 phase 입력 둘이 모두 0이다"],
                        ["v, h", "골반의 속도와 높이"],
                        ["z^{\\mathrm{L}}, z^{\\mathrm{R}}", "왼발과 오른발의 높이"],
                    ]}/>
                    <p>
                        행동은 <PageLink slug="go2_walk">Go2 보행</PageLink>에서처럼 reference motion을 기준으로 다리 관절의 목표를 옮긴다. Reference motion은 두 다리를
                        번갈아 굽힌다. 디딘 발로 체중을 옮기는 동작이 없어서 reference motion만으로는 1초쯤 만에 넘어진다. 허리와 팔은 정책이 움직이지 않고, 팔은
                        같은 gait phase에 맞춰 흔들린다.
                    </p>
                    <BlockMath math="q^{\mathrm{target}}_t = \bar q + r(\phi_t) + 0.25\, a_t"/>
                    <Terms items={[
                        ["q^{\\mathrm{target}}_t", "관절 위치 제어기의 목표 각도"],
                        ["\\bar q", "서 있는 자세"],
                        ["r(\\phi_t)", "reference motion. 드는 다리의 고관절, 무릎, 발목을 최대 0.25, 0.5, 0.25 rad 굽힌다"],
                        ["a_t", "정책의 행동. 숫자 12개"],
                    ]}/>
                </>}
            />

            <h2>{t("Reward Design", "보상 설계")}</h2>
            <T
                en={<>
                    <p>
                        The reward has a part for the requested speed, a part for the feet, and small costs for posture and effort. The
                        first two are
                    </p>
                    <BlockMath math="\begin{gathered} r^{\mathrm{speed}} = 1.5\, e^{-\|\Delta\|^2 / 0.2} - 2\, |\Delta_x| - 1.4\, |\Delta_y| \\[4pt] r^{\mathrm{feet}} = e^{-\|z - z^{*}(\phi)\|^2 / 0.008} - \sum_{i} \mathbf{1}\big[z^{*}_i > 0.03,\; z_i < 0.015\big] \end{gathered}"/>
                    <Terms items={[
                        ["\\Delta = (\\Delta_x, \\Delta_y)", "velocity of the pelvis minus the requested velocity"],
                        ["z = (z_1, z_2)", "heights of the two feet"],
                        ["z^{*}(\\phi)", "reference foot heights, up to 9 cm in mid-swing and 0 for the stance foot"],
                        ["\\mathbf{1}[\\cdot]", "1 when a foot that should be in the air is on the ground"],
                        ["i", "index of the foot"],
                    ]}/>
                    <p>
                        Three earlier versions of this reward failed during development, and the failures explain its shape. Without the reference motion, the robot stood still for ten seconds at every requested speed: standing was safe, and the
                        exponential was flat that far from the goal. With the reference motion but negative rewards at the start, falling early gave a higher return. For this reason a survival bonus of 1.2 per step was added. In the third version, the robot crouched and
                        shuffled with both feet on the ground. The indicator term removed that solution. A later version
                        walked, but with half the weight on the straight-line penalties it drifted backwards at 0.1 m/s when asked
                        to stand. Doubling them and stopping the gait phase while the robot stands ended the drift.
                    </p>
                </>}
                ko={<>
                    <p>
                        보상은 요청한 속도에 대한 부분, 발에 대한 부분, 그리고 자세와 힘에 대한 작은 비용으로 이루어진다. 앞의 두 부분은 다음과 같다.
                    </p>
                    <BlockMath math="\begin{gathered} r^{\mathrm{speed}} = 1.5\, e^{-\|\Delta\|^2 / 0.2} - 2\, |\Delta_x| - 1.4\, |\Delta_y| \\[4pt] r^{\mathrm{feet}} = e^{-\|z - z^{*}(\phi)\|^2 / 0.008} - \sum_{i} \mathbf{1}\big[z^{*}_i > 0.03,\; z_i < 0.015\big] \end{gathered}"/>
                    <Terms items={[
                        ["\\Delta = (\\Delta_x, \\Delta_y)", "골반의 속도에서 요청한 속도를 뺀 값"],
                        ["z = (z_1, z_2)", "두 발의 높이"],
                        ["z^{*}(\\phi)", "발 높이의 reference. 드는 발은 최대 9 cm, 디딘 발은 0"],
                        ["\\mathbf{1}[\\cdot]", "떠 있어야 할 발이 땅에 닿아 있으면 1"],
                        ["i", "발의 번호"],
                    ]}/>
                    <p>이 보상은 만드는 동안 세 번 실패했고, 그 실패가 지금의 형태를 설명해 준다. Reference motion이 없을 때 로봇은 어떤 속도를 요청해도 10초
                        동안 가만히 서 있었다. 서 있으면 안전하고, 목표에서 그렇게 멀면 지수함수가 평평하기 때문이다. Reference motion은 있지만 초반 보상이
                        음수일 때는 일찍 넘어질수록 return이 컸다. 그래서 스텝마다 1.2의 survival bonus를 더했다. 세 번째에는 무릎을 굽혀 몸을 낮추고 두
                        발을 땅에 붙인 채 끌며 움직였다. 마지막 항이 이 해를 없앴다. 그다음 버전은 걷기는 했지만,
                        절댓값 penalty가 지금의 절반이어서 서 있으라고 하면 0.1 m/s로 뒤로 밀려났다. Penalty를 두 배로 올리고 서 있는 동안 gait phase를 멈추자 밀려나지 않았다.
                    </p>
                </>}
            />

            <h2>{t("Mirror Symmetry", "Mirror symmetry")}</h2>
            <T
                en={<>
                    <p>
                        The robot is symmetric, so the mirrored version of every transition is equally valid. Swapping the legs and
                        flipping the signs of sideways and turning quantities gives a second sample without further simulation:
                    </p>
                    <BlockMath math="\begin{gathered} (o, a, A) \;\longrightarrow\; (S o,\; S' a,\; A) \\[4pt] \rho = \frac{\pi_\theta(S' a \mid S o)}{\pi_{\mathrm{old}}(a \mid o)} \end{gathered}"/>
                    <Terms items={[
                        ["S, S'", <><strong>new term</strong>: mirror maps for observations and actions; applying one twice changes nothing</>],
                        ["o, a", "observation and action that were simulated"],
                        ["A", "advantage estimate, the same for both"],
                        ["\\rho", "probability ratio of PPO for the mirrored sample"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "current policy and the policy before the update"],
                    ]}/>
                    <p>
                        The denominator is the probability of the original pair. The ratio of PPO compares the current policy with the
                        distribution that produced the sample, and a mirrored sample exists because the old policy chose{" "}
                        <InlineMath math="a"/> in <InlineMath math="o"/>. Computing{" "}
                        <InlineMath math="\pi_{\mathrm{old}}(S' a \mid S o)"/> instead looks more consistent, since every ratio then starts
                        at 1, but it treats the mirrored actions as if the network had chosen them itself. In a comparison with the same
                        seed and an earlier version of the reward, episodes still lasted 1.3 s after 3.2 million steps with this mistake, and 3.6 s with the correct denominator.
                        The KL divergence for the step size is measured on the original half only.
                    </p>
                </>}
                ko={<>
                    <p>
                        로봇은 좌우가 대칭이어서 모든 transition을 좌우로 뒤집은 것도 똑같이 유효하다. 두 다리를 맞바꾸고 옆 방향과 회전 방향의 부호를 뒤집으면
                        시뮬레이션을 더 하지 않고 sample 하나를 더 얻는다.
                    </p>
                    <BlockMath math="\begin{gathered} (o, a, A) \;\longrightarrow\; (S o,\; S' a,\; A) \\[4pt] \rho = \frac{\pi_\theta(S' a \mid S o)}{\pi_{\mathrm{old}}(a \mid o)} \end{gathered}"/>
                    <Terms items={[
                        ["S, S'", <><strong>새로 추가된 항</strong>. 관측과 행동의 mirror map. 두 번 하면 원래대로 돌아온다</>],
                        ["o, a", "시뮬레이션에서 얻은 관측과 행동"],
                        ["A", "advantage 추정값. 둘에 똑같이 쓴다"],
                        ["\\rho", "mirrored sample에 대한 PPO의 probability ratio"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "현재 정책과 갱신하기 전의 정책"],
                    ]}/>
                    <p>
                        분모에는 원래 sample의 확률을 쓴다. PPO의 비율은 현재 정책을 sample이 나온 분포와 비교하는 값이고, mirrored sample은 옛 정책이{" "}
                        <InlineMath math="o"/>에서 <InlineMath math="a"/>를 골랐기 때문에 생겼다.{" "}
                        <InlineMath math="\pi_{\mathrm{old}}(S' a \mid S o)"/>로 계산하면 모든 비율이 1에서 출발해 더 그럴듯해 보인다. 하지만
                        이것은 신경망이 mirrored action을 직접 고른 것처럼 취급하는 셈이다. 보상의 예전 버전에서 같은 seed로 비교했을 때, 이렇게 잘못 학습하면 320만 스텝 뒤에도 episode가
                        1.3초 만에 끝났고, 분모를 바로잡으면 3.6초로 늘었다. Step size를 정하는 KL divergence는 원래 sample에서만 잰다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>On-policy and sample-hungry.</strong> Each update uses 16,128 fresh control steps and then discards
                        them. The whole run is about a week of robot time. It took 33 minutes on a laptop with seven simulating
                        processes.</li>
                    <li><strong>Small at run time.</strong> The policy has 24,204 numbers. One decision is three matrix products, far
                        cheaper than the simulation step it controls.</li>
                    <li><strong>Trained for a range.</strong> Speeds, pushes, friction and torso mass were randomized. Outside that range
                        nothing is promised. Getting up after a fall was never trained, so the demo puts the robot back on its feet.</li>
                    <li><strong>No stability guarantee.</strong> The policy was tested in simulation, not proven stable, and it has not run on a
                        real G1. Sensor noise, delay and motor limits would also have to be randomized. See{" "}
                        <PageLink slug="domain_randomization">domain randomization</PageLink>.</li>
                </ul>}
                ko={<ul>
                    <li><strong>On-policy라서 sample이 많이 든다.</strong> 갱신마다 새로 모은 제어 스텝 16,128개를 쓰고 버린다. 학습 전체는 로봇의
                        시간으로 약 일주일이다. 노트북에서 프로세스 일곱 개로 시뮬레이션해 33분이 걸렸다.</li>
                    <li><strong>실행할 때는 가볍다.</strong> 정책의 숫자는 24,204개다. 결정 한 번은 행렬곱 세 번이고, 그 결정으로 움직이는
                        시뮬레이션 한 스텝보다 훨씬 싸다.</li>
                    <li><strong>학습한 범위 안에서만 통한다.</strong> 속도, 미는 힘, 마찰, 몸통의 질량을 무작위로 바꾸며 학습했다. 그 범위를
                        벗어나면 어떻게 될지 알 수 없다. 넘어진 뒤 일어나는 법은 배우지 않았으므로 데모에서는 로봇을 다시 세워 준다.</li>
                    <li><strong>안정성 보장은 없다.</strong> 시뮬레이션으로 시험했을 뿐 안정성을 증명한 것이 아니고, 실제 G1에서 돌려 보지도 않았다.
                        그러려면 센서 noise와 지연, 모터의 한계도 무작위로 바꿔야 한다.{" "}
                        <PageLink slug="domain_randomization">Domain randomization</PageLink>을 참고하라.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>This is PPO with many robots in parallel, with mirrored samples and a curriculum.</p>}
                ko={<p>로봇 여러 대를 함께 돌리는 PPO에 mirrored sample과 curriculum을 더했다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>At first the requested speeds are low and nobody pushes. Full difficulty comes after a third of the run. A robot
                        that cannot stand yet learns little from being pushed.</li>
                    <li>Short rollouts from many robots give varied data. Start the episodes at random ages, or all robots reset
                        together and the batches become correlated.</li>
                    <li>An episode that ends because of the 20-second limit is not a failure. Its last state keeps its value. Treating
                        the limit as a fall teaches the critic that time runs out, which the policy cannot see.</li>
                    <li>The advantage is copied and not recomputed. Mirroring changes neither the reward nor the dynamics.</li>
                    <li>Compute this once per update, before the first gradient step. The mirrored half reuses the value of its
                        original.</li>
                    <li>If the KL divergence exceeds 0.02, the step size is divided by 1.5. Below 0.005 it is multiplied by 1.5.</li>
                </ol>}
                ko={<ol>
                    <li>처음에는 요청 속도가 낮고 밀지도 않는다. 전체의 3분의 1이 지나면 난이도가 끝까지 올라간다. 아직 서지도 못하는 로봇은 밀어도
                        배우는 것이 거의 없다.</li>
                    <li>로봇 여러 대에서 짧은 rollout을 모으면 데이터가 다양해진다. Episode의 시작 시점을 무작위로 흩어 놓아야 한다. 그러지 않으면 모든
                        로봇이 한꺼번에 reset되어 batch끼리 비슷해진다.</li>
                    <li>20초 제한으로 끝난 episode는 실패가 아니다. 마지막 상태의 value를 그대로 쓴다. 이것을 넘어진 것으로 처리하면 critic은 시간이 다
                        되어 간다고 배우는데, 정책은 그 시간을 볼 수 없다.</li>
                    <li>Advantage는 다시 계산하지 않고 복사한다. 좌우를 뒤집어도 보상과 dynamics는 달라지지 않는다.</li>
                    <li>갱신할 때마다 첫 gradient step 전에 한 번 계산한다. Mirrored sample에는 원래 sample의 값을 다시 쓴다.</li>
                    <li>KL divergence가 0.02를 넘으면 step size를 1.5로 나누고, 0.005보다 작으면 1.5를 곱한다.</li>
                </ol>}
            />

            <Proof title={t("Why a mirrored sample has the same advantage", "mirrored sample의 advantage가 같은 이유")}>
                <T
                    en={<>
                        <p>
                            Let <InlineMath math="S"/> and <InlineMath math="S'"/> be the mirror maps on states and actions, both their own
                            inverse. Assume the simulator and the reward are symmetric and that the policy is symmetric too:
                        </p>
                        <BlockMath math="\begin{gathered} P(S s' \mid S s, S' a) = P(s' \mid s, a), \qquad r(S s, S' a) = r(s, a) \\[4pt] \pi(S' a \mid S s) = \pi(a \mid s) \end{gathered}"/>
                        <Terms items={[
                            ["P", "transition probability (density)"],
                            ["r", "reward"],
                            ["\\pi", "policy"],
                            ["s, a, s'", "state, action, next state"],
                            ["S, S'", "mirror maps"],
                        ]}/>
                        <p>
                            <strong>Step 1.</strong> Define <InlineMath math="W(s) = V^\pi(S s)"/>. Write the Bellman equation of{" "}
                            <InlineMath math="V^\pi"/> at <InlineMath math="S s"/> and rename the action to{" "}
                            <InlineMath math="S' a"/> and the next state to <InlineMath math="S s'"/>. Both maps only permute coordinates
                            and flip signs, so volumes do not change. With the three assumptions,
                        </p>
                        <BlockMath math="W(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\Big[r(s, a) + \gamma\, \mathbb{E}_{s' \sim P(\cdot \mid s, a)}\, W(s')\Big]"/>
                        <Terms items={[
                            ["W(s)", "value of the mirrored state"],
                            ["V^\\pi", "value function of the policy"],
                            ["\\gamma", "discount factor"],
                            ["r(s, a), P", "reward and transition probability"],
                            ["\\pi", "policy"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> This is the Bellman equation of <InlineMath math="V^\pi"/>. For bounded rewards and{" "}
                            <InlineMath math="\gamma < 1"/> its bounded solution is unique, so <InlineMath math="W = V^\pi"/> and{" "}
                            <InlineMath math="V^\pi(S s) = V^\pi(s)"/>.
                        </p>
                        <p>
                            <strong>Step 3.</strong> The same substitution in <InlineMath math="Q^\pi"/> gives{" "}
                            <InlineMath math="Q^\pi(S s, S' a) = Q^\pi(s, a)"/>. Subtracting the values yields{" "}
                            <InlineMath math="A^\pi(S s, S' a) = A^\pi(s, a)"/>. <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            The trained network is only close to symmetric, so in practice the copied advantage is an approximation. The state must
                            include the gait phase, which the mirror map moves by half a cycle.
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="S"/>와 <InlineMath math="S'"/>를 상태와 행동의 mirror map이라 하자. 둘 다 두 번 하면 원래대로
                            돌아온다. 시뮬레이터와 보상이 대칭이고, 정책도 대칭이라고 가정한다.
                        </p>
                        <BlockMath math="\begin{gathered} P(S s' \mid S s, S' a) = P(s' \mid s, a), \qquad r(S s, S' a) = r(s, a) \\[4pt] \pi(S' a \mid S s) = \pi(a \mid s) \end{gathered}"/>
                        <Terms items={[
                            ["P", "transition probability(밀도)"],
                            ["r", "보상"],
                            ["\\pi", "정책"],
                            ["s, a, s'", "상태, 행동, 다음 상태"],
                            ["S, S'", "mirror map"],
                        ]}/>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="W(s) = V^\pi(S s)"/>라 하자. <InlineMath math="V^\pi"/>의 Bellman equation을{" "}
                            <InlineMath math="S s"/>에서 쓰고 행동을 <InlineMath math="S' a"/>로, 다음 상태를 <InlineMath math="S s'"/>로 바꿔
                            적는다. 두 변환은 좌표의 순서와 부호만 바꾸므로 부피가 변하지 않는다. 세 가정을 쓰면 다음을 얻는다.
                        </p>
                        <BlockMath math="W(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\Big[r(s, a) + \gamma\, \mathbb{E}_{s' \sim P(\cdot \mid s, a)}\, W(s')\Big]"/>
                        <Terms items={[
                            ["W(s)", "mirrored state의 value"],
                            ["V^\\pi", "정책의 value function"],
                            ["\\gamma", "discount factor"],
                            ["r(s, a), P", "보상과 transition probability"],
                            ["\\pi", "정책"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 이 식은 <InlineMath math="V^\pi"/>의 Bellman equation과 같다. 보상이 유계이고{" "}
                            <InlineMath math="\gamma < 1"/>이면 유계인 해는 하나뿐이다. 따라서 <InlineMath math="W = V^\pi"/>, 즉{" "}
                            <InlineMath math="V^\pi(S s) = V^\pi(s)"/>이다.
                        </p>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="Q^\pi"/>에도 같은 치환을 하면{" "}
                            <InlineMath math="Q^\pi(S s, S' a) = Q^\pi(s, a)"/>를 얻는다. Value를 빼면{" "}
                            <InlineMath math="A^\pi(S s, S' a) = A^\pi(s, a)"/>이다. <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            학습한 신경망은 대칭에 가까울 뿐이므로 실제로는 복사한 advantage가 근사값이다. 상태에는 gait phase가 들어 있어야 하고,
                            mirror map은 이 phase를 반 주기 옮긴다.
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Implementation", "Implementation")}</h2>
            <T
                en={<p>
                    <code>g1_train</code> is the program that produced the policy in the demo. Automatic differentiation, Adam and the
                    clipped objective are the ones used on the other pages. <code>g1_walk</code> runs the saved policy. Its Python and
                    TypeScript versions are checked to give the same motion over a short run.
                </p>}
                ko={<p>
                    <code>g1_train</code>은 데모의 정책을 만든 프로그램이다. 자동미분, Adam, clipped objective는 다른 페이지에서 쓰는 것과 같은
                    코드다. <code>g1_walk</code>는 저장한 정책을 돌린다. Python과 TypeScript 버전이 짧은 실행에서 같은 동작을 내는지 확인한다.
                </p>}
            />
            <CodeTabs tabs={[
                {
                    label: "python", lang: "python",
                    files: [
                        {name: FILES.trainer, code: trainer, href: `${REPO}/${FILES.trainer}`},
                        {name: FILES.python, code: python, href: `${REPO}/${FILES.python}`},
                    ],
                },
                {
                    label: "typescript", lang: "typescript",
                    files: [{name: FILES.typescript, code: typescript, href: `${REPO}/${FILES.typescript}`}],
                },
            ]}/>

            <h2>{t("References", "References")}</h2>
            <ul>
                <li>J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov,{" "}
                    <a href="https://arxiv.org/abs/1707.06347" target="_blank" rel="noopener noreferrer">
                        Proximal Policy Optimization Algorithms</a>, 2017.</li>
                <li>N. Rudin, D. Hoeller, P. Reist, M. Hutter,{" "}
                    <a href="https://arxiv.org/abs/2109.11978" target="_blank" rel="noopener noreferrer">
                        Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning</a>, 2021.</li>
                <li>L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, P. Abbeel,{" "}
                    <a href="https://arxiv.org/abs/1710.06542" target="_blank" rel="noopener noreferrer">
                        Asymmetric Actor Critic for Image-Based Robot Learning</a>, 2017.</li>
                <li>J. Siekmann, Y. Godse, A. Fern, J. Hurst,{" "}
                    <a href="https://arxiv.org/abs/2011.01387" target="_blank" rel="noopener noreferrer">
                        Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition</a>, 2020.</li>
                <li>F. Abdolhosseini, H. Y. Ling, Z. Xie, X. B. Peng, M. van de Panne,{" "}
                    <a href="https://doi.org/10.1145/3359566.3360070" target="_blank" rel="noopener noreferrer">
                        On Learning Symmetric Locomotion</a>, 2019.</li>
                <li>F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev,{" "}
                    <a href="https://arxiv.org/abs/1712.00378" target="_blank" rel="noopener noreferrer">
                        Time Limits in Reinforcement Learning</a>, 2017.</li>
                <li>Unitree Robotics,{" "}
                    <a href="https://github.com/unitreerobotics/unitree_rl_gym" target="_blank" rel="noopener noreferrer">
                        unitree_rl_gym</a>. {t("The layout of observation and action follows its G1 task.", "관측과 행동의 구성은 이 저장소의 G1 과제를 따랐다.")}</li>
                <li>K. Zakka et al.,{" "}
                    <a href="https://github.com/google-deepmind/mujoco_menagerie" target="_blank" rel="noopener noreferrer">
                        MuJoCo Menagerie</a>. {t("G1 model by Unitree Robotics, BSD-3-Clause.", "G1 모델은 Unitree Robotics가 만들었고 BSD-3-Clause 라이선스다.")}</li>
            </ul>
        </>
    )
}

export default G1WalkPage
