import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {WalkScene} from "../../components/lab/scenes_robotics";
import python from "../../../../python/rl/robotics/go2_walk.py?raw";
import typescript from "../../libs/rl/algorithms/robotics/go2_walk.ts?raw";

const PSEUDOCODE = `M = zero matrix (6 joints of the left legs x number of inputs)
repeat:
    mean, std = statistics of all inputs seen so far                          # 1
    for k = 1 .. N:
        D[k] = random matrix with independent N(0, 1) entries
        plus[k]  = return of one rollout with M + sigma * D[k]                # 2
        minus[k] = return of one rollout with M - sigma * D[k]
    keep the b directions with the largest max(plus[k], minus[k])             # 3
    s = standard deviation of the 2b returns that were kept                   # 4
    M = M + lr / (b * s) * sum over kept k of (plus[k] - minus[k]) * D[k]     # 5`

const Go2WalkPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The Unitree Go2 is a four-legged robot with twelve motors. On this page it starts out standing still and learns
                    to walk forward at a requested speed. The simulator is MuJoCo, compiled to WebAssembly, so the contacts, joint
                    torques and falls are computed in your browser while the robot learns. The learning rule is Augmented Random
                    Search (Mania, Guy &amp; Recht, 2018). It needs no value function and no backpropagation, only the return of
                    whole rollouts.
                </p>}
                ko={<p>
                    Unitree Go2는 모터 열두 개로 움직이는 사족보행 로봇이다. 이 페이지의 Go2는 가만히 선 상태에서 출발해, 요청받은
                    속도로 앞으로 걷는 법을 배운다. 시뮬레이터는 WebAssembly로 빌드한 MuJoCo다. 로봇이 배우는 동안 발의 접촉과 관절
                    토크, 넘어지는 과정까지 모두 브라우저가 계산한다. 학습 방법은 Augmented Random Search(ARS, Mania, Guy &amp;
                    Recht, 2018)다. Value function도 backpropagation도 쓰지 않고, rollout 전체의 return만 있으면 된다.
                </p>}
            />

            <h2>{t("State, Action, and Reward", "상태, 행동, 보상")}</h2>
            <T
                en={<>
                    <p>
                        The policy decides fifty times per second. It does not command torques. Each joint has a position
                        controller, and the action shifts the target angle of that controller:
                    </p>
                    <BlockMath math="\begin{gathered} q^{\mathrm{target}}_t = q^{\mathrm{ref}}(\phi_t) + 0.4\, \mathrm{clip}(a_t, -1, 1) \\[4pt] a^{\mathrm{left}}_t = M\, \frac{s_t - \mu}{\sigma_s}, \qquad a^{\mathrm{right}}_t = F M\, \frac{\bar{s}_t - \mu}{\sigma_s} \end{gathered}"/>
                    <Terms items={[
                        ["q^{\\mathrm{target}}_t", "target angles of the 12 joints at step t (rad)"],
                        ["q^{\\mathrm{ref}}(\\phi_t)", "reference motion: a standing pose, or a trot that lifts and swings diagonal legs together"],
                        ["\\phi_t", "gait phase, two strides per second"],
                        ["a_t", "action, one number per joint; the left legs and the right legs have six each"],
                        ["M", <><strong>new term</strong>: the policy, a matrix with 6 rows</>],
                        ["s_t", "inputs: tilt, height, turning rates, velocity, heading, sideways drift, gait phase, constant"],
                        ["\\bar{s}_t", <><strong>new term</strong>: the same inputs with left and right exchanged</>],
                        ["F", <><strong>new term</strong>: flips the sign of the hip joints, which open to opposite sides</>],
                        ["\\mu, \\sigma_s", "mean and standard deviation of every input so far"],
                    ]}/>
                    <p>
                        One matrix serves both sides. The right legs see the mirrored situation and do what the left legs would do
                        there. A policy with separate weights for every leg can converge to an asymmetric gait: in an earlier version of this page
                        one hind foot never left the ground. Sharing also halves the matrix, to 78 numbers.
                    </p>
                    <p>
                        The reference motion bends the diagonal legs in turn and swings them a little. The swing is just large enough
                        that a policy of zeros steps in place. Bending alone would push the robot backward. The reward of one step is
                    </p>
                    <BlockMath math="\begin{gathered} r_t = 1.7 - 1.5\, \frac{|v_x - v^{*}|}{v^{*}} - 0.5\,|v_y| - \psi^2 - y^2 \\[4pt] {}- (g_x^2 + g_y^2) - 0.01\, \|a_t\|^2 - 0.05\, \|a_t - a_{t-1}\|^2 - 0.3 \sum_{i=1}^{4} c_i\, \|u_i\| \end{gathered}"/>
                    <Terms items={[
                        ["v_x, v_y", "forward and sideways velocity of the trunk"],
                        ["v^{*}", "requested speed (command)"],
                        ["\\psi, y", "heading and sideways drift from the starting line"],
                        ["g_x, g_y", "horizontal components of the up direction seen from the trunk; zero when level"],
                        ["a_t, a_{t-1}", "current and previous action; their difference punishes jerky motion"],
                        ["u_i", <><strong>new term</strong>: horizontal velocity of foot i over the floor</>],
                        ["c_i", <><strong>new term</strong>: 1 when foot i is on the floor, falling to 0 at a height of 5 cm</>],
                    ]}/>
                    <p>
                        The last term concerns the feet. Without it the reward depends only on the trunk, and dragging the feet moves
                        the trunk just as well as stepping. A foot that slides costs reward, so the policy learns to lift a foot
                        before moving it forward.
                    </p>
                    <p>
                        A rollout lasts four seconds and ends early when the robot falls. There is no separate penalty for falling. The robot only stops receiving reward.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책은 1초에 50번 결정한다. 토크를 직접 내지는 않는다. 관절마다 위치 제어기가 있고, 행동은 그 제어기의 목표
                        각도를 옮긴다.
                    </p>
                    <BlockMath math="\begin{gathered} q^{\mathrm{target}}_t = q^{\mathrm{ref}}(\phi_t) + 0.4\, \mathrm{clip}(a_t, -1, 1) \\[4pt] a^{\mathrm{left}}_t = M\, \frac{s_t - \mu}{\sigma_s}, \qquad a^{\mathrm{right}}_t = F M\, \frac{\bar{s}_t - \mu}{\sigma_s} \end{gathered}"/>
                    <Terms items={[
                        ["q^{\\mathrm{target}}_t", "시각 t에 관절 12개의 목표 각도(rad)"],
                        ["q^{\\mathrm{ref}}(\\phi_t)", "reference motion. 서 있는 자세이거나, 대각선 다리를 함께 들어 앞뒤로 젓는 trot"],
                        ["\\phi_t", "gait phase. 1초에 두 걸음"],
                        ["a_t", "행동. 관절마다 숫자 하나이고, 왼쪽 다리와 오른쪽 다리가 여섯 개씩이다"],
                        ["M", <><strong>새로 추가된 항</strong>. 정책. 행이 6개인 행렬이다</>],
                        ["s_t", "입력. 몸의 기울기, 높이, 회전 속도, 이동 속도, 방향, 옆으로 밀린 거리, gait phase, 상수"],
                        ["\\bar{s}_t", <><strong>새로 추가된 항</strong>. 왼쪽과 오른쪽을 맞바꾼 입력</>],
                        ["F", <><strong>새로 추가된 항</strong>. Hip 관절의 부호를 뒤집는다. 좌우의 hip은 서로 반대쪽으로 벌어진다</>],
                        ["\\mu, \\sigma_s", "지금까지 본 입력마다의 평균과 표준편차"],
                    ]}/>
                    <p>
                        행렬 하나를 양쪽이 함께 쓴다. 오른쪽 다리는 좌우를 바꾼 입력을 받고, 왼쪽 다리가 그 상황에서 할 행동을 한다.
                        다리마다 가중치를 따로 두면 절뚝거리는 걸음에 머물 수 있다. 이 페이지의 예전 버전에서는 뒷발 하나가 땅에서 한 번도
                        떨어지지 않았다. 함께 쓰면 행렬도 절반으로 줄어 숫자가 78개다.
                    </p>
                    <p>
                        Reference motion은 대각선 다리를 번갈아 굽히면서 앞뒤로 조금 젓는다. 젓는 폭은 값이 모두 0인 정책이 제자리걸음을 할
                        만큼만 준다. 다리를 굽히기만 하면 로봇이 뒤로 밀린다. 한 스텝의 보상은 다음과 같다.
                    </p>
                    <BlockMath math="\begin{gathered} r_t = 1.7 - 1.5\, \frac{|v_x - v^{*}|}{v^{*}} - 0.5\,|v_y| - \psi^2 - y^2 \\[4pt] {}- (g_x^2 + g_y^2) - 0.01\, \|a_t\|^2 - 0.05\, \|a_t - a_{t-1}\|^2 - 0.3 \sum_{i=1}^{4} c_i\, \|u_i\| \end{gathered}"/>
                    <Terms items={[
                        ["v_x, v_y", "몸통의 전진 속도와 옆 방향 속도"],
                        ["v^{*}", "요청한 속도(command)"],
                        ["\\psi, y", "출발선을 기준으로 한 방향과 옆으로 밀린 거리"],
                        ["g_x, g_y", "몸통에서 본 위쪽 방향의 수평 성분. 몸이 수평이면 0이다"],
                        ["a_t, a_{t-1}", "이번 행동과 직전 행동. 둘의 차이를 벌해 급하게 흔들리는 동작을 막는다"],
                        ["u_i", <><strong>새로 추가된 항</strong>. 발 i가 바닥 위에서 수평으로 움직이는 속도</>],
                        ["c_i", <><strong>새로 추가된 항</strong>. 발 i가 바닥에 있으면 1이고, 5 cm 높이에서 0이 된다</>],
                    ]}/>
                    <p>
                        마지막 항은 발에 대한 것이다. 이 항이 없으면 보상은 몸통만 본다. 몸통만 보면 발을 끌며 가는 것도 발을 떼어 걷는 것과
                        점수가 같다. 바닥에서 미끄러지는 발에 penalty를 주면 정책은 발을 들어서 앞으로 옮기는 법을 배운다.
                    </p>
                    <p>
                        Rollout은 4초이고, 넘어지면 일찍 끝난다. 넘어졌다고 penalty를 주지는 않는다. 그 뒤로 보상을 받지 못할 뿐이다.
                    </p>
                </>}
            />

            <h2>{t("Random Search in Parameter Space", "Parameter space에서의 random search")}</h2>
            <T
                en={<>
                    <p>
                        Policy gradient methods add noise to every action. ARS adds noise once, to the weights, and then runs the
                        whole rollout with that fixed policy. The two returns of a direction and its opposite estimate the slope of
                        the return along that direction:
                    </p>
                    <BlockMath math="\begin{gathered} \hat g = \frac{1}{N} \sum_{k=1}^{N} \frac{J(M + \nu D_k) - J(M - \nu D_k)}{2\nu}\, D_k \\[4pt] \mathbb{E}[\hat g] = \nabla J_\nu(M), \qquad J_\nu(M) = \mathbb{E}_{D}\big[J(M + \nu D)\big] \end{gathered}"/>
                    <Terms items={[
                        ["J(M)", "expected return of the policy M"],
                        ["D_k", <><strong>new term</strong>: random direction, a matrix of independent normal numbers</>],
                        ["\\nu", <><strong>new term</strong>: size of the perturbation (<code>sigma</code>)</>],
                        ["N", "number of directions per update"],
                        ["J_\\nu", "return averaged over random perturbations, a smoothed version of J"],
                        ["\\hat g", "gradient estimate"],
                    ]}/>
                    <p>
                        The simulator is never differentiated. This matters for walking, because a foot touching the ground changes
                        the forces abruptly and the return is not a smooth function of the weights. Averaging over perturbations smooths
                        it. ARS adds two changes that make this plain estimate practical. It keeps only the best directions, and it
                        divides the step by the standard deviation of their returns:
                    </p>
                    <BlockMath math="M \leftarrow M + \frac{\alpha}{b\, \sigma_R} \sum_{k \in \mathrm{top}(b)} \big[J(M + \nu D_k) - J(M - \nu D_k)\big]\, D_k"/>
                    <Terms items={[
                        ["\\alpha", "step size"],
                        ["b", "number of directions kept"],
                        ["\\mathrm{top}(b)", "the directions with the largest better return of the pair"],
                        ["\\sigma_R", <><strong>new term</strong>: standard deviation of the 2b returns used</>],
                        ["J(M \\pm \\nu D_k)", "returns of the two rollouts"],
                    ]}/>
                    <p>
                        Late in training a good robot collects large returns whose differences grow too. Without the division, the
                        steps would grow with them and undo what was learned.
                    </p>
                </>}
                ko={<>
                    <p>
                        Policy gradient 방법은 행동마다 noise를 더한다. ARS는 가중치에 한 번만 noise를 더하고, 그렇게 고정한 정책으로
                        rollout을 끝까지 돌린다. 한 방향과 그 반대 방향의 return을 비교하면 그 방향으로 return이 얼마나 가파른지 알 수
                        있다.
                    </p>
                    <BlockMath math="\begin{gathered} \hat g = \frac{1}{N} \sum_{k=1}^{N} \frac{J(M + \nu D_k) - J(M - \nu D_k)}{2\nu}\, D_k \\[4pt] \mathbb{E}[\hat g] = \nabla J_\nu(M), \qquad J_\nu(M) = \mathbb{E}_{D}\big[J(M + \nu D)\big] \end{gathered}"/>
                    <Terms items={[
                        ["J(M)", "정책 M의 return의 기댓값"],
                        ["D_k", <><strong>새로 추가된 항</strong>. 무작위 방향. 서로 독립인 정규 난수로 채운 행렬</>],
                        ["\\nu", <><strong>새로 추가된 항</strong>. 가중치를 흔드는 크기(<code>sigma</code>)</>],
                        ["N", "갱신 한 번에 시험하는 방향의 수"],
                        ["J_\\nu", "무작위로 흔든 정책들의 평균 return. J를 부드럽게 만든 함수다"],
                        ["\\hat g", "기울기 추정값"],
                    ]}/>
                    <p>
                        시뮬레이터를 미분하지 않는다는 점이 보행에서는 중요하다. 발이 땅에 닿는 순간 힘이 갑자기 바뀌어서 return은
                        가중치에 대해 울퉁불퉁한 함수가 된다. 흔든 정책들로 평균을 내면 이 함수가 부드러워진다. ARS는 이 단순한 추정에 두
                        가지를 더한다. 성적이 좋은 방향만 남기고, 남긴 return들의 표준편차로 step을 나눈다.
                    </p>
                    <BlockMath math="M \leftarrow M + \frac{\alpha}{b\, \sigma_R} \sum_{k \in \mathrm{top}(b)} \big[J(M + \nu D_k) - J(M - \nu D_k)\big]\, D_k"/>
                    <Terms items={[
                        ["\\alpha", "step size"],
                        ["b", "남기는 방향의 수"],
                        ["\\mathrm{top}(b)", "두 return 중 큰 쪽이 가장 큰 방향 b개"],
                        ["\\sigma_R", <><strong>새로 추가된 항</strong>. 갱신에 쓰는 return 2b개의 표준편차</>],
                        ["J(M \\pm \\nu D_k)", "두 rollout의 return"],
                    ]}/>
                    <p>
                        잘 걷게 되면 return이 커지고 return끼리의 차이도 커진다. 나누지 않으면 step까지 함께 커져서 배운 것을 망가뜨린다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Local search.</strong> The estimate follows the smoothed return, so the method can stop at a local
                        optimum. Dropping directions also biases the estimate. No convergence to the best gait is guaranteed.</li>
                    <li><strong>Noise grows with the number of weights.</strong> Each update sees only <InlineMath math="N"/>{" "}
                        directions of a space with 78 dimensions. This is why few inputs learn faster here, and why large networks are
                        usually trained with policy gradients.</li>
                    <li><strong>Cost per update</strong>: <InlineMath math="2N"/> rollouts and almost no arithmetic on top. Rollouts
                        are independent and easy to run in parallel. Memory is one matrix per direction.</li>
                    <li><strong>One number per rollout.</strong> The method ignores which step earned the reward. PPO uses that
                        information, and with thousands of parallel simulators it is the usual choice for legged robots (Rudin et al.,
                        2021).</li>
                    <li><strong>Not ready for hardware.</strong> The policy reads its exact velocity, heading and drift, which a real
                        robot must estimate. The floor is flat, the motors have no delay, and nothing was randomized.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Local search다.</strong> 부드럽게 만든 return의 기울기를 따라가므로 local optimum에서 멈출 수 있다.
                        방향을 골라 버리는 것도 추정에 편향을 준다. 가장 좋은 걸음에 도달한다는 보장은 없다.</li>
                    <li><strong>가중치가 많을수록 noise가 커진다.</strong> 갱신마다 78차원 공간에서 방향 <InlineMath math="N"/>개만
                        본다. 여기서 입력이 적을 때 더 빨리 배우는 이유이고, 큰 신경망을 보통 policy gradient로 학습하는 이유다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 rollout <InlineMath math="2N"/>번이고 그 밖의 계산은 거의 없다. Rollout은 서로
                        독립이라 병렬로 돌리기 쉽다. 메모리는 방향마다 행렬 하나다.</li>
                    <li><strong>Rollout 하나에서 숫자 하나만 쓴다.</strong> 어느 스텝이 보상을 벌었는지는 보지 않는다. PPO는 그 정보를
                        쓰고, 시뮬레이터 수천 개를 함께 돌릴 수 있으면 다리 로봇에는 보통 PPO를 쓴다(Rudin et al., 2021).</li>
                    <li><strong>실제 로봇에 바로 올릴 수는 없다.</strong> 정책이 정확한 속도와 방향, 밀린 거리를 입력으로 받는데, 실제
                        로봇은 이 값들을 추정해야 한다. 바닥은 평평하고 모터에 지연이 없으며, 무작위로 바꿔 본 물리 상수도 없다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>Everything the robot learns is in one matrix, and all of the randomness is in the directions.</p>}
                ko={<p>로봇이 배우는 것은 행렬 하나에 모두 들어 있고, exploration은 무작위 방향이 맡는다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Turning rates reach several rad/s while the height varies by centimetres. Without this scaling, one
                        perturbation size cannot suit both. Freeze the statistics during an update, or the two rollouts of a pair are
                        not comparable.</li>
                    <li>The weights stay fixed for the whole rollout. Both signs are tried, so the average return cancels in the
                        difference.</li>
                    <li>A direction counts as good if either side did well. The worse side still tells which way to go.</li>
                    <li>Use the returns of the kept directions only. The others can include early falls that inflate the standard deviation.</li>
                    <li>A frequent bug is dividing by the perturbation size here as well. It is already absorbed by the step
                        size.</li>
                </ol>}
                ko={<ol>
                    <li>회전 속도는 몇 rad/s까지 커지는데 높이는 몇 cm만 변한다. 크기를 맞추지 않으면 한 가지 크기로 둘 다 알맞게 흔들 수
                        없다. 통계는 갱신 한 번이 끝날 때까지 고정한다. 도중에 바뀌면 짝을 이룬 두 rollout을 비교할 수 없다.</li>
                    <li>Rollout이 끝날 때까지 가중치는 그대로다. 양쪽을 모두 시험하면 차이를 구할 때 평균적인 return이 지워진다.</li>
                    <li>둘 중 한쪽이라도 잘했으면 좋은 방향이다. 나쁜 쪽의 return도 어느 쪽으로 가야 할지 알려 준다.</li>
                    <li>남긴 방향의 return만 쓴다. 나머지에는 일찍 넘어진 rollout이 섞여 있어 표준편차가 커질 수 있다.</li>
                    <li>여기서 흔드는 크기로 한 번 더 나누는 실수가 흔하다. 그 값은 이미 step size에 들어 있다.</li>
                </ol>}
            />

            <Proof title={t("Why two rollouts estimate a gradient", "두 rollout으로 기울기를 추정할 수 있는 이유")}>
                <T
                    en={<>
                        <p>
                            Write the weights as a vector <InlineMath math="\theta \in \mathbb{R}^n"/>, let{" "}
                            <InlineMath math="D \sim \mathcal{N}(0, I)"/>, and assume that <InlineMath math="J"/> is bounded and
                            measurable. It need not be differentiable or even continuous.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Substitute <InlineMath math="z = \theta + \nu D"/>, so that{" "}
                            <InlineMath math="\theta"/> appears only in the Gaussian density:
                        </p>
                        <BlockMath math="J_\nu(\theta) = \int J(z)\, (2\pi\nu^2)^{-n/2} \exp\!\Big(-\frac{\|z - \theta\|^2}{2\nu^2}\Big)\, dz"/>
                        <Terms items={[
                            ["J_\\nu(\\theta)", "smoothed return, the mean of J(θ + νD)"],
                            ["z", "perturbed weights"],
                            ["\\nu", "size of the perturbation"],
                            ["n", "number of weights"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The density is smooth and <InlineMath math="J"/> is bounded, so the derivative may
                            be taken inside the integral. It brings down a factor{" "}
                            <InlineMath math="(z - \theta)/\nu^2 = D/\nu"/>:
                        </p>
                        <BlockMath math="\nabla J_\nu(\theta) = \frac{1}{\nu}\, \mathbb{E}\big[J(\theta + \nu D)\, D\big]"/>
                        <Terms items={[
                            ["\\nabla J_\\nu(\\theta)", "gradient of the smoothed return"],
                            ["D", "random direction with independent standard normal entries"],
                            ["J(\\theta + \\nu D)", "return of the perturbed policy"],
                            ["\\nu", "size of the perturbation"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> <InlineMath math="-D"/> has the same distribution as <InlineMath math="D"/>, so the
                            same gradient equals <InlineMath math="-\frac1\nu \mathbb{E}[J(\theta - \nu D)\, D]"/>. The mean of the two
                            expressions is
                        </p>
                        <BlockMath math="\nabla J_\nu(\theta) = \mathbb{E}\Big[\frac{J(\theta + \nu D) - J(\theta - \nu D)}{2\nu}\, D\Big]"/>
                        <Terms items={[
                            ["J(\\theta \\pm \\nu D)", "returns of the two rollouts of a pair"],
                            ["D", "random direction"],
                            ["\\nu", "size of the perturbation"],
                        ]}/>
                        <p>
                            So the average over independent directions is unbiased for <InlineMath math="\nabla J_\nu"/>. Replacing{" "}
                            <InlineMath math="J"/> by the return of one random rollout does not change the mean. Selecting the best
                            directions and dividing by <InlineMath math="\sigma_R"/> do, so the statement covers the basic estimate and
                            not the full ARS update. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            가중치를 벡터 <InlineMath math="\theta \in \mathbb{R}^n"/>로 쓰고{" "}
                            <InlineMath math="D \sim \mathcal{N}(0, I)"/>라 하자. <InlineMath math="J"/>는 유계이고 측정 가능하다고
                            가정한다. 미분 가능하거나 연속일 필요는 없다.
                        </p>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="z = \theta + \nu D"/>로 치환하면{" "}
                            <InlineMath math="\theta"/>는 Gaussian 밀도에만 남는다.
                        </p>
                        <BlockMath math="J_\nu(\theta) = \int J(z)\, (2\pi\nu^2)^{-n/2} \exp\!\Big(-\frac{\|z - \theta\|^2}{2\nu^2}\Big)\, dz"/>
                        <Terms items={[
                            ["J_\\nu(\\theta)", "부드럽게 만든 return. J(θ + νD)의 평균"],
                            ["z", "흔든 가중치"],
                            ["\\nu", "흔드는 크기"],
                            ["n", "가중치의 수"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 밀도는 매끄럽고 <InlineMath math="J"/>는 유계이므로 적분 안에서 미분할 수 있다. 그러면{" "}
                            <InlineMath math="(z - \theta)/\nu^2 = D/\nu"/>가 곱해져 나온다.
                        </p>
                        <BlockMath math="\nabla J_\nu(\theta) = \frac{1}{\nu}\, \mathbb{E}\big[J(\theta + \nu D)\, D\big]"/>
                        <Terms items={[
                            ["\\nabla J_\\nu(\\theta)", "부드럽게 만든 return의 기울기"],
                            ["D", "원소가 서로 독립인 표준정규분포를 따르는 무작위 방향"],
                            ["J(\\theta + \\nu D)", "흔든 정책의 return"],
                            ["\\nu", "흔드는 크기"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="-D"/>의 분포는 <InlineMath math="D"/>와 같다. 따라서 같은 기울기를{" "}
                            <InlineMath math="-\frac1\nu \mathbb{E}[J(\theta - \nu D)\, D]"/>로도 쓸 수 있다. 두 식을 평균하면 다음과 같다.
                        </p>
                        <BlockMath math="\nabla J_\nu(\theta) = \mathbb{E}\Big[\frac{J(\theta + \nu D) - J(\theta - \nu D)}{2\nu}\, D\Big]"/>
                        <Terms items={[
                            ["J(\\theta \\pm \\nu D)", "짝을 이룬 두 rollout의 return"],
                            ["D", "무작위 방향"],
                            ["\\nu", "흔드는 크기"],
                        ]}/>
                        <p>
                            그러므로 독립인 방향들에 대한 평균은 <InlineMath math="\nabla J_\nu"/>의 unbiased 추정이다.{" "}
                            <InlineMath math="J"/> 대신 무작위성이 있는 rollout 한 번의 return을 써도 평균은 같다. 좋은 방향만 고르거나{" "}
                            <InlineMath math="\sigma_R"/>로 나누면 평균이 달라진다. 따라서 이 결과는 기본 추정에 대한 것이고, ARS의 갱신 전체에
                            대한 것은 아니다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Demo", "Demo")}</h2>
            <T
                en={<>
                    <p>
                        Press train and watch the robot. The cyan line on the floor moves at the requested speed, and the grid lines
                        are 0.5 m apart. Drag to look around. The slider under the picture replays the walk of any earlier policy, so
                        the first attempts can be compared with the current one. A run simulates 450,000 control steps, two and a half
                        hours of robot time. It takes well under a minute on a recent laptop.
                    </p>
                    <p>
                        With the default settings the robot walked 2.3 to 2.4 m at the end, close to the requested 2.4 m, on all eight seeds,
                        without falling. All four feet leave the ground and diagonal pairs move together. Other settings, five seeds
                        each:
                    </p>
                    <ul>
                        <li><code>gait</code> off removes the trot from the reference motion. The robot starts from a plain standing pose and finds its own way
                            of moving its legs. It walked 2.1 to 2.4 m at the end, but learned later: after a third of the training four of
                            the five seeds had covered 0.4 m or less. The return ends at 207 to 254, against 262 to 284 with it.</li>
                        <li><code>reward</code> = <code>exp</code> uses an exponential of the squared speed error, a common choice for
                            legged robots. At 0.6 m/s of error it is nearly flat, so standing still is almost as good as creeping
                            forward. Three seeds walked as well as with the default reward, one started much later, and one was still
                            standing at the end.</li>
                        <li><code>command</code> = 1.0 is harder. The robot covered 3.6 to 3.8 m of the requested 4 m.</li>
                        <li><code>joints</code> on adds the angles and velocities of all joints. The matrix grows to 222 numbers. The robot
                            still covers 2.2 to 2.5 m, but with a rougher walk: the return ends at 211 to 252, depending on the seed.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        학습을 누르면 로봇이 배우는 과정이 보인다. 바닥의 청록색 선은 요청한 속도로 움직이고, 바닥 눈금은 0.5 m 간격이다. 끌면 다른
                        방향에서 볼 수 있다. 그림 아래의 슬라이더로 예전 정책의 걸음을 다시 볼 수 있어서, 처음의 시도와 지금을 비교할 수 있다.
                        한 번 학습하는 동안 제어 스텝 45만 번, 로봇의 시간으로 두 시간 반을 시뮬레이션한다. 최근 노트북에서는 1분이 걸리지 않는다.
                    </p>
                    <p>
                        기본 설정에서는 여덟 seed 모두 끝까지 넘어지지 않았고, 요청한 2.4 m에 가까운 2.3~2.4 m를 걸었다. 네 발이 모두
                        땅에서 떨어지고, 대각선 다리끼리 함께 움직인다. 다른 설정의 결과는 다음과 같다. 각각 seed 다섯 개로 쟀다.
                    </p>
                    <ul>
                        <li><code>gait</code>를 끄면 reference motion에서 trot이 빠진다. 로봇은 서 있는 자세에서 출발해 다리를 움직이는 법을 스스로 찾는다. 끝에는
                            2.1~2.4 m를 걸었지만 배우는 것이 늦다. 학습을 3분의 1쯤 했을 때 다섯 seed 중 넷이 0.4 m도 넘지
                            못했다. 마지막 return은 207~254로, trot이 있을 때의 262~284보다 낮다.</li>
                        <li><code>reward</code>를 <code>exp</code>로 바꾸면 속도 오차 제곱의 지수함수를 쓴다. 다리 로봇에 흔히 쓰는 꼴이다.
                            오차가 0.6 m/s이면 이 함수는 거의 평평해서, 가만히 서 있어도 조금씩 나아가는 것과 점수가 비슷하다. Seed 셋은
                            기본 보상만큼 잘 걸었고, 하나는 훨씬 늦게 걷기 시작했고, 하나는 끝까지 서 있기만 했다.</li>
                        <li><code>command</code>가 1.0이면 더 어렵다. 요청한 4 m 가운데 3.6~3.8 m를 갔다.</li>
                        <li><code>joints</code>를 켜면 모든 관절의 각도와 속도가 입력에 더해진다. 행렬의 숫자가 222개로 늘어난다. 거리는
                            2.2~2.5 m로 비슷하지만 걸음이 거칠어진다. 마지막 return은 seed에 따라 211~252였다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="go2_walk"
                label={t("Go2 learning to walk with ARS", "ARS로 걷기를 배우는 Go2")}
                xLabel={{en: "control steps", ko: "제어 스텝"}}
                controls={[
                    {name: "command", values: [0.3, 0.6, 1.0]},
                    {name: "gait", values: [true, false]},
                    {name: "reward", values: ["linear", "exp"]},
                    {name: "joints", values: [false, true]},
                ]}
                charts={[
                    {
                        title: {en: "Distance walked in 4 s (m)", ko: "4초 동안 걸은 거리 (m)"},
                        series: [
                            {metric: "distance", label: {en: "walked", ko: "걸은 거리"}},
                            {metric: "goal", label: {en: "requested", ko: "요청한 거리"}, dashed: true},
                        ],
                    },
                    {
                        title: {en: "Return of the shown rollout", ko: "화면에 나온 rollout의 return"},
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                ]}
                scene={(props) => <WalkScene {...props}/>}
            />

            <h2>{t("Implementation", "Implementation")}</h2>
            <T
                en={<p>
                    The robot, its reward and the MuJoCo calls are in <code>envs/go2</code>. The physical model comes from MuJoCo
                    Menagerie. The Python version uses the same MuJoCo release, and a script checks that both give the same numbers
                    over a short run.
                </p>}
                ko={<p>
                    로봇과 보상, MuJoCo 호출은 <code>envs/go2</code>에 있다. 물리 모델은 MuJoCo Menagerie의 것을 쓴다. Python 버전도 같은
                    버전의 MuJoCo를 쓰며, 짧은 실행에서 두 구현이 같은 숫자를 내는지 스크립트로 확인한다.
                </p>}
            />
            <Source section="robotics" slug="go2_walk" python={python} typescript={typescript}/>

            <h2>{t("References", "References")}</h2>
            <ul>
                <li>H. Mania, A. Guy, B. Recht,{" "}
                    <a href="https://arxiv.org/abs/1803.07055" target="_blank" rel="noopener noreferrer">
                        Simple random search provides a competitive approach to reinforcement learning</a>, 2018.</li>
                <li>T. Salimans, J. Ho, X. Chen, S. Sidor, I. Sutskever,{" "}
                    <a href="https://arxiv.org/abs/1703.03864" target="_blank" rel="noopener noreferrer">
                        Evolution Strategies as a Scalable Alternative to Reinforcement Learning</a>, 2017.</li>
                <li>A. Iscen, K. Caluwaerts, J. Tan, T. Zhang, E. Coumans, V. Sindhwani, V. Vanhoucke,{" "}
                    <a href="https://arxiv.org/abs/1910.02812" target="_blank" rel="noopener noreferrer">
                        Policies Modulating Trajectory Generators</a>, 2019.</li>
                <li>N. Rudin, D. Hoeller, P. Reist, M. Hutter,{" "}
                    <a href="https://arxiv.org/abs/2109.11978" target="_blank" rel="noopener noreferrer">
                        Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning</a>, 2021.</li>
                <li>K. Zakka et al.,{" "}
                    <a href="https://github.com/google-deepmind/mujoco_menagerie" target="_blank" rel="noopener noreferrer">
                        MuJoCo Menagerie</a>. {t("Go2 model by Unitree Robotics, BSD-3-Clause.", "Go2 모델은 Unitree Robotics가 만들었고 BSD-3-Clause 라이선스다.")}</li>
            </ul>
        </>
    )
}

export default Go2WalkPage
