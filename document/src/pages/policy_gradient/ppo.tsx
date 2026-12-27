import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene, PendulumScene} from "../../components/lab/scenes";
import {ClipFigure} from "../../components/lab/scenes_policy_gradient";
import python from "../../../../python/rl/policy_gradient/ppo.py?raw";
import typescript from "../../libs/rl/algorithms/policy_gradient/ppo.ts?raw";

const PSEUDOCODE = `theta = actor weights;  w = critic weights
repeat:
    collect a batch with pi(. | s; theta)                                    # 1
    compute advantages A by GAE, targets = A + V(s; w), old_logp             # 2
    for K epochs:
        for each random minibatch:                                           # 3
            normalize A within the minibatch                                 # 4
            r = exp(log pi(a | s; theta) - old_logp)
            actor:  ascend mean(min(r * A, clip(r, 1-eps, 1+eps) * A))       # 5
                           + c * mean(entropy)
            critic: descend mean((V(s; w) - target)^2) / 2                   # 6`

const PENDULUM = {
    env: "pendulum", envs: 16, steps: 100000, minibatch: 256, lr: 0.002, gamma: 0.95, reward_scale: 0.2,
}

const PpoPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    TRPO limits each update with a constraint, and solving it takes conjugate gradient and a line search. Proximal
                    policy optimization (Schulman et al., 2017) asks for something similar with ordinary Adam steps. It changes the
                    objective so that moving the policy too far no longer increases it. One batch can then be used for several epochs.
                    The method is short and tolerant of its settings, and it is a common choice for training robot controllers in
                    simulation.
                </p>}
                ko={<p>
                    TRPO는 갱신마다 제약을 걸고, 그 제약을 푸느라 conjugate gradient와 line search를 쓴다. Proximal policy
                    optimization(Schulman et al., 2017)은 비슷한 효과를 평범한 Adam 갱신으로 얻는다. 정책을 너무 멀리 옮겨도 objective에 이득이
                    없도록 objective를 바꾸는 것이다. 그러면 batch 하나를 여러 epoch 동안 쓸 수 있다. 구현이 짧고 설정에 크게 예민하지
                    않아서, 시뮬레이션에서 로봇 제어기를 학습할 때 흔히 쓰인다.
                </p>}
            />

            <h2>{t("The Clipped Objective", "Clipping을 쓴 objective")}</h2>
            <T
                en={<>
                    <p>
                        The surrogate of TRPO multiplies the advantage by the probability ratio between the new and the old policy.
                        Maximized without a limit over several epochs, it drives the ratios far from 1, where the surrogate says
                        nothing about the true return. PPO takes the smaller of two values:
                    </p>
                    <BlockMath math="\begin{gathered} r(\theta) = \frac{\pi_\theta(a \mid s)}{\pi_{\mathrm{old}}(a \mid s)} \\[4pt] L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}\Big[\min\big(r(\theta)\, \hat A,\; \mathrm{clip}(r(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon)\, \hat A\big)\Big] \end{gathered}"/>
                    <Terms items={[
                        ["r(\\theta)", "probability ratio; 1 at the start of the update"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "policy being trained and policy that collected the batch"],
                        ["\\hat A", "advantage estimated with GAE"],
                        ["\\varepsilon", <><strong>new term</strong>: clip range, 0.2 by default</>],
                        ["\\mathrm{clip}(x, l, u)", <><strong>new term</strong>: x limited to the interval from l to u</>],
                        ["\\hat{\\mathbb{E}}", "average over the samples"],
                    ]}/>
                    <ClipFigure/>
                    <p>
                        For a good action the objective grows with its probability until the ratio reaches{" "}
                        <InlineMath math="1 + \varepsilon"/> and is flat after that, so the gradient of this sample is zero. For a
                        bad action it is flat below <InlineMath math="1 - \varepsilon"/>. The minimum matters in the opposite case.
                        If an earlier step moved a ratio in the wrong direction, the sample keeps its full gradient and pulls the
                        policy back.
                    </p>
                    <p>
                        Clipping removes an incentive and does not impose a limit. Samples share weights, so the gradient of one
                        sample can push the ratio of another far outside the interval. The demo reports this share. In the first
                        updates it averages 13 to 15%, and single updates go above 30%.
                    </p>
                </>}
                ko={<>
                    <p>
                        TRPO의 surrogate objective는 새 정책과 예전 정책의 probability ratio를 advantage에 곱한 것이다. 제한 없이 여러 epoch 동안 최대화하면
                        probability ratio가 1에서 멀어지는데, 거기서는 surrogate objective가 실제 return에 대해 아무것도 말해 주지 않는다. PPO는 두 값 중 작은
                        쪽을 쓴다.
                    </p>
                    <BlockMath math="\begin{gathered} r(\theta) = \frac{\pi_\theta(a \mid s)}{\pi_{\mathrm{old}}(a \mid s)} \\[4pt] L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}\Big[\min\big(r(\theta)\, \hat A,\; \mathrm{clip}(r(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon)\, \hat A\big)\Big] \end{gathered}"/>
                    <Terms items={[
                        ["r(\\theta)", "probability ratio. 갱신을 시작할 때는 1이다"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "학습하는 정책과 batch를 모은 정책"],
                        ["\\hat A", "GAE로 추정한 advantage"],
                        ["\\varepsilon", <><strong>새로 추가된 항</strong>. clip 범위. 기본값은 0.2다</>],
                        ["\\mathrm{clip}(x, l, u)", <><strong>새로 추가된 항</strong>. x를 l 이상 u 이하로 제한한 값</>],
                        ["\\hat{\\mathbb{E}}", "sample에 대한 평균"],
                    ]}/>
                    <ClipFigure/>
                    <p>
                        좋은 행동이라면 확률을 높일수록 objective가 커지다가 probability ratio가 <InlineMath math="1 + \varepsilon"/>에 이르면
                        평평해진다. 그 뒤로 이 sample의 기울기는 0이다. 나쁜 행동은 <InlineMath math="1 - \varepsilon"/> 아래에서
                        평평하다. 최솟값을 취하는 것은 반대 경우에 필요하다. 앞선 갱신이 probability ratio를 잘못된 방향으로 옮겨 놓았다면, 그 sample은
                        기울기를 그대로 유지해서 정책을 되돌린다.
                    </p>
                    <p>
                        Clipping은 더 움직일 동기를 없앨 뿐 움직임을 막지는 않는다. Sample들이 가중치를 공유하므로, 한 sample의 기울기가 다른
                        sample의 probability ratio를 범위 밖으로 멀리 밀어낼 수 있다. 데모가 이 비율을 보여 준다. 학습 초기의 갱신에서는
                        평균 13~15%의 sample이 clip 범위 밖에서 끝나고, 30%를 넘는 갱신도 있다.
                    </p>
                </>}
            />

            <h2>{t("The KL Penalty Variant", "KL penalty를 쓰는 변형")}</h2>
            <T
                en={<>
                    <p>
                        The paper also describes a version closer to TRPO. It subtracts the KL divergence with a coefficient that is
                        adjusted after every update:
                    </p>
                    <BlockMath math="\begin{gathered} L^{\mathrm{KL}}(\theta) = \hat{\mathbb{E}}\big[\,r(\theta)\, \hat A - \beta\, D_{\mathrm{KL}}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)\,\big] \\[4pt] \beta \leftarrow \begin{cases} 2 \beta & \text{if } \hat d > 1.5\, d_{\mathrm{targ}} \\ \beta / 2 & \text{if } \hat d < d_{\mathrm{targ}} / 1.5 \end{cases} \end{gathered}"/>
                    <Terms items={[
                        ["r(\\theta), \\hat A", "probability ratio and estimated advantage"],
                        ["D_{\\mathrm{KL}}", "KL divergence between the old and the new action distribution"],
                        ["\\beta", <><strong>new term</strong>: penalty coefficient, starting at 1</>],
                        ["\\hat d", "mean KL divergence measured after the update"],
                        ["d_{\\mathrm{targ}}", <><strong>new term</strong>: desired KL divergence per update (<code>target_kl</code>)</>],
                        ["\\pi_{\\mathrm{old}}, \\pi_\\theta", "old and new policy"],
                    ]}/>
                    <p>
                        The coefficient reacts one update late, so a single update can overshoot the target. In the experiments of the
                        paper clipping did better, and it became the usual form of PPO.
                    </p>
                </>}
                ko={<>
                    <p>
                        논문에는 TRPO에 더 가까운 변형도 나온다. KL divergence에 계수를 곱해 빼고, 갱신할 때마다 계수를 조절한다.
                    </p>
                    <BlockMath math="\begin{gathered} L^{\mathrm{KL}}(\theta) = \hat{\mathbb{E}}\big[\,r(\theta)\, \hat A - \beta\, D_{\mathrm{KL}}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)\,\big] \\[4pt] \beta \leftarrow \begin{cases} 2 \beta & \text{if } \hat d > 1.5\, d_{\mathrm{targ}} \\ \beta / 2 & \text{if } \hat d < d_{\mathrm{targ}} / 1.5 \end{cases} \end{gathered}"/>
                    <Terms items={[
                        ["r(\\theta), \\hat A", "probability ratio와 추정한 advantage"],
                        ["D_{\\mathrm{KL}}", "예전 행동 분포와 새 행동 분포 사이의 KL divergence"],
                        ["\\beta", <><strong>새로 추가된 항</strong>. penalty의 계수. 1에서 시작한다</>],
                        ["\\hat d", "갱신한 뒤에 잰 평균 KL divergence"],
                        ["d_{\\mathrm{targ}}", <><strong>새로 추가된 항</strong>. 갱신마다 목표로 하는 KL divergence(<code>target_kl</code>)</>],
                        ["\\pi_{\\mathrm{old}}, \\pi_\\theta", "예전 정책과 새 정책"],
                    ]}/>
                    <p>
                        계수는 한 박자 늦게 반응하므로 갱신 한 번이 목표를 크게 넘을 수 있다. 논문의 실험에서는 clipping이 더 나았고, 보통
                        PPO라고 하면 clipping을 쓰는 쪽을 가리킨다.
                    </p>
                </>}
            />

            <h2>{t("Details That Affect the Result", "결과를 좌우하는 구현 세부")}</h2>
            <T
                en={<>
                    <p>
                        Engstrom et al. (2020) found that much of the reported advantage of PPO over TRPO came from
                        implementation choices that the main text of the paper hardly mentions, and Huang et al. (2022) list 37 of
                        them. The following ones are in our code.
                    </p>
                    <ul>
                        <li><strong>Advantage normalization.</strong> Each minibatch is shifted to mean 0 and scaled to standard
                            deviation 1. The step size then does not depend on the size of the rewards.</li>
                        <li><strong>Time limits.</strong> An episode cut off by the time limit is not a failure. Its last TD error keeps the
                            value of the state that was reached. Only a true termination sets that value to 0.</li>
                        <li><strong>Gradient clipping.</strong> The norm of the actor's gradient is limited to 0.5.</li>
                        <li><strong>Small last layer.</strong> The output weights of the policy start 100 times smaller than usual, so
                            the first policy is close to uniform in every state.</li>
                        <li><strong>Reward scale.</strong> Rewards are multiplied by a constant so that the critic's targets are near
                            1.</li>
                        <li><strong>Continuous actions.</strong> The policy is a Gaussian with a learned standard deviation that does
                            not depend on the state. The environment limits the torque, but the log-probability must be that of the
                            sample <em>before</em> limiting.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        Engstrom et al.(2020)은 PPO가 TRPO보다 좋다고 보고된 차이의 상당 부분이 논문 본문에서 거의 언급하지 않은 구현 방식에서
                        왔다는 것을 보였다. Huang et al.(2022)은 이런 세부 사항을 37개로 정리했다. 이 페이지의 코드에는 다음이 들어 있다.
                    </p>
                    <ul>
                        <li><strong>Advantage 정규화.</strong> Minibatch마다 평균을 0, 표준편차를 1로 맞춘다. 그러면 step size가 보상의
                            크기에 좌우되지 않는다.</li>
                        <li><strong>시간 제한.</strong> 시간이 다 되어 끊긴 episode는 실패가 아니다. 마지막 TD error에 도달한 상태의 value를
                            남긴다. 이 value를 0으로 두는 것은 진짜 종료뿐이다.</li>
                        <li><strong>Gradient clipping.</strong> Actor 기울기의 norm을 0.5 이하로 제한한다.</li>
                        <li><strong>작은 마지막 layer.</strong> 정책의 output layer 가중치를 보통보다 100배 작게 시작한다. 그래서 첫 정책은 모든
                            상태에서 균등 분포에 가깝다.</li>
                        <li><strong>보상의 크기.</strong> 보상에 상수를 곱해 critic의 target이 1 근처에 오게 한다.</li>
                        <li><strong>연속 행동.</strong> 정책은 Gaussian이고, 표준편차는 상태와 무관한 학습 파라미터다. 토크는 환경이 제한한다.
                            이때 log 확률은 제한하기 <em>전</em>의 sample로 계산해야 한다.</li>
                    </ul>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No improvement guarantee.</strong> The clipped objective is a lower bound of the unclipped surrogate,
                        shown below. It is not a lower bound of the true return.</li>
                    <li><strong>Nearly on-policy.</strong> A batch is reused for about 10 epochs and then dropped. This uses data
                        better than A2C and much worse than off-policy methods such as SAC.</li>
                    <li><strong>First order only.</strong> The cost per update is <InlineMath math="K"/> forward and backward passes
                        over the batch for both networks.</li>
                    <li><strong>Discrete and continuous actions</strong> need only a different log-probability.</li>
                    <li><strong>Scales with simulation.</strong> Many copies of the environment can fill one batch. When a simulator
                        is fast, the poor use of data matters less than simple parallel execution.</li>
                </ul>}
                ko={<ul>
                    <li><strong>개선이 보장되지 않는다.</strong> Clipping을 쓴 objective는 clipping이 없는 surrogate objective의 하한이다. 아래에서
                        증명한다. 실제 return의 하한은 아니다.</li>
                    <li><strong>거의 on-policy다.</strong> Batch 하나를 10 epoch쯤 다시 쓰고 버린다. A2C보다는 데이터를 잘 쓰고, SAC 같은
                        off-policy 방법보다는 훨씬 많이 쓴다.</li>
                    <li><strong>일차 미분만 쓴다.</strong> 갱신 한 번에 두 신경망의 forward pass와 backward pass를 batch 전체에 대해{" "}
                        <InlineMath math="K"/>번 한다.</li>
                    <li><strong>이산 행동과 연속 행동</strong>에 모두 쓸 수 있다. log 확률만 바꾸면 된다.</li>
                    <li><strong>시뮬레이션과 함께 확장된다.</strong> 병렬 환경 여러 개로 batch 하나를 채울 수 있다. 시뮬레이터가 빠르면
                        데이터를 많이 쓰는 단점보다 병렬화가 쉽다는 장점이 크다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The outer loop is that of A2C. The inner loop trains on the same batch several times.
                </p>}
                ko={<p>
                    바깥 루프는 A2C와 같다. 안쪽 루프에서 같은 batch로 여러 번 학습한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Eight copies of the environment take 128 steps each. Episodes continue across batches.</li>
                    <li>Compute advantages, targets, and old log-probabilities once and store them as constants. Taking{" "}
                        <code>old_logp</code> from the network that is being trained makes every ratio 1 and disables the clipping,
                        a bug that raises no error.</li>
                    <li>Shuffle again in every epoch.</li>
                    <li>Normalize the advantages only. The critic's targets keep their scale.</li>
                    <li>The minimum is taken per sample, before averaging.</li>
                    <li>The critic uses its own network and optimizer here. With shared layers the two losses are added with a
                        weight.</li>
                </ol>}
                ko={<ol>
                    <li>병렬 환경 8개가 128스텝씩 진행한다. Episode는 batch가 바뀌어도 이어진다.</li>
                    <li>Advantage, target, 예전 log 확률은 한 번만 계산해 상수로 저장한다. 학습 중인 신경망에서 <code>old_logp</code>를
                        구하면 probability ratio가 항상 1이 되어 clipping이 작동하지 않는다. 오류도 나지 않는 버그다.</li>
                    <li>Epoch마다 순서를 새로 섞는다.</li>
                    <li>Advantage만 정규화한다. Critic의 target은 크기를 그대로 둔다.</li>
                    <li>최솟값은 sample마다 구하고, 그다음에 평균한다.</li>
                    <li>여기서는 critic에 별도의 신경망과 optimizer를 쓴다. Layer를 공유한다면 두 손실에 가중치를 주어 더한다.</li>
                </ol>}
            />

            <Proof title={t("The clipped objective is a lower bound of the surrogate", "clipping을 쓴 objective가 surrogate objective의 하한인 이유")}>
                <T
                    en={<>
                        <p>
                            Let <InlineMath math="L(\theta) = \hat{\mathbb{E}}[r(\theta) \hat A]"/> be the unclipped surrogate on a
                            fixed batch, with <InlineMath math="r"/> differentiable in <InlineMath math="\theta"/> and{" "}
                            <InlineMath math="\varepsilon > 0"/>.
                        </p>
                        <p><strong>Step 1.</strong> The minimum of two numbers is at most the first one. This holds for every sample
                            and therefore for the average:</p>
                        <BlockMath math="L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}\big[\min(r \hat A,\, \mathrm{clip}(r, 1-\varepsilon, 1+\varepsilon)\hat A)\big] \le \hat{\mathbb{E}}\big[r \hat A\big] = L(\theta)"/>
                        <Terms items={[
                            ["L^{\\mathrm{CLIP}}, L", "clipped objective and unclipped surrogate"],
                            ["r", "probability ratio of a sample, a function of the weights"],
                            ["\\hat A", "advantage of the sample, fixed"],
                            ["\\varepsilon", "clip range"],
                            ["\\hat{\\mathbb{E}}", "average over the batch"],
                            ["\\theta", "policy weights"],
                        ]}/>
                        <p><strong>Step 2.</strong> At <InlineMath math="\theta_{\mathrm{old}}"/> all ratios are 1, inside the
                            interval. By continuity they stay inside for all nearby weights, where clipping changes nothing. Hence
                            the two functions agree in a neighbourhood, and</p>
                        <BlockMath math="L^{\mathrm{CLIP}}(\theta_{\mathrm{old}}) = L(\theta_{\mathrm{old}}), \qquad \nabla L^{\mathrm{CLIP}}(\theta_{\mathrm{old}}) = \nabla L(\theta_{\mathrm{old}}) = \hat{\mathbb{E}}\big[\nabla \log \pi_\theta(a \mid s)\, \hat A\big]"/>
                        <Terms items={[
                            ["\\theta_{\\mathrm{old}}", "weights that collected the batch"],
                            ["\\nabla", "gradient with respect to the weights, evaluated at the old weights"],
                            ["\\pi_\\theta(a \\mid s)", "policy"],
                            ["\\hat A, \\hat{\\mathbb{E}}", "advantage, average over the batch"],
                            ["L^{\\mathrm{CLIP}}, L", "clipped objective and unclipped surrogate"],
                        ]}/>
                        <p>
                            The first gradient step is therefore an ordinary policy gradient step. Nothing here bounds the
                            difference between <InlineMath math="L"/> and the true return. That would need a bound on the KL
                            divergence in every state, as in TRPO. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            batch를 고정하고 clipping이 없는 surrogate objective를{" "}
                            <InlineMath math="L(\theta) = \hat{\mathbb{E}}[r(\theta) \hat A]"/>라 하자. <InlineMath math="r"/>은{" "}
                            <InlineMath math="\theta"/>로 미분할 수 있고 <InlineMath math="\varepsilon > 0"/>이다.
                        </p>
                        <p><strong>1단계.</strong> 두 수의 최솟값은 첫 번째 수를 넘지 않는다. Sample마다 성립하므로 평균에도 성립한다.</p>
                        <BlockMath math="L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}\big[\min(r \hat A,\, \mathrm{clip}(r, 1-\varepsilon, 1+\varepsilon)\hat A)\big] \le \hat{\mathbb{E}}\big[r \hat A\big] = L(\theta)"/>
                        <Terms items={[
                            ["L^{\\mathrm{CLIP}}, L", "clipping을 쓴 objective와 쓰지 않은 surrogate objective"],
                            ["r", "sample의 probability ratio. 가중치의 함수다"],
                            ["\\hat A", "sample의 advantage. 고정된 값이다"],
                            ["\\varepsilon", "clip 범위"],
                            ["\\hat{\\mathbb{E}}", "batch에 대한 평균"],
                            ["\\theta", "정책의 가중치"],
                        ]}/>
                        <p><strong>2단계.</strong> <InlineMath math="\theta_{\mathrm{old}}"/>에서는 probability ratio가 모두 1이고 구간 안에 있다.
                            연속성에 따라 가까운 가중치에서도 구간 안에 머물고, 거기서는 clipping이 아무것도 바꾸지 않는다. 따라서 두 함수는
                            그 근방에서 일치한다.</p>
                        <BlockMath math="L^{\mathrm{CLIP}}(\theta_{\mathrm{old}}) = L(\theta_{\mathrm{old}}), \qquad \nabla L^{\mathrm{CLIP}}(\theta_{\mathrm{old}}) = \nabla L(\theta_{\mathrm{old}}) = \hat{\mathbb{E}}\big[\nabla \log \pi_\theta(a \mid s)\, \hat A\big]"/>
                        <Terms items={[
                            ["\\theta_{\\mathrm{old}}", "batch를 모은 가중치"],
                            ["\\nabla", "가중치에 대한 기울기. 예전 가중치에서 계산한다"],
                            ["\\pi_\\theta(a \\mid s)", "정책"],
                            ["\\hat A, \\hat{\\mathbb{E}}", "advantage, batch에 대한 평균"],
                            ["L^{\\mathrm{CLIP}}, L", "clipping을 쓴 objective와 쓰지 않은 surrogate objective"],
                        ]}/>
                        <p>
                            그래서 첫 번째 갱신은 평범한 policy gradient와 같다. 여기에는 <InlineMath math="L"/>과 실제 return의 차이를 제한하는
                            내용이 없다. 그러려면 TRPO처럼 모든 상태의 KL divergence를 제한해야 한다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        <strong>Cart-pole.</strong> With the default settings all five seeds we tried reached the maximum return of 200
                        within about 25,000 steps and stayed there. Set <code>objective</code> to <code>none</code> and the KL
                        divergence per update becomes 50 to 100 times larger or more. The return rises faster at first and then becomes
                        unstable. Two of the five seeds had collapsed to about 60 by the end. With <code>epochs</code> at 1 the batch is barely
                        used: the return climbs later and keeps varying between about 120 and 200.
                    </p>
                    <p>
                        The value chart shows the effect of the time limit. The network cannot see the remaining time, so the consistent value
                        of a pole that never falls is <InlineMath math="1 / (1 - \gamma) = 100"/>, and the critic settles there. With{" "}
                        <code>bootstrap_timeout</code> off, the time limit counts as a fall. Upright states then receive
                        contradictory targets, and the mean value stays at roughly 60 to 85. The return hardly suffers on this
                        easy task.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>cart-pole.</strong> 기본 설정에서는 seed 다섯 개 모두 약 25,000스텝 안에 최고 return인 200에 도달했고 끝까지
                        유지했다. <code>objective</code>를 <code>none</code>으로 바꾸면 갱신마다 KL divergence가 50~100배 이상 커진다. Return은
                        처음에 더 빨리 오르지만 곧 불안정해지고, 다섯 seed 중 둘은 끝에 60 근처까지 무너졌다. <code>epochs</code>를 1로 두면
                        batch를 제대로 써먹지 못한다. Return이 늦게 오르고, 그 뒤로도 120과 200 사이를 오르내린다.
                    </p>
                    <p>
                        Value 그래프에서는 시간 제한의 영향을 볼 수 있다. 신경망은 남은 시간을 모른다. 그래서 쓰러지지 않는 막대에 일관되게 줄 수
                        있는 value는 <InlineMath math="1 / (1 - \gamma) = 100"/>이고, critic은 이 값에 자리 잡는다.{" "}
                        <code>bootstrap_timeout</code>을 끄면 시간이 다 된 것을 쓰러진 것으로 친다. 똑바로 선 상태에 서로 모순되는 target이
                        주어지고, 평균 value는 대략 60~85에 머문다. 이 쉬운 과제에서는 return이 거의 나빠지지 않는다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="ppo"
                label={t("PPO on cart-pole", "cart-pole을 배우는 PPO")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "objective", values: ["clip", "kl_penalty", "none"]},
                    {name: "clip", values: [0.05, 0.2, 0.5]},
                    {name: "epochs", values: [1, 10, 30]},
                    {name: "bootstrap_timeout", values: [true, false]},
                ]}
                charts={[
                    {
                        title: {en: "Return of finished episodes", ko: "끝난 episode의 return"}, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Mean value of the visited states", ko: "방문한 상태의 평균 value"},
                        series: [{metric: "value", label: {en: "critic", ko: "critic"}}],
                        marks: [{y: 100, label: {en: "true value if the pole never falls", ko: "막대가 쓰러지지 않을 때의 true value"}}],
                    },
                    {
                        title: {en: "Mean KL divergence of the update", ko: "갱신의 평균 KL divergence"},
                        series: [{metric: "kl", label: {en: "KL divergence", ko: "KL divergence"}}],
                    },
                    {
                        title: {en: "Share of ratios outside the clip range", ko: "clip 범위를 벗어난 probability ratio의 비율"},
                        series: [{metric: "clip_fraction", label: {en: "clip fraction", ko: "clip fraction"}}],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />
            <T
                en={<p>
                    <strong>Pendulum.</strong> The same code with a Gaussian policy swings up a pendulum whose motor is too weak to
                    lift it directly. The orange arc is the torque. An episode of 200 steps costs about 120 with the first policy.
                    After 40,000 to 50,000 steps the return of all five seeds was above −30, which means that the pendulum swings up
                    and stays upright. Without the limit (<code>none</code>) none of the seeds learned the task. The
                    time limit matters more here, because every episode ends by the time limit. With <code>bootstrap_timeout</code> off
                    all five seeds still learned, but later: between 40,000 and 50,000 steps four of them were still around −70.
                </p>}
                ko={<p>
                    <strong>진자.</strong> 같은 코드에 Gaussian 정책을 써서 진자를 휘둘러 세운다. 모터가 약해서 한 번에 들어 올릴 수는 없다.
                    주황색 호가 토크다. 첫 정책으로는 200스텝짜리 episode의 return이 −120쯤 된다. Seed 다섯 개 모두 40,000~50,000스텝 뒤에는
                    return이 −30을 넘었다. 진자가 올라가서 선 채로 버틴다는 뜻이다. Clipping을 없애면(<code>none</code>) 어떤 seed도 이 과제를
                    배우지 못했다. 여기서는 모든 episode가 시간 제한으로 끝나므로 그 처리가 더 중요하다.{" "}
                    <code>bootstrap_timeout</code>을 꺼도 다섯 seed 모두 배우기는 했지만 더 늦었다. 40,000~50,000스텝 구간에서 넷은
                    아직 −70 근처였다.
                </p>}
            />
            <TrainingLab
                slug="ppo"
                overrides={PENDULUM}
                label={t("PPO on the pendulum", "진자를 배우는 PPO")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "objective", values: ["clip", "kl_penalty", "none"]},
                    {name: "bootstrap_timeout", values: [true, false]},
                ]}
                charts={[
                    {
                        title: {en: "Return of finished episodes", ko: "끝난 episode의 return"},
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Entropy of the policy", ko: "정책의 entropy"},
                        series: [{metric: "entropy", label: {en: "entropy", ko: "entropy"}}],
                    },
                ]}
                scene={({frame}) => <PendulumScene poses={frame.arrays.poses}/>}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    One file covers both tasks. The distributions and the rollout collector are in <code>common.py</code> and{" "}
                    <code>common.ts</code>. The networks are separate and small (two layers of 32 units), the step size is constant,
                    and the critic's loss is not clipped.
                </p>}
                ko={<p>
                    파일 하나로 두 과제를 모두 다룬다. 분포와 rollout 수집은 <code>common.py</code>와 <code>common.ts</code>에 있다. Actor와
                    critic은 32개짜리 layer 두 개를 쓰는 별도의 작은 신경망이다. Step size는 일정하게 두고, critic의 손실에는 clipping을 쓰지
                    않는다.
                </p>}
            />
            <Source section="policy_gradient" slug="ppo" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov,{" "}
                    <a href="https://arxiv.org/abs/1707.06347" target="_blank" rel="noopener noreferrer">
                        <em>Proximal Policy Optimization Algorithms</em></a>, 2017.
                </li>
                <li>
                    L. Engstrom, A. Ilyas, S. Santurkar, D. Tsipras, F. Janoos, L. Rudolph, A. Madry,{" "}
                    <a href="https://arxiv.org/abs/2005.12729" target="_blank" rel="noopener noreferrer">
                        <em>Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO</em></a>, ICLR 2020.
                </li>
                <li>
                    S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang,{" "}
                    <a href="https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details" target="_blank" rel="noopener noreferrer">
                        <em>The 37 Implementation Details of Proximal Policy Optimization</em></a>, ICLR Blog Track, 2022.
                </li>
                <li>
                    F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev,{" "}
                    <a href="https://arxiv.org/abs/1712.00378" target="_blank" rel="noopener noreferrer">
                        <em>Time Limits in Reinforcement Learning</em></a>, ICML 2018.
                </li>
            </ul>
        </>
    )
}

export default PpoPage
