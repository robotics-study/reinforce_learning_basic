import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {CartPoleScene} from "../../components/lab/scenes";
import python from "../../../../python/rl/value_based/dqn.py?raw";
import typescript from "../../libs/rl/algorithms/value_based/dqn.ts?raw";

const PSEUDOCODE = `theta = random weights;  theta_target = theta;  D = empty replay buffer
for each environment step:
    a = random action with probability epsilon, else argmax Q(s; theta)      # 1
    s', r, terminated = environment(s, a)
    store (s, a, r, s', terminated) in D                                     # 2
    sample a random minibatch from D                                         # 3
    y = r                                      if terminated                 # 4
        r + gamma * max Q(s'; theta_target)    otherwise
    one Adam step on the mean of Huber(Q(s, a; theta) - y)                   # 5
    every C updates: theta_target = theta                                    # 6`

const DqnPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Replacing the Q-learning table with a neural network looks like a small change, and it used to fail. The
                    values oscillated or grew without bound. The Deep Q-Network (Mnih et al., 2013, 2015) kept the Q-learning
                    update and added two mechanisms, a replay buffer and a target network. With them, one architecture learned
                    dozens of Atari games from pixels. Here a smaller version learns to balance a pole in your browser.
                </p>}
                ko={<p>
                    Q-learning의 표를 신경망으로 바꾸는 것은 작은 변화처럼 보이지만, 예전에는 잘 되지 않았다. Value가 진동하거나 끝없이
                    커졌다. Deep Q-Network(Mnih et al., 2013, 2015)는 Q-learning의 갱신식을 그대로 두고 장치 두 개를 더했다. Replay
                    buffer와 target network다. 이 둘 덕분에 같은 구조의 신경망이 화면 픽셀만 보고 Atari 게임 수십 개를 배웠다. 여기서는
                    작은 DQN이 브라우저 안에서 막대 세우기를 배운다.
                </p>}
            />

            <h2>{t("Approximating Q with a Neural Network", "Neural Network로 Q 근사하기")}</h2>
            <T
                en={<>
                    <p>
                        The cart-pole state is four real numbers: position, velocity, angle, and angular velocity. No table can
                        list them all. A network <InlineMath math="Q(s, \cdot\,; \theta)"/> takes the state and outputs one value
                        per action, so a single forward pass is enough to find the maximum. Learning becomes regression toward the
                        Q-learning target:
                    </p>
                    <BlockMath math="\begin{gathered} L(\theta) = \mathbb{E}_{(s,a,r,s',d) \sim D}\big[\,\ell\big(Q(s,a;\theta) - y\big)\,\big] \\[4pt] y = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a'; \theta^-) \end{gathered}"/>
                    <Terms items={[
                        ["\\theta", "weights of the network being trained"],
                        ["\\theta^-", <><strong>new term</strong>: weights of the target network, an older copy of <InlineMath math="\theta"/></>],
                        ["D", <><strong>new term</strong>: replay buffer, the store of past transitions</>],
                        ["d", "1 if the episode truly ended at s', otherwise 0"],
                        ["y", "regression target, treated as a constant when differentiating"],
                        ["\\ell", "Huber loss: quadratic near zero, linear beyond 1"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The gradient flows only through <InlineMath math="Q(s,a;\theta)"/> and not through{" "}
                        <InlineMath math="y"/>. This is a semi-gradient, as in TD learning, so DQN is not gradient descent on any
                        fixed objective. For this reason it needs additional measures to stay stable.
                    </p>
                </>}
                ko={<>
                    <p>
                        Cart-pole의 상태는 위치, 속도, 각도, 각속도의 실수 네 개다. 이런 상태를 표에 모두 적을 수는 없다. 신경망{" "}
                        <InlineMath math="Q(s, \cdot\,; \theta)"/>는 상태를 받아 행동마다 값을 하나씩 내놓는다. 그래서 forward pass 한 번이면
                        최댓값을 구할 수 있다. 학습은 Q-learning의 target을 맞히는 회귀 문제가 된다.
                    </p>
                    <BlockMath math="\begin{gathered} L(\theta) = \mathbb{E}_{(s,a,r,s',d) \sim D}\big[\,\ell\big(Q(s,a;\theta) - y\big)\,\big] \\[4pt] y = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a'; \theta^-) \end{gathered}"/>
                    <Terms items={[
                        ["\\theta", "학습하는 신경망의 가중치"],
                        ["\\theta^-", <><strong>새로 추가된 항</strong>. target network의 가중치. <InlineMath math="\theta"/>의 예전 사본이다</>],
                        ["D", <><strong>새로 추가된 항</strong>. 지난 transition을 모아 둔 replay buffer</>],
                        ["d", "s'에서 episode가 정말로 끝났으면 1, 아니면 0"],
                        ["y", "회귀의 target. 미분할 때는 상수로 본다"],
                        ["\\ell", "Huber 손실. 0 근처에서는 이차식, 1을 넘으면 일차식이다"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        기울기는 <InlineMath math="Q(s,a;\theta)"/>로만 흐르고 <InlineMath math="y"/>로는 흐르지 않는다. TD 학습과 같은
                        semi-gradient다. 따라서 DQN은 고정된 objective를 내려가는 gradient descent가 아니다. 안정시키는 장치가 따로 필요한
                        이유가 여기에 있다.
                    </p>
                </>}
            />

            <h2>{t("Replay Buffer and Target Network", "Replay buffer와 target network")}</h2>
            <T
                en={<>
                    <p>
                        <strong>Consecutive samples are almost the same.</strong> Successive frames of cart-pole differ by 0.02 s.
                        A minibatch of them holds little information, and the network fits the current motion of the pole and forgets the rest. The <em>replay buffer</em> stores transitions and trains on random draws from it. The
                        batch then covers many situations, and each transition is used several times. This is allowed only because
                        Q-learning is off-policy: the stored actions came from older versions of the policy.
                    </p>
                    <p>
                        <strong>The target moves with the network.</strong> Neighbouring states share weights, so raising{" "}
                        <InlineMath math="Q(s,a)"/> also raises <InlineMath math="Q(s', \cdot)"/>, which raises the target, and so
                        on. The <em>target network</em> breaks this loop by freezing the weights that compute the target for{" "}
                        <InlineMath math="C"/> updates. Each period is then ordinary regression toward fixed numbers, and copying
                        the weights performs one step of approximate value iteration.
                    </p>
                    <p>
                        Two smaller details matter as well. The Huber loss limits the influence of a single bad target. And a time limit
                        is not a failure: when an episode is cut off at 200 steps, the pole is still up, so the target must keep
                        its bootstrap term. Only a real fall sets <InlineMath math="d = 1"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>연속한 sample은 거의 같다.</strong> Cart-pole의 이웃한 두 프레임은 0.02초 차이다. 이런 sample로 채운
                        minibatch에는 정보가 적다. 신경망은 지금 막대가 처한 상황에만 맞춰지고 나머지는 잊는다. <em>Replay buffer</em>는
                        transition을 모아 두고 무작위로 꺼내 학습한다. 그러면 batch 하나에 여러 상황이 담기고, transition 하나를 여러 번 쓸 수 있다.
                        이렇게 해도 되는 것은 Q-learning이 off-policy이기 때문이다. 저장된 행동은 예전 정책이 고른 것이다.
                    </p>
                    <p>
                        <strong>Target이 신경망과 함께 움직인다.</strong> 이웃한 상태는 가중치를 공유한다. 그래서{" "}
                        <InlineMath math="Q(s,a)"/>를 올리면 <InlineMath math="Q(s', \cdot)"/>도 올라가고, 그러면 target이 올라가는 일이
                        되풀이된다. <em>Target network</em>는 target을 계산하는 가중치를 <InlineMath math="C"/>번 갱신하는 동안 고정해 이
                        고리를 끊는다. 그동안의 학습은 고정된 숫자를 맞히는 평범한 회귀가 되고, 가중치를 복사할 때마다 approximate value iteration을
                        한 단계 진행한 셈이 된다.
                    </p>
                    <p>
                        작지만 중요한 점이 두 가지 더 있다. Huber 손실은 잘못된 target 하나가 끼치는 영향을 제한한다. 그리고 시간 제한은
                        실패가 아니다. Episode가 200스텝에서 끊겨도 막대는 아직 서 있으므로 target에 bootstrap 항을 남겨야 한다. 정말로
                        넘어졌을 때만 <InlineMath math="d = 1"/>이다.
                    </p>
                </>}
            />

            <h2>{t("Reward and Input Scale", "보상과 입력의 크기")}</h2>
            <T
                en={<>
                    <p>
                        Cart-pole is usually posed with a reward of 1 per step. This engine learns from a different signal, 0 per
                        step and <InlineMath math="-1"/> on a fall. If a policy falls after <InlineMath math="N"/> steps, its value
                        under the two rewards is
                    </p>
                    <BlockMath math="V_{\text{step}} = \frac{1 - \gamma^{N}}{1 - \gamma}, \qquad V_{\text{fall}} = -\gamma^{N-1}, \qquad V_{\text{step}} = \frac{1 + \gamma V_{\text{fall}}}{1 - \gamma}"/>
                    <Terms items={[
                        ["N", "number of steps until the pole falls or the cart leaves the track"],
                        ["V_{\\text{step}}", "value when every step pays 1"],
                        ["V_{\\text{fall}}", "value when only a fall is punished, with -1"],
                        ["\\gamma", "discount factor, below 1"],
                    ]}/>
                    <p>
                        The last equation is increasing in <InlineMath math="V_{\text{fall}}"/>, and it is linear, so it also holds
                        in expectation. Both rewards therefore rank all policies the same way. What differs is what the network has
                        to learn. A policy that never falls is worth <InlineMath math="1/(1-\gamma) = 100"/> with the first reward
                        and 0 with the second. The network starts near 0, so in the first case it must raise every output to about
                        100, a constant that says nothing about which action is better. It can only do so gradually, because with
                        rewards of 1 the targets grow by at most a factor of <InlineMath math="\gamma"/> plus 1 per weight copy.
                    </p>
                    <p>
                        The inputs are scaled for a similar reason. The pole angle stays within 0.21 rad while the velocities reach
                        about 3, so the raw angle would hardly move the first layer. The engine multiplies each component by a
                        constant that brings it to a size near 1.
                    </p>
                </>}
                ko={<>
                    <p>
                        Cart-pole은 보통 한 스텝마다 보상 1을 준다. 이 엔진은 다른 보상으로 학습한다. 스텝마다 0을 주고 넘어질 때만{" "}
                        <InlineMath math="-1"/>을 준다. 어떤 정책이 <InlineMath math="N"/>스텝 뒤에 넘어진다면 두 보상에서의 value는
                        다음과 같다.
                    </p>
                    <BlockMath math="V_{\text{step}} = \frac{1 - \gamma^{N}}{1 - \gamma}, \qquad V_{\text{fall}} = -\gamma^{N-1}, \qquad V_{\text{step}} = \frac{1 + \gamma V_{\text{fall}}}{1 - \gamma}"/>
                    <Terms items={[
                        ["N", "막대가 넘어지거나 카트가 트랙을 벗어날 때까지의 스텝 수"],
                        ["V_{\\text{step}}", "매 스텝 1을 줄 때의 value"],
                        ["V_{\\text{fall}}", "넘어질 때만 -1을 줄 때의 value"],
                        ["\\gamma", "discount factor. 1보다 작다"],
                    ]}/>
                    <p>
                        마지막 식은 <InlineMath math="V_{\text{fall}}"/>에 대한 증가함수이고 선형이라 기댓값에서도 성립한다. 따라서 두 보상은
                        모든 정책의 순위를 똑같이 매긴다. 다른 것은 신경망이 배워야 하는 값이다. 절대 넘어지지 않는 정책의 value는 첫 번째
                        보상에서 <InlineMath math="1/(1-\gamma) = 100"/>이고 두 번째 보상에서 0이다. 신경망의 출력은 0 근처에서
                        시작하므로, 첫 번째 보상을 쓰면 모든 출력을 100 가까이 끌어올려야 한다. 이 상수는 어느 행동이 나은지에 대해서는
                        아무것도 알려 주지 않는다. 게다가 가중치를 한 번 복사할 때 target의 최댓값은 <InlineMath math="\gamma"/>배에 1을
                        더한 만큼까지만 커질 수 있어서 오래 걸린다.
                    </p>
                    <p>
                        입력의 크기도 비슷한 이유로 맞춘다. 막대의 각도는 0.21 rad 안에서 움직이는데 속도는 3 정도까지 커진다. 그대로 넣으면
                        각도가 첫 layer의 출력을 거의 바꾸지 못한다. 엔진은 성분마다 상수를 곱해 크기를 1 근처로 맞춘다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No convergence guarantee.</strong> DQN combines function approximation, bootstrapping, and
                        off-policy data, the deadly triad. Replay and the target network help in practice, but a good policy can
                        still get worse again during training.</li>
                    <li><strong>Overestimates</strong>, because it keeps the maximum of Q-learning. In the demo no state is worth
                        more than 0, yet the mean predicted Q ends slightly above 0. Double DQN reduces this bias.</li>
                    <li><strong>Discrete actions only.</strong> The maximum enumerates the outputs. Continuous actions need DDPG or
                        SAC.</li>
                    <li><strong>Cost per update</strong>: one forward pass of the target network and one forward and backward pass
                        of the trained network over the minibatch. The buffer needs{" "}
                        <InlineMath math="O(|D| \cdot \dim s)"/> memory.</li>
                </ul>}
                ko={<ul>
                    <li><strong>수렴이 보장되지 않는다.</strong> DQN은 function approximation, bootstrap, off-policy 데이터를 함께
                        쓴다. 이른바 deadly triad다. Replay buffer와 target network가 실제로 도움이 되지만, 잘하던 정책이 학습 도중에
                        다시 나빠지는 일은 여전히 생긴다.</li>
                    <li><strong>Overestimation이 있다.</strong> Q-learning의 max를 그대로 쓰기 때문이다. 데모에서는 어떤 상태의 value도
                        0을 넘을 수 없는데, 예측한 Q의 평균은 0보다 약간 큰 값에서 끝난다. Double DQN이 이 bias를 줄인다.</li>
                    <li><strong>이산 행동에만 쓸 수 있다.</strong> 출력을 모두 비교해 최댓값을 구하기 때문이다. 연속 행동에는 DDPG나
                        SAC가 필요하다.</li>
                    <li><strong>갱신 한 번의 비용</strong>은 minibatch에 대한 target network의 forward pass 한 번과 학습하는 신경망의 forward pass,
                        backward pass 한 번이다. Buffer에는 <InlineMath math="O(|D| \cdot \dim s)"/>의 메모리가 든다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Two sets of weights and one ring buffer. Acting and learning alternate in a single loop.
                </p>}
                ko={<p>
                    가중치 두 벌과 ring buffer 하나를 쓴다. 한 루프 안에서 행동과 학습을 번갈아 한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Explore with <InlineMath math="\varepsilon"/>-greedy. <InlineMath math="\varepsilon"/> starts at 1 and
                        decreases, since the first values mean nothing.</li>
                    <li>Store the transition. When the buffer is full, the oldest one is overwritten.</li>
                    <li>Draw at random, which breaks the correlation in time.</li>
                    <li>Build the target with the frozen weights. Test for true termination, not for the time limit.</li>
                    <li>Update only the output of the action that was taken. The other outputs get no gradient.</li>
                    <li>Copy the weights. If <InlineMath math="C"/> is too small, the loop between value and target returns. If it
                        is too large, learning uses outdated targets.</li>
                </ol>}
                ko={<ol>
                    <li><InlineMath math="\varepsilon"/>-greedy로 exploration을 한다. 처음의 value는 아무 의미가 없으므로{" "}
                        <InlineMath math="\varepsilon"/>은 1에서 시작해 줄어든다.</li>
                    <li>Transition을 저장한다. Buffer가 가득 차면 가장 오래된 것을 덮어쓴다.</li>
                    <li>무작위로 꺼낸다. 시간에 따른 상관이 끊어진다.</li>
                    <li>고정된 가중치로 target을 만든다. 시간 제한이 아니라 진짜 종료인지를 확인해야 한다.</li>
                    <li>실제로 한 행동의 출력만 고친다. 다른 출력에는 기울기가 가지 않는다.</li>
                    <li>가중치를 복사한다. <InlineMath math="C"/>가 너무 작으면 value와 target이 서로를 밀어 올리는 고리가 다시 생기고,
                        너무 크면 낡은 target을 좇게 된다.</li>
                </ol>}
            />

            <Proof title={t("A two-state example of divergence without a target network", "target network 없이 발산하는 두 상태 예제")}>
                <T
                    en={<>
                        <p>
                            Take one weight <InlineMath math="w"/> and two states with values <InlineMath math="V(s) = w"/> and{" "}
                            <InlineMath math="V(s') = 2w"/> (Tsitsiklis &amp; Van Roy, 1997). The transition{" "}
                            <InlineMath math="s \to s'"/> gives reward 0, and we train on it repeatedly. The true values are 0. The
                            semi-gradient update is
                        </p>
                        <BlockMath math="w \leftarrow w + \alpha\,(\gamma \cdot 2w - w)\cdot 1 = \big(1 + \alpha(2\gamma - 1)\big)\,w"/>
                        <Terms items={[
                            ["w", "the single weight"],
                            ["\\alpha", "step size"],
                            ["\\gamma", "discount factor"],
                            ["2w", "value of the next state, which moves together with w"],
                        ]}/>
                        <p>
                            For <InlineMath math="\gamma > \tfrac12"/> the factor exceeds 1, so <InlineMath math="w"/> grows
                            exponentially from any nonzero start. With a frozen copy <InlineMath math="w^-"/> the inner regression
                            converges to <InlineMath math="w = 2\gamma w^-"/>. This is stable while it lasts, but each copy still
                            multiplies the weight by <InlineMath math="2\gamma"/>. The target network slows this divergence down
                            and does not remove its cause. Training also on transitions out of <InlineMath math="s'"/>, as an
                            on-policy agent would, removes it here. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            가중치 <InlineMath math="w"/> 하나로 두 상태의 value를 <InlineMath math="V(s) = w"/>,{" "}
                            <InlineMath math="V(s') = 2w"/>로 나타내자(Tsitsiklis &amp; Van Roy, 1997). Transition{" "}
                            <InlineMath math="s \to s'"/>의 보상은 0이고, 이 transition만 되풀이해 학습한다. 참값은 0이다. Semi-gradient 갱신은
                            다음과 같다.
                        </p>
                        <BlockMath math="w \leftarrow w + \alpha\,(\gamma \cdot 2w - w)\cdot 1 = \big(1 + \alpha(2\gamma - 1)\big)\,w"/>
                        <Terms items={[
                            ["w", "하나뿐인 가중치"],
                            ["\\alpha", "step size"],
                            ["\\gamma", "discount factor"],
                            ["2w", "다음 상태의 value. w와 함께 움직인다"],
                        ]}/>
                        <p>
                            <InlineMath math="\gamma > \tfrac12"/>이면 곱하는 수가 1보다 크다. 0이 아닌 어떤 값에서 시작해도{" "}
                            <InlineMath math="w"/>는 지수적으로 커진다. 사본 <InlineMath math="w^-"/>를 고정하면 안쪽 회귀는{" "}
                            <InlineMath math="w = 2\gamma w^-"/>로 수렴한다. 고정한 동안에는 안정적이지만, 복사할 때마다 가중치에{" "}
                            <InlineMath math="2\gamma"/>가 곱해지는 것은 그대로다. Target network는 이 발산을 늦출 뿐 원인을 없애지는
                            못한다. 이 예제에서는 on-policy agent처럼 <InlineMath math="s'"/>에서 나가는 transition도 함께 학습하면 발산하지
                            않는다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The cart replays the latest episode at real speed, and a perfect episode lasts 200 steps. With the default
                        settings the average return over the last eighth of the run was about 200 for all ten seeds we tried.
                    </p>
                    <ul>
                        <li>Turn <code>use_target</code> off. The predicted Q diverged and the policy fell within about 10 steps, on
                            four out of four seeds.</li>
                        <li>Set <code>reward</code> to <code>step</code>. The return rises and then wanders without settling at 200,
                            also on four out of four seeds.</li>
                        <li>Turn <code>use_replay</code> off. On this small task the run still reaches 200. The 64 latest
                            transitions cover enough of a four-dimensional state, so cart-pole does not show why Atari needed the
                            buffer.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        카트는 가장 최근 episode를 실제 속도로 다시 보여 준다. 200스텝을 버티면 만점이다. 기본 설정에서 seed 10개를 돌려
                        보니 마지막 1/8 구간의 평균 return이 모두 200 정도였다.
                    </p>
                    <ul>
                        <li><code>use_target</code>을 끈다. Seed 4개 모두 예측한 Q가 발산하고, 정책은 10스텝 정도 만에 넘어졌다.</li>
                        <li><code>reward</code>를 <code>step</code>으로 바꾼다. Return이 오르다가 200에 자리 잡지 못하고 오르내린다.
                            이것도 seed 4개에서 모두 같았다.</li>
                        <li><code>use_replay</code>를 끈다. 이 작은 과제에서는 그래도 200에 도달한다. 최근 transition 64개만으로도 4차원 상태를
                            충분히 덮기 때문으로 보인다. Atari에서 replay buffer가 왜 필요했는지는 cart-pole로 확인할 수 없다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="dqn"
                label={t("DQN on cart-pole", "cart-pole을 배우는 DQN")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "use_replay", values: [true, false]},
                    {name: "use_target", values: [true, false]},
                    {name: "reward", values: ["fall", "step"]},
                    {name: "lr", values: [0.0003, 0.001, 0.003]},
                    {name: "target_every", values: [50, 250, 1000]},
                ]}
                charts={[
                    {
                        title: {en: "Return per episode", ko: "episode별 return"}, smooth: 10, yRange: [0, 210],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Mean predicted Q", ko: "예측한 Q의 평균"},
                        series: [
                            {metric: "mean_q", label: {en: "mean Q", ko: "Q 평균"}},
                            {metric: "no_failure_value", label: {en: "value of never falling", ko: "넘어지지 않을 때의 value"}, dashed: true},
                        ],
                    },
                ]}
                scene={({frame}) => <CartPoleScene poses={frame.arrays.poses}/>}
            />

            <h2>Implementation</h2>
            <Source section="value_based" slug="dqn" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    V. Mnih et al.,{" "}
                    <a href="https://arxiv.org/abs/1312.5602" target="_blank" rel="noopener noreferrer">
                        <em>Playing Atari with Deep Reinforcement Learning</em></a>, 2013.
                </li>
                <li>
                    V. Mnih et al.,{" "}
                    <a href="https://doi.org/10.1038/nature14236" target="_blank" rel="noopener noreferrer">
                        <em>Human-level control through deep reinforcement learning</em></a>, Nature 518, 2015.
                </li>
                <li>
                    J. N. Tsitsiklis, B. Van Roy,{" "}
                    <a href="https://doi.org/10.1109/9.580874" target="_blank" rel="noopener noreferrer">
                        <em>An Analysis of Temporal-Difference Learning with Function Approximation</em></a>,
                    IEEE Transactions on Automatic Control 42(5), 1997.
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

export default DqnPage
