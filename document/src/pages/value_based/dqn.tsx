import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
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

            <h2>{t("The Deadly Triad", "Deadly triad")}</h2>
            <T
                en={<>
                    <p>
                        The convergence proof of tabular Q-learning needs a contraction and an independent entry for every pair.
                        With shared weights the second condition fails. Sutton &amp; Barto call the combination of three
                        ingredients the <strong>deadly triad</strong>: function approximation, bootstrapping, and off-policy
                        training. Each pair of them can be made to work. All three together can diverge, even in the smallest
                        example.
                    </p>
                    <p>
                        Take one weight <InlineMath math="w"/> and two states with the values <InlineMath math="V(s) = w"/> and{" "}
                        <InlineMath math="V(s') = 2w"/> (Tsitsiklis &amp; Van Roy, 1997). The transition{" "}
                        <InlineMath math="s \to s'"/> gives reward 0, and it is the only one used for training. All true values
                        are 0, and <InlineMath math="w = 0"/> represents them exactly. The semi-gradient update is
                    </p>
                </>}
                ko={<>
                    <p>
                        Tabular Q-learning의 수렴 증명에는 contraction과 쌍마다 독립된 값이 필요하다. 가중치를 공유하면 두 번째 조건이 깨진다. Sutton &amp; Barto는
                        function approximation, bootstrap, off-policy 학습의 조합을 <strong>deadly triad</strong>라고 부른다. 이 가운데 둘만 쓰면
                        안정적으로 만들 수 있다. 셋을 함께 쓰면 가장 작은 예제에서도 발산할 수 있다.
                    </p>
                    <p>
                        가중치 <InlineMath math="w"/> 하나로 두 상태의 value를 <InlineMath math="V(s) = w"/>,{" "}
                        <InlineMath math="V(s') = 2w"/>로 나타내자(Tsitsiklis &amp; Van Roy, 1997). Transition{" "}
                        <InlineMath math="s \to s'"/>의 보상은 0이고, 학습에는 이 transition만 쓴다. 참값은 모두 0이고 <InlineMath math="w = 0"/>이면
                        정확히 나타낼 수 있다. Semi-gradient 갱신은 다음과 같다.
                    </p>
                </>}
            />
            <BlockMath math="w \leftarrow w + \alpha\,(\gamma \cdot 2w - w)\cdot 1 = \big(1 + \alpha(2\gamma - 1)\big)\,w"/>
            <Terms items={[
                ["w", t("the single weight", "하나뿐인 가중치")],
                ["\\alpha", "step size"],
                ["\\gamma", "discount factor"],
                ["2w", t("value of the next state, which moves together with w", "다음 상태의 value. w와 함께 움직인다")],
                ["1", t("derivative of V(s) = w with respect to w", "V(s) = w를 w로 미분한 값")],
            ]}/>
            <T
                en={<p>
                    With <InlineMath math="\gamma = 0.9"/>, <InlineMath math="\alpha = 0.1"/> and{" "}
                    <InlineMath math="w = 1"/>, the first target is <InlineMath math="0.9 \cdot 2 = 1.8"/>, the error is{" "}
                    <InlineMath math="1.8 - 1 = 0.8"/>, and the new weight is 1.08. The target rises to{" "}
                    <InlineMath math="0.9 \cdot 2.16 = 1.944"/>, more than the value it pulled up, and the weight becomes
                    1.1664. After 100 updates it is about 2,200. For <InlineMath math="\gamma > \tfrac12"/> no positive step
                    size prevents this. Removing any one of the three ingredients does:
                </p>}
                ko={<p>
                    <InlineMath math="\gamma = 0.9"/>, <InlineMath math="\alpha = 0.1"/>, <InlineMath math="w = 1"/>이면 첫
                    target은 <InlineMath math="0.9 \cdot 2 = 1.8"/>이고, 오차는 <InlineMath math="1.8 - 1 = 0.8"/>이며, 새 가중치는
                    1.08이다. 그러면 target은 <InlineMath math="0.9 \cdot 2.16 = 1.944"/>로 올라간다. Value가 오른 것보다 target이 더 많이 오른
                    것이다. 가중치는 다시 1.1664가 되고, 100번 갱신한 뒤에는 약 2,200이다. <InlineMath math="\gamma > \tfrac12"/>이면 step size를 아무리
                    줄여도 막을 수 없다. 세 요소 가운데 하나를 빼면 발산하지 않는다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Removed", "뺀 요소")}</th><th>{t("Update", "갱신")}</th><th>{t("Result", "결과")}</th></tr></thead>
                    <tbody>
                    <tr><td>{t("Nothing", "없음")}</td><td><InlineMath math="w \leftarrow 1.08\, w"/></td><td>{t("Diverges", "발산")}</td></tr>
                    <tr>
                        <td>{t("Function approximation: one entry per state", "Function approximation. 상태마다 값을 따로 둔다")}</td>
                        <td><InlineMath math="V(s) \leftarrow V(s) + 0.1\,(0.9\, V(s') - V(s))"/></td>
                        <td><T en={<><InlineMath math="V(s')"/> stays fixed, and <InlineMath math="V(s)"/> converges to <InlineMath math="0.9\, V(s')"/></>} ko={<><InlineMath math="V(s')"/>은 그대로이고 <InlineMath math="V(s)"/>는 <InlineMath math="0.9\, V(s')"/>로 수렴</>}/></td>
                    </tr>
                    <tr>
                        <td>{t("Bootstrapping: the target is the observed return 0", "Bootstrap. 관측한 return 0을 target으로 쓴다")}</td>
                        <td><InlineMath math="w \leftarrow 0.9\, w"/></td>
                        <td>{t("Converges to 0", "0으로 수렴")}</td>
                    </tr>
                    <tr>
                        <td><T en={<>Off-policy data: <InlineMath math="s' \to"/> end is trained on as often as <InlineMath math="s \to s'"/></>} ko={<>Off-policy 데이터. <InlineMath math="s' \to"/> 종료도 <InlineMath math="s \to s'"/>만큼 학습한다</>}/></td>
                        <td><InlineMath math="w \leftarrow \big(1 + 0.1\,(2 \cdot 0.9 - 5)\big) w = 0.68\, w"/></td>
                        <td>{t("Converges to 0", "0으로 수렴")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    In the last row the additional update is <InlineMath math="\alpha\,(0 - 2w) \cdot 2 = -4\alpha w"/>,
                    since the derivative of <InlineMath math="V(s') = 2w"/> is 2. It outweighs the growth for every{" "}
                    <InlineMath math="\alpha < 2/(5 - 2\gamma) = 0.625"/>. DQN cannot give up any of the three. It needs a
                    network for its inputs, it bootstraps to learn from single transitions, and it learns the greedy policy
                    from exploratory and old data. Van Hasselt et al. (2018) study empirically how these ingredients
                    interact in DQN. The next section describes the two measures of DQN and what they can and cannot do
                    about the triad.
                </p>}
                ko={<p>
                    마지막 줄에서 더해지는 갱신은 <InlineMath math="\alpha\,(0 - 2w) \cdot 2 = -4\alpha w"/>다.{" "}
                    <InlineMath math="V(s') = 2w"/>를 미분하면 2이기 때문이다. <InlineMath math="\alpha < 2/(5 - 2\gamma) = 0.625"/>이면
                    이 감소가 증가보다 크다. DQN은 셋 가운데 어느 것도 버릴 수 없다. 입력 때문에 신경망이 필요하고, transition 하나하나에서 배우려고 bootstrap을 하며,
                    exploration이 섞인 예전 데이터로 greedy 정책을 배운다. Van Hasselt et al.(2018)은 DQN에서 이 요소들이 서로 어떤 영향을 주는지 실험으로 조사했다.
                    다음 절에서는 DQN의 두 장치가 이 문제에 대해 무엇을 할 수 있고 무엇을 할 수 없는지 설명한다.
                </p>}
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
            <h3>{t("How much correlation costs", "상관이 있는 sample의 정보량")}</h3>
            <T
                en={<p>
                    The value of random draws can be quantified. Let the gradients in a minibatch of <InlineMath math="n"/>{" "}
                    transitions have variance <InlineMath math="\sigma^2"/> and let the correlation of two of them that are{" "}
                    <InlineMath math="k"/> steps apart be <InlineMath math="\rho^k"/>. The variance of their mean is
                </p>}
                ko={<p>
                    무작위로 뽑는 효과는 수치로 나타낼 수 있다. Transition <InlineMath math="n"/>개로 된 minibatch에서 각 기울기의 분산이{" "}
                    <InlineMath math="\sigma^2"/>이고, <InlineMath math="k"/>스텝 떨어진 두 기울기의 상관이 <InlineMath math="\rho^k"/>라고
                    하자. 평균의 분산은 다음과 같다.
                </p>}
            />
            <BlockMath math="\operatorname{Var}\Big[\frac1n \sum_{i=1}^{n} g_i\Big] = \frac{\sigma^2}{n} \Big[ 1 + 2 \sum_{k=1}^{n-1} \Big(1 - \frac{k}{n}\Big) \rho^k \Big]"/>
            <Terms items={[
                ["g_i", t("gradient of the i-th transition, taken as a number", "i번째 transition의 기울기. 수 하나로 생각한다")],
                ["n", t("size of the minibatch", "minibatch의 크기")],
                ["\\sigma^2", t("variance of a single gradient", "기울기 하나의 분산")],
                ["\\rho", t("correlation of neighbouring transitions", "이웃한 transition 사이의 상관")],
            ]}/>
            <T
                en={<p>
                    The formula collects the <InlineMath math="n"/> variances and, for every distance{" "}
                    <InlineMath math="k"/>, the <InlineMath math="n - k"/> pairs of covariances. For{" "}
                    <InlineMath math="n = 64"/> independent draws the variance is <InlineMath math="\sigma^2/64"/>. With{" "}
                    <InlineMath math="\rho = 0.9"/> it is <InlineMath math="\sigma^2/4.0"/>, and with{" "}
                    <InlineMath math="\rho = 0.98"/> it is <InlineMath math="\sigma^2/1.5"/>. Sixty-four consecutive
                    transitions then carry about as much information as one or two independent ones. Lin (1992) introduced
                    experience replay for this kind of reuse, long before deep networks.
                </p>}
                ko={<p>
                    식은 분산 <InlineMath math="n"/>개와, 거리 <InlineMath math="k"/>마다 <InlineMath math="n - k"/>쌍의 공분산을 더한 것이다.
                    독립으로 뽑은 <InlineMath math="n = 64"/>개라면 분산은 <InlineMath math="\sigma^2/64"/>다.{" "}
                    <InlineMath math="\rho = 0.9"/>이면 <InlineMath math="\sigma^2/4.0"/>, <InlineMath math="\rho = 0.98"/>이면{" "}
                    <InlineMath math="\sigma^2/1.5"/>가 된다. 연속한 transition 64개에 담긴 정보가 독립인 transition 한두 개와 비슷하다는 뜻이다.
                    Lin(1992)은 deep network가 나오기 훨씬 전에 이런 재사용을 위해 experience replay를 도입했다.
                </p>}
            />
            <h3>{t("What the target network computes", "Target network가 계산하는 것")}</h3>
            <T
                en={<p>
                    Between two copies the target <InlineMath math="y"/> is a fixed function of the data. If the inner
                    regression is run to the end, the new weights satisfy{" "}
                    <InlineMath math="Q_{k+1} \approx \mathcal{T} Q_k"/>, where <InlineMath math="\mathcal{T}"/> is the
                    Bellman optimality operator. This scheme is fitted Q iteration, which Riedmiller (2005) used with neural
                    networks on a fixed data set. Its error can be bounded if the regression is accurate for all pairs:
                </p>}
                ko={<p>
                    가중치를 복사하고 다음에 다시 복사할 때까지 target <InlineMath math="y"/>는 데이터의 고정된 함수다. 안쪽 회귀를 끝까지 풀면 새 가중치는{" "}
                    <InlineMath math="Q_{k+1} \approx \mathcal{T} Q_k"/>를 만족한다. <InlineMath math="\mathcal{T}"/>는 Bellman
                    optimality operator다. 이 방식이 fitted Q iteration이고, Riedmiller(2005)는 고정된 데이터에 신경망을 써서 이 방법을 적용했다. 회귀가 모든
                    쌍에서 정확하다면 오차의 상한을 구할 수 있다.
                </p>}
            />
            <BlockMath math="\lVert Q_{k+1} - \mathcal{T} Q_k \rVert_\infty \le \epsilon \;\; \text{for all } k \quad \Longrightarrow \quad \lVert Q_k - q_* \rVert_\infty \le \gamma^k \lVert Q_0 - q_* \rVert_\infty + \frac{\epsilon}{1 - \gamma}"/>
            <Terms items={[
                ["Q_k", t("network after the k-th copy", "k번째 복사 뒤의 신경망")],
                ["\\mathcal{T}", t("Bellman optimality operator, a contraction with factor γ", "Bellman optimality operator. 비율이 γ인 contraction이다")],
                ["\\epsilon", <T en={<><strong>new term</strong>: largest error of one regression</>} ko={<><strong>새로 추가된 항</strong>. 회귀 한 번의 최대 오차</>}/>],
                ["q_*", t("optimal action values", "optimal action value")],
                ["\\gamma", "discount factor"],
            ]}/>
            <T
                en={<>
                    <p>
                        The proof is one line, repeated:{" "}
                        <InlineMath math="\lVert Q_{k+1} - q_* \rVert \le \lVert Q_{k+1} - \mathcal{T}Q_k \rVert + \lVert \mathcal{T} Q_k - \mathcal{T} q_* \rVert \le \epsilon + \gamma \lVert Q_k - q_* \rVert"/>,
                        and the geometric series of the <InlineMath math="\epsilon"/> sums to at most{" "}
                        <InlineMath math="\epsilon/(1-\gamma)"/>.
                    </p>
                    <p>
                        The first term shows why copies must not be too rare. With <InlineMath math="\gamma = 0.99"/>, the start
                        is forgotten to 5% only after about 300 copies. The default run of the demo performs 295. The second
                        term shows the limit of the method. In the two-state example the inner regression converges to{" "}
                        <InlineMath math="w = 2\gamma w^-"/>, the best fit to the target at <InlineMath math="s"/>. At{" "}
                        <InlineMath math="s'"/>, where <InlineMath math="\mathcal{T} V = 0"/>, it is wrong by{" "}
                        <InlineMath math="4\gamma w^-"/>. The error <InlineMath math="\epsilon"/> is not bounded but grows with
                        the weight, and each copy multiplies <InlineMath math="w"/> by <InlineMath math="2\gamma = 1.8"/>. The
                        target network therefore turns a feedback at every update into one per copy. It does not remove the
                        cause of the divergence, which is the absence of training data at <InlineMath math="s'"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        증명은 한 줄을 되풀이하면 된다.{" "}
                        <InlineMath math="\lVert Q_{k+1} - q_* \rVert \le \lVert Q_{k+1} - \mathcal{T}Q_k \rVert + \lVert \mathcal{T} Q_k - \mathcal{T} q_* \rVert \le \epsilon + \gamma \lVert Q_k - q_* \rVert"/>이고,{" "}
                        <InlineMath math="\epsilon"/>의 등비급수는 <InlineMath math="\epsilon/(1-\gamma)"/>을 넘지 않는다.
                    </p>
                    <p>
                        첫째 항은 복사를 너무 드물게 하면 안 되는 이유를 보여 준다. <InlineMath math="\gamma = 0.99"/>에서 시작값의 영향이 5%로 줄려면 약 300번을 복사해야
                        한다. 데모의 기본 설정에서는 295번 복사한다. 둘째 항은 이 방법의 한계를 보여 준다. 두 상태 예제에서 안쪽 회귀는 <InlineMath math="s"/>의 target에 맞춘{" "}
                        <InlineMath math="w = 2\gamma w^-"/>로 수렴한다. <InlineMath math="\mathcal{T} V = 0"/>인{" "}
                        <InlineMath math="s'"/>에서는 <InlineMath math="4\gamma w^-"/>만큼 틀린다. 오차 <InlineMath math="\epsilon"/>이 유계가
                        아니라 가중치와 함께 커지고, 복사할 때마다 <InlineMath math="w"/>에 <InlineMath math="2\gamma = 1.8"/>이 곱해진다. 즉 target
                        network는 갱신마다 일어나던 되먹임을 복사할 때마다 한 번으로 줄인다. 발산의 원인은 <InlineMath math="s'"/>에 학습 데이터가 없다는 것이고, 이 원인은 그대로
                        남는다.
                    </p>
                </>}
            />

            <h2>{t("The Huber Loss on a Minibatch", "Minibatch로 계산하는 Huber 손실")}</h2>
            <T
                en={<p>
                    The squared error has a gradient proportional to the error, so one wrong target can move all weights
                    far. The loss of Huber (1964) grows only linearly for large errors:
                </p>}
                ko={<p>
                    제곱 오차의 기울기는 오차에 비례하므로 잘못된 target 하나가 모든 가중치를 크게 바꿀 수 있다. Huber(1964)의 손실은 오차가 크면 일차식으로만 커진다.
                </p>}
            />
            <BlockMath math="\ell(\delta) = \begin{cases} \tfrac12 \delta^2 & |\delta| \le 1 \\ |\delta| - \tfrac12 & |\delta| > 1 \end{cases} \qquad \ell'(\delta) = \begin{cases} \delta & |\delta| \le 1 \\ \operatorname{sign}(\delta) & |\delta| > 1 \end{cases}"/>
            <Terms items={[
                ["\\delta", <T en={<>error <InlineMath math="Q(s, a; \theta) - y"/></>} ko={<>오차 <InlineMath math="Q(s, a; \theta) - y"/></>}/>],
                ["\\ell", <T en={<>Huber loss; both pieces meet at <InlineMath math="|\delta| = 1"/> with value 1/2 and slope 1</>} ko={<>Huber 손실. <InlineMath math="|\delta| = 1"/>에서 두 식의 값은 1/2, 기울기는 1로 같다</>}/>],
                ["\\ell'", t("its derivative, which equals δ clipped to [−1, 1]", "손실의 도함수. δ를 [−1, 1]로 자른 값과 같다")],
            ]}/>
            <T
                en={<p>
                    The derivative is the error clipped to <InlineMath math="[-1, 1]"/>. This is how the Nature paper
                    describes it, as clipping of the error term. By the chain rule, a transition contributes{" "}
                    <InlineMath math="\ell'(\delta)\, \nabla_\theta Q(s, a; \theta)"/> to the gradient. Three transitions
                    with <InlineMath math="\gamma = 0.9"/> show the cases:
                </p>}
                ko={<p>
                    도함수는 오차를 <InlineMath math="[-1, 1]"/>로 자른 값이다. Nature 논문은 이것을 오차 항의 clipping으로 설명한다. Chain rule에 따라
                    transition 하나는 기울기에 <InlineMath math="\ell'(\delta)\, \nabla_\theta Q(s, a; \theta)"/>를 더한다.{" "}
                    <InlineMath math="\gamma = 0.9"/>일 때 transition 세 개로 각 경우를 계산하면 다음과 같다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>Transition</th><th><InlineMath math="Q(s,a;\theta)"/></th><th><InlineMath math="r"/></th><th><InlineMath math="\max_{a'} Q(s',a';\theta^-)"/></th><th><InlineMath math="y"/></th><th><InlineMath math="\delta"/></th><th><InlineMath math="\ell"/></th><th><InlineMath math="\ell'"/></th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("Ordinary step", "보통 스텝")}</td>
                        <td>1.0</td>
                        <td>1</td>
                        <td>1.5</td>
                        <td><InlineMath math="1 + 0.9 \cdot 1.5 = 2.35"/></td>
                        <td>−1.35</td>
                        <td>0.85</td>
                        <td>−1</td>
                    </tr>
                    <tr>
                        <td><T en={<>True end, <InlineMath math="d = 1"/></>} ko={<>진짜 종료, <InlineMath math="d = 1"/></>}/></td>
                        <td>2.0</td>
                        <td>−1</td>
                        <td>{t("not used", "쓰지 않음")}</td>
                        <td>−1</td>
                        <td>3.0</td>
                        <td>2.5</td>
                        <td>1</td>
                    </tr>
                    <tr>
                        <td><T en={<>Time limit, <InlineMath math="d = 0"/></>} ko={<>시간 제한, <InlineMath math="d = 0"/></>}/></td>
                        <td>0.5</td>
                        <td>1</td>
                        <td>3.0</td>
                        <td><InlineMath math="1 + 0.9 \cdot 3 = 3.7"/></td>
                        <td>−3.2</td>
                        <td>2.7</td>
                        <td>−1</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    With the squared loss the three factors would be −1.35, 3 and −3.2. If the time limit in the last row
                    were treated as an end, the target would be 1 instead of 3.7. The network would learn that a state is
                    bad because the clock ran out, which it cannot see in the state.
                </p>}
                ko={<p>
                    제곱 손실이라면 세 계수는 −1.35, 3, −3.2가 된다. 마지막 줄의 시간 제한을 종료로 처리하면 target은 3.7이 아니라 1이 된다. 그러면 신경망은 시간이 다 됐다는 이유로
                    그 상태를 나쁘게 평가하게 된다. 남은 시간은 상태에 들어 있지 않으므로 구별할 방법도 없다.
                </p>}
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
            <h3>{t("Atari preprocessing", "Atari의 전처리")}</h3>
            <T
                en={<p>
                    Images need more preparation. The Nature paper takes the maximum of each pixel over two consecutive
                    frames, because some objects are drawn only in every second one, then keeps the luminance and scales the
                    image to <InlineMath math="84 \times 84"/>. The last four of these frames are stacked. A single image
                    shows where a ball is but not where it is going, so one frame alone is not a Markov state. An action is
                    repeated for four frames, which makes the horizon in decisions four times shorter. Rewards are clipped
                    to <InlineMath math="[-1, 1]"/> so that one step size fits all games. This changes the problem: after
                    clipping, a reward of 100 and a reward of 1 are the same to the agent. The rescaling used for cart-pole
                    above does not have this defect, since it preserves the ranking of policies.
                </p>}
                ko={<p>
                    화면을 입력으로 쓰면 준비가 더 필요하다. Nature 논문은 연속한 두 프레임에서 픽셀마다 큰 값을 고른다. 한 프레임 걸러 한 번씩만 그려지는 물체가 있기 때문이다. 그다음 밝기만
                    남기고 크기를 <InlineMath math="84 \times 84"/>로 줄여, 최근 네 장을 겹쳐 입력으로 쓴다. 화면 한 장으로는 공의 위치만 알고 방향은 알 수 없으므로 한
                    장만으로는 Markov 상태가 되지 않는다. 행동 하나는 네 프레임 동안 반복하고, 그만큼 결정해야 하는 횟수가 4분의 1로 줄어든다. 보상은 모든 게임에 같은 step size를 쓸 수
                    있도록 <InlineMath math="[-1, 1]"/>로 자른다. 이렇게 하면 문제 자체가 달라진다. 보상 100과 보상 1을 agent가 구별하지 못하기 때문이다. 위에서
                    cart-pole의 보상을 바꾼 방법에는 이런 결함이 없다. 정책의 순위가 보존되기 때문이다.
                </p>}
            />

            <h2>{t("Evaluating a Trained Agent", "학습한 agent의 평가")}</h2>
            <T
                en={<>
                    <p>
                        The return during training is measured with exploration, for a policy that changes, and it varies
                        strongly between seeds. A reported number is meaningful only with its protocol. In the Nature paper each
                        trained agent played 30 times for up to five minutes, with <InlineMath math="\varepsilon = 0.05"/> and
                        different random initial conditions. Machado et al. (2018) examine the evaluation of Atari agents. They
                        recommend repeating the previous action with probability 0.25, so that memorized action sequences fail,
                        and reporting the average return of the last episodes during training instead of the best evaluation.
                    </p>
                    <p>
                        Variation between seeds needs a statistical treatment. Agarwal et al. (2021) show that conclusions drawn
                        from the mean or median of a few runs can reverse with other seeds. They recommend interval estimates
                        and the interquartile mean, the average of the middle half of all runs. For example, with the returns
                        12, 180, 190, 195, 198, 199, 200 and 200 the mean is 171.8 and the median 196.5. The interquartile mean
                        drops the two lowest and the two highest runs and gives{" "}
                        <InlineMath math="(190 + 195 + 198 + 199)/4 = 195.5"/>. The failed run lowers the mean by more than 20,
                        and it does not appear in the other two numbers, so the individual runs should be shown as well.
                    </p>
                </>}
                ko={<>
                    <p>
                        학습 도중의 return은 exploration이 섞인 채로, 계속 바뀌는 정책에 대해 잰 값이고 seed에 따라 크게 다르다. 따라서 측정 방법을 함께 밝혀야 숫자가 의미를 갖는다.
                        Nature 논문에서는 학습한 agent마다 <InlineMath math="\varepsilon = 0.05"/>로, 서로 다른 무작위 초기 조건에서 최대 5분씩 30번 게임을 했다.
                        Machado et al.(2018)은 Atari agent의 평가 방법을 검토했다. 이들은 외워 둔 행동열이 통하지 않도록 0.25의 확률로 직전 행동을 반복하게 하고, 가장 좋았던
                        평가 대신 학습 도중 마지막 episode들의 평균 return을 보고하도록 권한다.
                    </p>
                    <p>
                        Seed에 따른 차이는 통계적으로 다뤄야 한다. Agarwal et al.(2021)은 몇 번 안 되는 실행의 평균이나 중앙값으로 내린 결론이 seed를 바꾸면 뒤집힐 수 있음을 보였다.
                        이들은 구간 추정과 interquartile mean을 권한다. Interquartile mean은 전체 실행 가운데 중간 절반의 평균이다. 예를 들어 return이 12, 180,
                        190, 195, 198, 199, 200, 200이면 평균은 171.8이고 중앙값은 196.5다. Interquartile mean은 가장 낮은 둘과 가장 높은 둘을 빼고{" "}
                        <InlineMath math="(190 + 195 + 198 + 199)/4 = 195.5"/>가 된다. 실패한 실행 하나가 평균을 20 넘게 낮추지만 나머지 두 값에는 드러나지
                        않는다. 그러므로 개별 실행의 결과도 함께 보여 주는 것이 좋다.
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
                <li>
                    L.-J. Lin,{" "}
                    <a href="https://doi.org/10.1007/BF00992699" target="_blank" rel="noopener noreferrer">
                        <em>Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching</em></a>, Machine Learning 8, 1992.
                </li>
                <li>
                    M. Riedmiller,{" "}
                    <a href="https://doi.org/10.1007/11564096_32" target="_blank" rel="noopener noreferrer">
                        <em>Neural Fitted Q Iteration – First Experiences with a Data Efficient Neural Reinforcement Learning Method</em></a>, ECML 2005.
                </li>
                <li>
                    P. J. Huber,{" "}
                    <a href="https://doi.org/10.1214/aoms/1177703732" target="_blank" rel="noopener noreferrer">
                        <em>Robust Estimation of a Location Parameter</em></a>, Annals of Mathematical Statistics 35(1), 1964.
                </li>
                <li>
                    H. van Hasselt et al.,{" "}
                    <a href="https://arxiv.org/abs/1812.02648" target="_blank" rel="noopener noreferrer">
                        <em>Deep Reinforcement Learning and the Deadly Triad</em></a>, 2018.
                </li>
                <li>
                    M. C. Machado et al.,{" "}
                    <a href="https://arxiv.org/abs/1709.06009" target="_blank" rel="noopener noreferrer">
                        <em>Revisiting the Arcade Learning Environment: Evaluation Protocols and Open Problems for General Agents</em></a>, Journal of Artificial Intelligence Research 61, 2018.
                </li>
                <li>
                    R. Agarwal et al.,{" "}
                    <a href="https://arxiv.org/abs/2108.13264" target="_blank" rel="noopener noreferrer">
                        <em>Deep Reinforcement Learning at the Edge of the Statistical Precipice</em></a>, NeurIPS 2021.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Section 11.3.
                </li>
            </ul>
        </>
    )
}

export default DqnPage
