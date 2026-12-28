import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {RobotGridScene} from "../../components/lab/scenes";
import python from "../../../../python/rl/tabular/q_learning.py?raw";
import typescript from "../../libs/rl/algorithms/tabular/q_learning.ts?raw";

const PSEUDOCODE = `Q[s, a] = 0 for every state and action
for each episode:
    s = start
    while s is not terminal:
        a = random action with probability epsilon, else argmax Q[s]   # 1
        s', r = environment(s, a)                                      # 2
        best = 0 if s' is terminal else max Q[s']                      # 3
        Q[s, a] += alpha * (r + gamma * best - Q[s, a])                # 4
        s = s'`

const QLearningPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Sarsa learns the value of the policy it is following, including the random moves that policy makes to
                    explore. That is correct, but usually not what we want: we explore in order to find the best policy, not to
                    evaluate a policy that sometimes acts at random. Q-learning (Watkins, 1989) changes one term of the update and learns the
                    value of the <strong>optimal</strong> policy while behaving in any way that keeps trying every action.
                </p>}
                ko={<p>
                    Sarsa는 지금 따르는 정책의 value를 배운다. Exploration으로 섞는 무작위 행동까지 그 value에 들어간다. 틀린 답은 아니지만
                    보통 우리가 원하는 답도 아니다. Exploration은 가장 좋은 정책을 찾으려고 하는 것이지, 가끔 무작위로 행동하는 정책을 평가하려고
                    하는 것이 아니다. Q-learning(Watkins, 1989)은 갱신식의 항 하나를 바꿔서, 행동은 자유롭게 하면서도{" "}
                    <strong>optimal</strong> policy의 value를 배운다.
                </p>}
            />

            <h2>{t("Learning the Optimal Value Directly", "Optimal Value를 직접 배우기")}</h2>
            <T
                en={<>
                    <p>
                        The optimal action value satisfies the Bellman optimality equation. It says that the value of an action
                        is the reward plus the value of acting optimally from the next state on:
                    </p>
                    <BlockMath math="q_*(s, a) = \mathbb{E}\big[R + \gamma \max_{a'} q_*(S', a') \,\big|\, s, a\big]"/>
                    <Terms items={[
                        ["q_*(s, a)", "expected return of taking a in s and acting optimally afterwards"],
                        ["R, S'", "reward and next state drawn from the environment"],
                        ["\\gamma", "discount factor in [0, 1]"],
                        ["\\max_{a'}", "the best action in the next state, whatever the agent actually does there"],
                    ]}/>
                    <p>
                        We cannot compute the expectation without a model, but every step of experience gives one sample of the
                        quantity inside it. Moving the table a little toward each sample is stochastic approximation, the same
                        idea as TD learning:
                    </p>
                    <BlockMath math="Q(s, a) \leftarrow Q(s, a) + \alpha\big[\,r + \gamma \max_{a'} Q(s', a') - Q(s, a)\,\big]"/>
                    <Terms items={[
                        ["Q(s, a)", "table entry, the current estimate of the optimal value"],
                        ["\\alpha", "step size: how far one sample moves the estimate"],
                        ["r, s'", "the observed reward and next state"],
                        ["\\max_{a'} Q(s', a')", <><strong>new term</strong>: Sarsa uses <InlineMath math="Q(s', a')"/> with the action it really takes next</>],
                    ]}/>
                    <p>
                        The policy that chooses actions (the <em>behaviour policy</em>) no longer appears in the target. This
                        makes Q-learning <strong>off-policy</strong>. It can learn from random exploration, from old data, or by
                        watching another agent, and the replay buffer of DQN depends on exactly this property.
                    </p>
                </>}
                ko={<>
                    <p>
                        Optimal action value는 Bellman optimality equation을 만족한다. 어떤 행동의 value는 바로 받는 보상에, 다음 상태부터 최적으로
                        행동했을 때의 value를 더한 것이다.
                    </p>
                    <BlockMath math="q_*(s, a) = \mathbb{E}\big[R + \gamma \max_{a'} q_*(S', a') \,\big|\, s, a\big]"/>
                    <Terms items={[
                        ["q_*(s, a)", "s에서 a를 하고 그 뒤로 최적으로 행동할 때 기대되는 return"],
                        ["R, S'", "환경이 돌려주는 보상과 다음 상태"],
                        ["\\gamma", "discount factor. 0과 1 사이의 값"],
                        ["\\max_{a'}", "agent가 실제로 무엇을 하든 상관없이, 다음 상태에서 가장 좋은 행동"],
                    ]}/>
                    <p>
                        모델이 없으면 기댓값을 계산할 수 없다. 대신 한 스텝을 경험할 때마다 기댓값 안의 양이 하나씩 sample로 나온다.
                        표를 그 sample 쪽으로 조금씩 옮기면 된다. TD 학습과 같은 stochastic approximation이다.
                    </p>
                    <BlockMath math="Q(s, a) \leftarrow Q(s, a) + \alpha\big[\,r + \gamma \max_{a'} Q(s', a') - Q(s, a)\,\big]"/>
                    <Terms items={[
                        ["Q(s, a)", "표에 적힌 값. optimal value의 현재 추정"],
                        ["\\alpha", "step size. Sample 하나가 추정값을 얼마나 움직이는지 정한다"],
                        ["r, s'", "관측한 보상과 다음 상태"],
                        ["\\max_{a'} Q(s', a')", <><strong>새로 추가된 항</strong>. Sarsa는 여기에 실제로 할 다음 행동의 <InlineMath math="Q(s', a')"/>을 쓴다</>],
                    ]}/>
                    <p>
                        이제 target에는 행동을 고르는 정책(<em>behaviour policy</em>)이 나타나지 않는다. 그래서 Q-learning은{" "}
                        <strong>off-policy</strong>다. 무작위 exploration으로 얻은 경험, 오래된 데이터, 다른 agent의 경험에서도 배울 수 있다.
                        DQN의 replay buffer가 가능한 것도 이 성질 덕분이다.
                    </p>
                </>}
            />

            <h2>{t("Updates Computed by Hand", "손으로 계산한 갱신")}</h2>
            <T
                en={<p>
                    Two states A and B suffice to see what off-policy learning means. In A, "stay" keeps the agent in A and
                    "go" leads to B. In B, "back" leads to A and "exit" ends the episode with reward 1. All other rewards
                    are 0, <InlineMath math="\gamma = 0.9"/> and <InlineMath math="\alpha = 0.5"/>. The agent repeats a
                    wasteful episode: go, back, go, exit. It never evaluates this behaviour. The table lists the first two
                    episodes, starting from zeros.
                </p>}
                ko={<p>
                    Off-policy 학습이 무엇을 뜻하는지는 상태 A와 B 두 개로도 볼 수 있다. A에서 stay를 하면 A에 머물고 go를 하면 B로 간다. B에서 back을 하면 A로 돌아가고
                    exit를 하면 보상 1을 받고 episode가 끝난다. 다른 보상은 모두 0이고 <InlineMath math="\gamma = 0.9"/>,{" "}
                    <InlineMath math="\alpha = 0.5"/>다. Agent는 go, back, go, exit로 이어지는 낭비가 많은 episode를 되풀이한다. 갱신은 이 행동 방식을
                    평가하지 않는다. 표는 0에서 시작한 처음 두 episode다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>Episode</th><th>{t("Pair", "쌍")}</th><th><InlineMath math="\max_{a'} Q(s', a')"/></th><th>Target</th><th>{t("New entry", "새 값")}</th></tr></thead>
                    <tbody>
                    <tr><td>1</td><td>A, go</td><td>0</td><td>0</td><td>0</td></tr>
                    <tr><td>1</td><td>B, back</td><td>0</td><td>0</td><td>0</td></tr>
                    <tr><td>1</td><td>A, go</td><td>0</td><td>0</td><td>0</td></tr>
                    <tr><td>1</td><td>B, exit</td><td>0 (terminal)</td><td>1</td><td><InlineMath math="0 + 0.5\,(1 - 0) = 0.5"/></td></tr>
                    <tr><td>2</td><td>A, go</td><td>0.5</td><td>0.45</td><td><InlineMath math="0 + 0.5\,(0.45 - 0) = 0.225"/></td></tr>
                    <tr><td>2</td><td>B, back</td><td>0.225</td><td>0.2025</td><td><InlineMath math="0 + 0.5\,(0.2025 - 0) = 0.10125"/></td></tr>
                    <tr><td>2</td><td>A, go</td><td>0.5</td><td>0.45</td><td><InlineMath math="0.225 + 0.5\,(0.45 - 0.225) = 0.3375"/></td></tr>
                    <tr><td>2</td><td>B, exit</td><td>0 (terminal)</td><td>1</td><td><InlineMath math="0.5 + 0.5\,(1 - 0.5) = 0.75"/></td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    After "go" the agent took "back" once and "exit" once. The target of (A, go) uses the value of "exit"
                    both times. The limit follows from the optimality equation:{" "}
                    <InlineMath math="q_*(B, \text{exit}) = 1"/>,{" "}
                    <InlineMath math="q_*(A, \text{go}) = 0.9 \cdot 1 = 0.9"/>, and both{" "}
                    <InlineMath math="q_*(A, \text{stay})"/> and <InlineMath math="q_*(B, \text{back})"/> equal{" "}
                    <InlineMath math="0.9 \cdot 0.9 = 0.81"/>. The entry of (A, stay) remains 0, however, because this
                    behaviour never tries it. Off-policy learning is free in how it explores, but it must explore every
                    pair.
                </p>}
                ko={<p>
                    Go 다음에 agent는 back을 한 번, exit를 한 번 했다. 그런데 (A, go)의 target은 두 번 모두 exit의 값을 쓴다. 극한은 optimality
                    equation에서 나온다. <InlineMath math="q_*(B, \text{exit}) = 1"/>이고{" "}
                    <InlineMath math="q_*(A, \text{go}) = 0.9 \cdot 1 = 0.9"/>이며, <InlineMath math="q_*(A, \text{stay})"/>와{" "}
                    <InlineMath math="q_*(B, \text{back})"/>은 모두 <InlineMath math="0.9 \cdot 0.9 = 0.81"/>이다. 다만 (A, stay)의
                    값은 계속 0에 머문다. 이 행동 방식으로는 한 번도 해 보지 않기 때문이다. Off-policy 학습에서 exploration 방법은 자유롭게 정할 수 있지만 모든 쌍을 시도해야 한다.
                </p>}
            />

            <h2>{t("Cliff Walking Example", "Cliff Walking 예제")}</h2>
            <T
                en={<p>
                    The cliff walk (Sutton &amp; Barto, example 6.6) shows the difference. Every step costs 1, and falling off the
                    cliff costs 100 and returns the agent to the start. Q-learning learns the shortest path, right along the edge,
                    because its target assumes that no exploratory move will ever be made again. While it still explores with{" "}
                    <InlineMath math="\varepsilon = 0.1"/>, it keeps falling, so its return <em>during training</em> is worse than
                    that of Sarsa, which takes the longer way round. With <InlineMath math="\varepsilon"/> set to 0 after training,
                    Q-learning is the better of the two. The learned table is right. The behaviour that collected the data was not
                    optimal.
                </p>}
                ko={<p>
                    Cliff walking(Sutton &amp; Barto, 예제 6.6)에서 차이가 드러난다. 한 걸음마다 1을 잃고, 절벽에서 떨어지면 100을 잃고
                    출발점으로 돌아간다. Q-learning은 절벽 바로 옆을 지나는 최단 경로를 배운다. Target이 앞으로 exploration을 전혀 하지
                    않는다고 가정하기 때문이다. 그런데 학습하는 동안에는 <InlineMath math="\varepsilon = 0.1"/>로 exploration을 계속하므로
                    자꾸 떨어진다. 그래서 <em>학습 중</em>의 return은 멀리 돌아가는 Sarsa보다 낮다. 학습이 끝난 뒤{" "}
                    <InlineMath math="\varepsilon"/>을 0으로 두면 Q-learning이 더 낫다. 배운 표는 옳고, 데이터를 모을 때의 행동이
                    최적이 아니었을 뿐이다.
                </p>}
            />

            <h2>{t("Convergence to the Optimal Value", "Optimal value로의 수렴")}</h2>
            <T
                en={<p>
                    Assume a finite MDP and <InlineMath math="\gamma < 1"/>. Write the right-hand side of the optimality
                    equation as an operator on tables:
                </p>}
                ko={<p>
                    유한한 MDP이고 <InlineMath math="\gamma < 1"/>이라고 가정한다. Optimality equation의 우변을 표에 작용하는 operator로 쓴다.
                </p>}
            />
            <BlockMath math="(\mathcal{T} Q)(s, a) = \mathbb{E}\big[R + \gamma \max_{a'} Q(S', a') \,\big|\, s, a\big]"/>
            <Terms items={[
                ["\\mathcal{T}", <T en={<><strong>new term</strong>: Bellman optimality operator, which maps a table to a new table</>} ko={<><strong>새로 추가된 항</strong>. 표를 새 표로 바꾸는 Bellman optimality operator</>}/>],
                ["Q", t("any table of action values", "임의의 action value 표")],
                ["R, S'", t("random reward and next state after (s, a)", "(s, a) 다음에 나오는 보상과 다음 상태(확률변수)")],
                ["\\gamma", t("discount factor, here below 1", "discount factor. 여기서는 1보다 작다")],
            ]}/>
            <T
                en={<p>
                    The operator brings any two tables closer together. The first step is an inequality for maxima. For
                    numbers <InlineMath math="x_a, y_a"/>, let <InlineMath math="a^*"/> attain{" "}
                    <InlineMath math="\max_a x_a"/>. Then{" "}
                    <InlineMath math="\max_a x_a - \max_a y_a \le x_{a^*} - y_{a^*} \le \max_a |x_a - y_a|"/>, and
                    exchanging <InlineMath math="x"/> and <InlineMath math="y"/> gives the same bound for the negative. In
                    the difference of two applications of <InlineMath math="\mathcal{T}"/> the rewards cancel, and the
                    expectation of a quantity is at most its largest value:
                </p>}
                ko={<p>
                    이 operator는 임의의 두 표 사이의 거리를 줄인다. 먼저 최댓값에 대한 부등식이 필요하다. 수 <InlineMath math="x_a, y_a"/>에서{" "}
                    <InlineMath math="\max_a x_a"/>를 주는 행동을 <InlineMath math="a^*"/>라 하면{" "}
                    <InlineMath math="\max_a x_a - \max_a y_a \le x_{a^*} - y_{a^*} \le \max_a |x_a - y_a|"/>이다.{" "}
                    <InlineMath math="x"/>와 <InlineMath math="y"/>를 바꾸면 부호가 반대인 경우도 같은 값을 넘지 않는다.{" "}
                    <InlineMath math="\mathcal{T}"/>를 적용한 두 결과의 차이에서는 보상이 지워지고, 기댓값은 가장 큰 값을 넘지 않는다.
                </p>}
            />
            <BlockMath math="\begin{gathered} |(\mathcal{T}Q_1)(s,a) - (\mathcal{T}Q_2)(s,a)| = \gamma\, \Big|\mathbb{E}\big[\max_{a'} Q_1(S',a') - \max_{a'} Q_2(S',a')\big]\Big| \\[4pt] \le \gamma\, \mathbb{E}\big[\max_{a'} |Q_1(S',a') - Q_2(S',a')|\big] \le \gamma\, \lVert Q_1 - Q_2 \rVert_\infty \end{gathered}"/>
            <Terms items={[
                ["Q_1, Q_2", t("two arbitrary tables", "임의의 두 표")],
                ["\\lVert \\cdot \\rVert_\\infty", t("sup norm: largest absolute entry", "sup norm. 절댓값이 가장 큰 원소")],
                ["S'", t("next state after (s, a)", "(s, a) 다음 상태")],
                ["\\gamma", t("discount factor; it is the contraction factor", "discount factor. 거리가 줄어드는 비율이다")],
            ]}/>
            <T
                en={<>
                    <p>
                        <InlineMath math="\mathcal{T}"/> is therefore a contraction in the sup norm. By the Banach fixed-point
                        theorem it has exactly one fixed point, which the optimality equation identifies as{" "}
                        <InlineMath math="q_*"/>, and repeated application converges to it from any table with{" "}
                        <InlineMath math="\lVert \mathcal{T}^k Q_0 - q_* \rVert_\infty \le \gamma^k \lVert Q_0 - q_* \rVert_\infty"/>.
                        In the example with A and B the errors of this iteration, starting from zeros, are 1, 0.9, 0.81 and 0.
                        No ratio exceeds <InlineMath math="\gamma = 0.9"/>.
                    </p>
                    <p>
                        Q-learning cannot apply <InlineMath math="\mathcal{T}"/>. It moves one entry at a time toward a random
                        sample whose mean is <InlineMath math="(\mathcal{T}Q)(s, a)"/>. The classical theorem (Watkins &amp;
                        Dayan, 1992; Jaakkola et al., 1994; Tsitsiklis, 1994) states when this is enough. In a finite MDP with
                        bounded rewards and <InlineMath math="\gamma < 1"/>, the table converges to <InlineMath math="q_*"/>{" "}
                        with probability 1 if every pair is updated infinitely often and the step sizes used for every pair
                        satisfy the Robbins-Monro conditions
                    </p>
                </>}
                ko={<>
                    <p>
                        따라서 <InlineMath math="\mathcal{T}"/>는 sup norm에서 contraction이다. Banach fixed-point theorem에 따라 fixed
                        point는 하나뿐이고, optimality equation에 따라 그 점은 <InlineMath math="q_*"/>이다. 어떤 표에서 시작하든 반복해서 적용하면{" "}
                        <InlineMath math="\lVert \mathcal{T}^k Q_0 - q_* \rVert_\infty \le \gamma^k \lVert Q_0 - q_* \rVert_\infty"/>를
                        만족하며 수렴한다. A와 B의 예제에서 0에서 시작하면 이 반복의 오차는 1, 0.9, 0.81, 0이다. 어느 단계의 비율도{" "}
                        <InlineMath math="\gamma = 0.9"/>를 넘지 않는다.
                    </p>
                    <p>
                        Q-learning은 <InlineMath math="\mathcal{T}"/>를 직접 적용하지 못한다. 한 번에 값 하나를, 평균이{" "}
                        <InlineMath math="(\mathcal{T}Q)(s, a)"/>인 무작위 sample 쪽으로 옮길 뿐이다. 이것으로 충분한 조건은 고전적인 정리에 나온다(Watkins
                        &amp; Dayan, 1992, Jaakkola et al., 1994, Tsitsiklis, 1994). 보상이 유계인 유한한 MDP에서{" "}
                        <InlineMath math="\gamma < 1"/>이고, 모든 쌍을 무한히 자주 갱신하며, 쌍마다 step size가 다음 Robbins-Monro 조건을 만족하면 표는 확률 1로{" "}
                        <InlineMath math="q_*"/>에 수렴한다.
                    </p>
                </>}
            />
            <BlockMath math="\sum_{n=1}^{\infty} \alpha_n(s, a) = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n(s, a)^2 < \infty"/>
            <Terms items={[
                ["\\alpha_n(s, a)", t("step size of the n-th update of the pair (s, a), in [0, 1]", "쌍 (s, a)를 n번째 갱신할 때의 step size. 0과 1 사이의 값이다")],
                ["n", t("number of the update of this pair, not the time step", "전체 시간 스텝이 아니라 그 쌍을 갱신한 횟수")],
            ]}/>
            <T
                en={<>
                    <p>
                        The first condition lets the estimate travel any distance, so that the start does not matter. The second
                        makes the accumulated noise finite. For <InlineMath math="\alpha_n = n^{-\omega}"/> both hold when{" "}
                        <InlineMath math="\tfrac12 < \omega \le 1"/>.
                    </p>
                    <p>
                        The conditions say nothing about speed. Take a single state with one action that returns to itself with
                        reward 0, and start at <InlineMath math="Q = 1"/>. The true value is 0, and each update multiplies the
                        entry by <InlineMath math="1 - \alpha_n (1 - \gamma)"/>. With <InlineMath math="\gamma = 0.99"/> and{" "}
                        <InlineMath math="\alpha_n = 1/n"/>, the entry is still 0.866 after a million updates, because the
                        product decreases like <InlineMath math="n^{-(1-\gamma)}"/>. With{" "}
                        <InlineMath math="\alpha_n = n^{-0.6}"/> it is 0.0019. Even-Dar and Mansour (2003) prove that a linear
                        step size can need a time that is exponential in <InlineMath math="1/(1-\gamma)"/> and a polynomial one
                        does not. The plain average, natural for a fixed target, is a poor choice when the target itself has to
                        move.
                    </p>
                </>}
                ko={<>
                    <p>
                        첫째 조건 덕분에 추정값은 얼마든지 멀리 이동할 수 있고, 시작값은 결과에 영향을 주지 않는다. 둘째 조건은 누적되는 noise를 유한하게 만든다.{" "}
                        <InlineMath math="\alpha_n = n^{-\omega}"/>이면 <InlineMath math="\tfrac12 < \omega \le 1"/>일 때 두 조건이 모두
                        성립한다.
                    </p>
                    <p>
                        이 조건은 수렴 속도에 대해서는 아무것도 말해 주지 않는다. 보상 0을 받고 자기 자신으로 돌아오는 행동 하나만 있는 상태를 생각하고 <InlineMath math="Q = 1"/>에서
                        시작하자. 참값은 0이고, 갱신할 때마다 값에 <InlineMath math="1 - \alpha_n (1 - \gamma)"/>가 곱해진다.{" "}
                        <InlineMath math="\gamma = 0.99"/>이고 <InlineMath math="\alpha_n = 1/n"/>이면 백만 번 갱신한 뒤에도 값이 0.866이다. 이 곱이{" "}
                        <InlineMath math="n^{-(1-\gamma)}"/>처럼 느리게 줄기 때문이다. <InlineMath math="\alpha_n = n^{-0.6}"/>이면 0.0019가
                        된다. Even-Dar와 Mansour(2003)는 <InlineMath math="1/n"/> step size에서는 필요한 시간이{" "}
                        <InlineMath math="1/(1-\gamma)"/>에 대해 지수적으로 커질 수 있고 <InlineMath math="n^{-\omega}"/>에서는 그렇지 않음을 증명했다. 단순
                        평균은 고정된 target에는 자연스럽지만 target이 움직여야 하는 문제에는 맞지 않는다.
                    </p>
                </>}
            />

            <Proof title={t("Sketch of the convergence theorem", "수렴 정리의 증명 개요")}>
                <T
                    en={<>
                        <p>
                            This is a sketch in the style of Tsitsiklis (1994). The two probabilistic facts it uses are named
                            and not proved.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Let <InlineMath math="\Delta = Q - q_*"/> be the error table. Subtracting{" "}
                            <InlineMath math="q_*(s, a)"/> from both sides of the update gives, for the updated pair,
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Tsitsiklis(1994)의 방식을 따른 개요다. 여기에 쓰이는 확률론의 두 사실은 증명하지 않고 어떤 것인지만 밝힌다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 오차를 <InlineMath math="\Delta = Q - q_*"/>로 쓴다. 갱신식의 양변에서{" "}
                            <InlineMath math="q_*(s, a)"/>를 빼면, 갱신한 쌍에서 다음이 성립한다.
                        </p>
                    </>}
                />
                <BlockMath math="\begin{gathered} \Delta(s, a) \leftarrow (1 - \alpha)\, \Delta(s, a) + \alpha\,\big[h(s, a) + w\big] \\[4pt] h(s, a) = (\mathcal{T}Q)(s, a) - q_*(s, a), \qquad w = r + \gamma \max_{a'} Q(s', a') - (\mathcal{T}Q)(s, a) \end{gathered}"/>
                <Terms items={[
                    ["\\Delta", t("error of the table", "표의 오차")],
                    ["h(s, a)", <T en={<>mean part of the target; since <InlineMath math="q_*"/> is the fixed point, <InlineMath math="|h| \le \gamma \lVert \Delta \rVert_\infty"/></>} ko={<>target의 평균 부분. <InlineMath math="q_*"/>가 fixed point이므로 <InlineMath math="|h| \le \gamma \lVert \Delta \rVert_\infty"/>이다</>}/>],
                    ["w", <T en={<>noise: mean 0 given the past, and a variance of at most a constant plus a multiple of <InlineMath math="\lVert Q \rVert_\infty^2"/></>} ko={<>noise. 과거가 주어지면 평균이 0이고, 분산은 상수와 <InlineMath math="\lVert Q \rVert_\infty^2"/>의 상수배를 더한 값을 넘지 않는다</>}/>],
                    ["\\alpha", t("step size of this update", "이번 갱신의 step size")],
                ]}/>
                <T
                    en={<>
                        <p>
                            <strong>Step 2.</strong> The table stays bounded. With rewards in{" "}
                            <InlineMath math="[-R_{\max}, R_{\max}]"/> and <InlineMath math="\alpha \le 1"/>, a table inside{" "}
                            <InlineMath math="\pm B"/> with <InlineMath math="B \ge R_{\max}/(1-\gamma)"/> remains inside, since
                            every target is at most <InlineMath math="R_{\max} + \gamma B \le B"/> in size. The noise therefore
                            has bounded variance.
                        </p>
                        <p>
                            <strong>Step 3.</strong> Split <InlineMath math="\Delta = U + W"/>, where{" "}
                            <InlineMath math="W \leftarrow (1-\alpha) W + \alpha w"/> collects the noise and{" "}
                            <InlineMath math="U \leftarrow (1-\alpha) U + \alpha h"/> the rest. Under the Robbins-Monro
                            conditions, a weighted average of zero-mean noise with bounded variance tends to 0 with probability
                            1. This is the first fact, a result on martingales. Hence <InlineMath math="W \to 0"/>.
                        </p>
                        <p>
                            <strong>Step 4.</strong> Suppose that from some time on{" "}
                            <InlineMath math="\lVert \Delta \rVert_\infty \le D"/>. Then <InlineMath math="|h| \le \gamma D"/>.
                            The recursion for <InlineMath math="U"/> averages quantities of size at most{" "}
                            <InlineMath math="\gamma D"/>, and because <InlineMath math="\sum \alpha = \infty"/> the weight of
                            its old value tends to 0. So <InlineMath math="U"/> eventually lies within{" "}
                            <InlineMath math="\gamma D + \eta"/> for any <InlineMath math="\eta > 0"/>, and with{" "}
                            <InlineMath math="W \to 0"/> so does <InlineMath math="\Delta"/> within{" "}
                            <InlineMath math="\gamma D + 2\eta"/>. Choose <InlineMath math="\eta"/> so small that{" "}
                            <InlineMath math="\gamma D + 2\eta \le \tfrac{1+\gamma}{2} D"/>.
                        </p>
                        <p>
                            <strong>Step 5.</strong> The bound <InlineMath math="D"/> can thus be replaced by{" "}
                            <InlineMath math="\tfrac{1+\gamma}{2} D"/> after a finite time, and again after that. Repetition
                            gives <InlineMath math="\Delta \to 0"/>. The second fact is that these random times can be handled
                            one after the other with probability 1. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>2단계.</strong> 표는 유계다. 보상이 <InlineMath math="[-R_{\max}, R_{\max}]"/> 안에 있고{" "}
                            <InlineMath math="\alpha \le 1"/>이라고 하자. <InlineMath math="B \ge R_{\max}/(1-\gamma)"/>이고 표의 값이 모두{" "}
                            <InlineMath math="\pm B"/> 안에 있으면, target의 크기가 <InlineMath math="R_{\max} + \gamma B \le B"/>를 넘지
                            않으므로 갱신한 뒤에도 그 안에 머문다. 따라서 noise의 분산도 유계다.
                        </p>
                        <p>
                            <strong>3단계.</strong> <InlineMath math="\Delta = U + W"/>로 나눈다.{" "}
                            <InlineMath math="W \leftarrow (1-\alpha) W + \alpha w"/>에는 noise만,{" "}
                            <InlineMath math="U \leftarrow (1-\alpha) U + \alpha h"/>에는 나머지를 모은다. Robbins-Monro 조건에서, 평균이 0이고
                            분산이 유계인 noise의 가중 평균은 확률 1로 0에 수렴한다. 이것이 첫째 사실이고 martingale에 대한 결과다. 따라서{" "}
                            <InlineMath math="W \to 0"/>이다.
                        </p>
                        <p>
                            <strong>4단계.</strong> 어느 시점부터 <InlineMath math="\lVert \Delta \rVert_\infty \le D"/>라고 하자. 그러면{" "}
                            <InlineMath math="|h| \le \gamma D"/>다. <InlineMath math="U"/>의 점화식은 크기가{" "}
                            <InlineMath math="\gamma D"/> 이하인 값들을 평균하고, <InlineMath math="\sum \alpha = \infty"/>이므로 예전 값의 비중은
                            0으로 간다. 그래서 어떤 <InlineMath math="\eta > 0"/>에 대해서도 <InlineMath math="U"/>는 언젠가{" "}
                            <InlineMath math="\gamma D + \eta"/> 안에 들어온다. <InlineMath math="W \to 0"/>이므로{" "}
                            <InlineMath math="\Delta"/>도 <InlineMath math="\gamma D + 2\eta"/> 안에 들어온다.{" "}
                            <InlineMath math="\eta"/>를 <InlineMath math="\gamma D + 2\eta \le \tfrac{1+\gamma}{2} D"/>가 되도록 작게
                            잡는다.
                        </p>
                        <p>
                            <strong>5단계.</strong> 유한한 시간이 지나면 <InlineMath math="D"/>를{" "}
                            <InlineMath math="\tfrac{1+\gamma}{2} D"/>로 바꿀 수 있고, 그 뒤에도 같은 일을 되풀이할 수 있다. 따라서{" "}
                            <InlineMath math="\Delta \to 0"/>이다. 이 무작위 시점들을 확률 1로 차례차례 다룰 수 있다는 것이 둘째 사실이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <T
                en={<p>
                    In practice learning stops with some error left. The loss of acting greedily on an inexact table can be
                    bounded:
                </p>}
                ko={<p>
                    실제로는 오차가 조금 남은 상태에서 학습을 멈춘다. 정확하지 않은 표에 대해 greedy로 행동할 때의 손해에는 상한이 있다.
                </p>}
            />
            <BlockMath math="\lVert Q - q_* \rVert_\infty \le \epsilon \quad \Longrightarrow \quad v_*(s) - v_\pi(s) \le \frac{2\epsilon}{1 - \gamma} \quad \text{for all } s"/>
            <Terms items={[
                ["\\epsilon", t("largest error of the table", "표의 최대 오차")],
                ["\\pi", t("policy that is greedy with respect to Q", "Q에 대한 greedy 정책")],
                ["v_*, v_\\pi", t("optimal value, and value of this policy", "optimal value와 이 정책의 value")],
                ["\\gamma", "discount factor"],
            ]}/>
            <T
                en={<p>
                    If the gap between the best and the second-best action is larger than <InlineMath math="2\epsilon"/> in
                    every state, the greedy policy is already optimal. A path can therefore be right long before the values
                    are. For <InlineMath math="\gamma"/> close to 1 the factor <InlineMath math="1/(1-\gamma)"/> is large,
                    and small errors in <InlineMath math="Q"/> can matter.
                </p>}
                ko={<p>
                    모든 상태에서 가장 좋은 행동과 그다음 행동의 value 차이가 <InlineMath math="2\epsilon"/>보다 크면 greedy 정책은 이미 최적이다. 따라서 value가
                    정확해지기 훨씬 전에 경로가 먼저 맞을 수 있다. <InlineMath math="\gamma"/>가 1에 가까우면 <InlineMath math="1/(1-\gamma)"/>이 커서{" "}
                    <InlineMath math="Q"/>의 작은 오차도 문제가 될 수 있다.
                </p>}
            />

            <Proof title={t("Loss of the greedy policy", "Greedy 정책의 손해")}>
                <T
                    en={<>
                        <p>
                            <strong>Step 1.</strong> Let <InlineMath math="a^*"/> be optimal in <InlineMath math="s"/> and{" "}
                            <InlineMath math="\pi(s)"/> greedy for <InlineMath math="Q"/>. Then{" "}
                            <InlineMath math="q_*(s, a^*) \le Q(s, a^*) + \epsilon \le Q(s, \pi(s)) + \epsilon \le q_*(s, \pi(s)) + 2\epsilon"/>.
                            The middle inequality is the definition of greedy.
                        </p>
                        <p>
                            <strong>Step 2.</strong> Subtract <InlineMath math="v_\pi(s) = q_\pi(s, \pi(s))"/> and use that both
                            action values contain the same expected reward:
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="s"/>에서 최적인 행동을 <InlineMath math="a^*"/>,{" "}
                            <InlineMath math="Q"/>에 대해 greedy한 행동을 <InlineMath math="\pi(s)"/>라 하자. 그러면{" "}
                            <InlineMath math="q_*(s, a^*) \le Q(s, a^*) + \epsilon \le Q(s, \pi(s)) + \epsilon \le q_*(s, \pi(s)) + 2\epsilon"/>이다.
                            가운데 부등식은 greedy의 정의다.
                        </p>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="v_\pi(s) = q_\pi(s, \pi(s))"/>를 뺀다. 두 action value에 들어 있는 기대
                            보상은 같다.
                        </p>
                    </>}
                />
                <BlockMath math="v_*(s) - v_\pi(s) \le 2\epsilon + q_*(s, \pi(s)) - q_\pi(s, \pi(s)) = 2\epsilon + \gamma\, \mathbb{E}\big[v_*(S') - v_\pi(S')\big]"/>
                <Terms items={[
                    ["q_*(s, \\pi(s))", t("value of taking the greedy action once and acting optimally afterwards", "greedy 행동을 한 번 하고 그 뒤로 최적으로 행동할 때의 value")],
                    ["q_\\pi(s, \\pi(s))", t("value of following the greedy policy throughout", "greedy 정책을 계속 따를 때의 value")],
                    ["S'", t("next state after the greedy action", "greedy 행동 다음의 상태")],
                    ["\\epsilon, \\gamma", t("error of the table, discount factor", "표의 오차와 discount factor")],
                ]}/>
                <T
                    en={<p>
                        <strong>Step 3.</strong> Let <InlineMath math="L"/> be the largest value of the left side over all
                        states. Then <InlineMath math="L \le 2\epsilon + \gamma L"/>, hence{" "}
                        <InlineMath math="L \le 2\epsilon / (1 - \gamma)"/>. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        <strong>3단계.</strong> 모든 상태에 대한 왼쪽 값의 최댓값을 <InlineMath math="L"/>이라 하자.{" "}
                        <InlineMath math="L \le 2\epsilon + \gamma L"/>이므로{" "}
                        <InlineMath math="L \le 2\epsilon / (1 - \gamma)"/>이다. <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <h2>{t("Maximization Bias and Double Q-Learning", "Maximization Bias와 Double Q-learning")}</h2>
            <T
                en={<>
                    <p>
                        The maximum introduces a bias. Suppose every action in <InlineMath math="s'"/> is worth 0, but the estimates
                        carry noise. The largest estimate is then almost surely positive, and the update passes this overestimate on
                        to earlier states. For any random estimates, Jensen's inequality gives
                    </p>
                    <BlockMath math="\mathbb{E}\big[\max_{a} Q(s', a)\big] \;\ge\; \max_{a} \mathbb{E}\big[Q(s', a)\big]"/>
                    <Terms items={[
                        ["Q(s', a)", "noisy estimate of the value of action a in the next state"],
                        ["\\mathbb{E}", "average over the noise in the estimates"],
                    ]}/>
                    <p>
                        The bias appears because the same numbers both <em>select</em> the action and <em>evaluate</em> it. Double
                        Q-learning (van Hasselt, 2010) keeps two tables trained on different samples. One selects, the other evaluates:
                    </p>
                    <BlockMath math="Q_A(s, a) \leftarrow Q_A(s, a) + \alpha\big[\,r + \gamma\, Q_B\big(s', \arg\max_{a'} Q_A(s', a')\big) - Q_A(s, a)\,\big]"/>
                    <Terms items={[
                        ["Q_A", "the table picked with probability 1/2 for this update; it chooses the next action"],
                        ["Q_B", <><strong>new term</strong>: the other table, which scores that action</>],
                        ["\\alpha, \\gamma", "step size and discount factor"],
                        ["r, s'", "the observed reward and next state"],
                    ]}/>
                    <p>
                        An action that looks good in <InlineMath math="Q_A"/> only by chance gets an ordinary value from{" "}
                        <InlineMath math="Q_B"/>, so the error is no longer systematically positive. It may be slightly negative.
                    </p>
                </>}
                ko={<>
                    <p>
                        max는 bias를 만든다. <InlineMath math="s'"/>의 모든 행동이 실제로는 value가 0인데 추정값에 noise가
                        있다고 하자. 그중 가장 큰 추정값은 거의 언제나 양수이고, 갱신은 이 overestimation을 앞 상태로 전달한다. 추정값이
                        확률변수이면 Jensen 부등식에 따라 항상 다음이 성립한다.
                    </p>
                    <BlockMath math="\mathbb{E}\big[\max_{a} Q(s', a)\big] \;\ge\; \max_{a} \mathbb{E}\big[Q(s', a)\big]"/>
                    <Terms items={[
                        ["Q(s', a)", "다음 상태에서 행동 a의 value를 noise 섞어 추정한 값"],
                        ["\\mathbb{E}", "추정값의 noise에 대한 평균"],
                    ]}/>
                    <p>
                        같은 숫자로 행동을 <em>선택</em>하고 그 행동을 <em>평가</em>까지 하기 때문에 생기는 문제다. Double
                        Q-learning(van Hasselt, 2010)은 서로 다른 sample로 학습한 표 두 개를 둔다. 하나가 선택하고 다른 하나가 평가한다.
                    </p>
                    <BlockMath math="Q_A(s, a) \leftarrow Q_A(s, a) + \alpha\big[\,r + \gamma\, Q_B\big(s', \arg\max_{a'} Q_A(s', a')\big) - Q_A(s, a)\,\big]"/>
                    <Terms items={[
                        ["Q_A", "이번 갱신에서 1/2의 확률로 뽑힌 표. 다음 행동을 고른다"],
                        ["Q_B", <><strong>새로 추가된 항</strong>. 선택한 행동을 평가하는 다른 표</>],
                        ["\\alpha, \\gamma", "step size와 discount factor"],
                        ["r, s'", "관측한 보상과 다음 상태"],
                    ]}/>
                    <p>
                        <InlineMath math="Q_A"/>에서 우연히 좋아 보인 행동도 <InlineMath math="Q_B"/>에서는 평범한 값을 받는다.
                        그래서 오차가 한쪽으로만 쏠리지 않는다. 오히려 약간 낮게 추정할 수도 있다.
                    </p>
                </>}
            />
            <T
                en={<>
                    <p>
                        <strong>Size of the bias.</strong> If there are two actions of true value 0 and each estimate is{" "}
                        <InlineMath math="+1"/> or <InlineMath math="-1"/> with probability one half, the maximum is{" "}
                        <InlineMath math="-1"/> only when both are, so its mean is{" "}
                        <InlineMath math="\tfrac34 \cdot 1 + \tfrac14 \cdot (-1) = 0.5"/>. For <InlineMath math="K"/>{" "}
                        independent normal estimates with standard deviation <InlineMath math="\sigma"/>, the mean of the
                        maximum is <InlineMath math="0.56\,\sigma"/> for <InlineMath math="K = 2"/>,{" "}
                        <InlineMath math="1.16\,\sigma"/> for <InlineMath math="K = 5"/> and <InlineMath math="1.54\,\sigma"/>{" "}
                        for <InlineMath math="K = 10"/>. It grows slowly with the number of actions and never exceeds{" "}
                        <InlineMath math="\sigma\sqrt{2 \ln K}"/>, and it is proportional to the noise.
                    </p>
                    <p>
                        The bias can reverse a decision. Suppose that from the start one action ends the episode with reward 0.
                        Another leads, with reward 0, to a state with ten actions whose rewards are normal with mean{" "}
                        <InlineMath math="-0.1"/> and standard deviation 1. The second choice is worse by 0.1. After one sample
                        of each of the ten rewards, the maximum has mean <InlineMath math="-0.1 + 1.54 = 1.44"/>, and Q-learning
                        prefers the bad action. The preference disappears only when many samples have reduced the noise. This is
                        the structure of example 6.7 in Sutton &amp; Barto.
                    </p>
                    <p>
                        <strong>What the second table changes.</strong> Let <InlineMath math="A^* = \arg\max_a Q_A(a)"/>, and
                        let <InlineMath math="Q_B"/> be independent of <InlineMath math="Q_A"/> and unbiased with means{" "}
                        <InlineMath math="\mu_a"/>. Conditioned on <InlineMath math="A^*"/>, the second estimate still has its
                        ordinary mean:
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>편향의 크기.</strong> 참값이 0인 행동이 두 개이고 추정값이 각각 1/2의 확률로 <InlineMath math="+1"/> 또는{" "}
                        <InlineMath math="-1"/>이라고 하자. 최댓값이 <InlineMath math="-1"/>인 것은 둘 다 <InlineMath math="-1"/>일 때뿐이므로 평균은{" "}
                        <InlineMath math="\tfrac34 \cdot 1 + \tfrac14 \cdot (-1) = 0.5"/>다. 표준편차가 <InlineMath math="\sigma"/>인
                        독립 정규 추정값 <InlineMath math="K"/>개라면 최댓값의 평균은 <InlineMath math="K = 2"/>에서{" "}
                        <InlineMath math="0.56\,\sigma"/>, <InlineMath math="K = 5"/>에서 <InlineMath math="1.16\,\sigma"/>,{" "}
                        <InlineMath math="K = 10"/>에서 <InlineMath math="1.54\,\sigma"/>다. 행동 수에 대해서는 천천히 커져{" "}
                        <InlineMath math="\sigma\sqrt{2 \ln K}"/>를 넘지 않고, noise의 크기에는 비례한다.
                    </p>
                    <p>
                        이 편향은 선택을 뒤집을 수 있다. 출발점에서 한 행동은 보상 0으로 episode를 끝낸다고 하자. 다른 행동은 보상 0을 받고 행동이 열 개인 상태로 간다. 그 열 행동의 보상은 평균{" "}
                        <InlineMath math="-0.1"/>, 표준편차 1인 정규분포를 따른다. 두 번째 선택이 0.1만큼 나쁘다. 그런데 열 가지 보상을 한 번씩 관측하면 최댓값의 평균은{" "}
                        <InlineMath math="-0.1 + 1.54 = 1.44"/>이고, Q-learning은 나쁜 행동을 고른다. Sample이 많이 모여 noise가 줄어야 이 선호가 사라진다.
                        Sutton &amp; Barto의 예제 6.7이 이런 구조다.
                    </p>
                    <p>
                        <strong>두 번째 표의 효과.</strong> <InlineMath math="A^* = \arg\max_a Q_A(a)"/>라 하고, <InlineMath math="Q_B"/>는{" "}
                        <InlineMath math="Q_A"/>와 독립이며 평균이 <InlineMath math="\mu_a"/>인 unbiased 추정값이라고 하자.{" "}
                        <InlineMath math="A^*"/>가 정해져도 두 번째 추정값의 평균은 그대로다.
                    </p>
                </>}
            />
            <BlockMath math="\mathbb{E}\big[Q_B(A^*)\big] = \sum_a \Pr(A^* = a)\, \mathbb{E}[Q_B(a)] = \sum_a \Pr(A^* = a)\, \mu_a \;\le\; \max_a \mu_a"/>
            <Terms items={[
                ["A^*", t("action selected with the first table", "첫 번째 표로 고른 행동")],
                ["\\Pr(A^* = a)", t("probability that the first table selects a", "첫 번째 표가 a를 고를 확률")],
                ["\\mu_a", <T en={<>true value of action a, the mean of <InlineMath math="Q_B(a)"/></>} ko={<>행동 a의 참값. <InlineMath math="Q_B(a)"/>의 평균이다</>}/>],
                ["Q_A, Q_B", t("independent estimates", "서로 독립인 추정값")],
            ]}/>
            <T
                en={<p>
                    The first equality uses the independence. In the example with ten actions all <InlineMath math="\mu_a"/>{" "}
                    are <InlineMath math="-0.1"/>, and the result is exactly <InlineMath math="-0.1"/>. In general the bias
                    is now zero or negative. For two actions with true values 0 and 1 and unit noise, the maximum of one
                    table averages 1.20, and the double estimate averages{" "}
                    <InlineMath math="\Pr(A^* = 2) = \Phi(1/\sqrt2) = 0.76"/>, where <InlineMath math="\Phi"/> is the normal
                    distribution function. The true maximum is 1. In Q-learning the two tables also share the environment
                    and bootstrap from each other, so the independence holds only approximately. Double Q-learning doubles
                    the memory, and each table receives half of the updates.
                </p>}
                ko={<p>
                    첫 번째 등식에 독립성을 썼다. 행동이 열 개인 예제에서는 모든 <InlineMath math="\mu_a"/>가 <InlineMath math="-0.1"/>이므로 결과도 정확히{" "}
                    <InlineMath math="-0.1"/>이다. 일반적으로 편향은 0이거나 음수다. 참값이 0과 1인 두 행동에 표준편차 1의 noise가 있으면, 표 하나의 최댓값은 평균
                    1.20이고 double 추정값은 평균 <InlineMath math="\Pr(A^* = 2) = \Phi(1/\sqrt2) = 0.76"/>이다.{" "}
                    <InlineMath math="\Phi"/>는 표준정규분포의 분포함수다. 참 최댓값은 1이다. Q-learning에서는 두 표가 같은 환경을 겪고 서로의 값으로 bootstrap하므로
                    독립성은 근사적으로만 성립한다. Double Q-learning은 메모리를 두 배로 쓰고, 표 하나가 받는 갱신은 절반이다.
                </p>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Converges to <InlineMath math="q_*"/></strong> with probability 1 when every state-action pair is
                        visited infinitely often and the step sizes satisfy{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/> and <InlineMath math="\sum_t \alpha_t^2 < \infty"/> (Watkins
                        &amp; Dayan, 1992). A constant step size, as in the demo, keeps the estimate fluctuating when the
                        environment is random.</li>
                    <li><strong>Off-policy</strong>: the limit does not depend on how actions are chosen, as long as all of them
                        keep being tried.</li>
                    <li><strong>Cost</strong>: <InlineMath math="O(|A|)"/> time per step for the maximum and{" "}
                        <InlineMath math="O(|S||A|)"/> memory. The memory is what rules out large problems and leads to function
                        approximation.</li>
                    <li><strong>One step at a time</strong>: a reward moves back by a single state per visit, so a long corridor
                        needs many episodes. Dyna-Q addresses this problem.</li>
                </ul>}
                ko={<ul>
                    <li><strong><InlineMath math="q_*"/>로 수렴한다</strong>. 모든 상태-행동 쌍을 무한히 자주 방문하고 step size가{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/>, <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족하면
                        확률 1로 수렴한다(Watkins &amp; Dayan, 1992). 데모처럼 step size가 상수이면, 환경에 무작위성이 있을 때
                        추정값이 계속 흔들린다.</li>
                    <li><strong>Off-policy</strong>: 모든 행동을 계속 시도하기만 하면, 행동을 고르는 방법은 수렴하는 값에 영향을 주지
                        않는다.</li>
                    <li><strong>비용</strong>: 최댓값을 구하느라 스텝마다 <InlineMath math="O(|A|)"/> 시간이 들고, 메모리는{" "}
                        <InlineMath math="O(|S||A|)"/>이다. 큰 문제에서는 이 메모리를 감당할 수 없어 function approximation을 쓴다.</li>
                    <li><strong>한 번에 한 칸</strong>: 보상은 방문할 때마다 바로 앞 상태까지만 전해진다. 긴 복도에서는 episode가
                        많이 필요하다. 이 문제는 Dyna-Q가 다룬다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    The only data structure is the table <InlineMath math="Q"/>. The loop acts, observes, and corrects one entry.
                </p>}
                ko={<p>
                    자료구조는 표 <InlineMath math="Q"/> 하나뿐이다. 행동하고, 관측하고, 값 하나를 고치는 일을 되풀이한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Choose with the <InlineMath math="\varepsilon"/>-greedy policy. Break ties at random: an all-zero table
                        would otherwise always send the agent in the same direction.</li>
                    <li>Act and observe. No model of the environment is used.</li>
                    <li>Take the best value of the next state. At a terminal state it is 0, because no reward can follow. Leaving
                        out this case is a common bug that makes the values too large.</li>
                    <li>Move the entry toward the target. The bracket is the TD error, which is zero on average once{" "}
                        <InlineMath math="Q = q_*"/>.</li>
                </ol>}
                ko={<ol>
                    <li><InlineMath math="\varepsilon"/>-greedy 정책으로 고른다. 동점은 무작위로 고른다. 그러지 않으면 표가 전부 0일
                        때 늘 같은 방향으로만 간다.</li>
                    <li>행동하고 결과를 관측한다. 환경의 모델은 쓰지 않는다.</li>
                    <li>다음 상태의 가장 큰 값을 가져온다. Terminal state라면 더 받을 보상이 없으므로 0이다. 이 경우를 빠뜨려 value가 너무
                        커지는 버그가 흔하다.</li>
                    <li>Target 쪽으로 옮긴다. 대괄호 안이 TD error이고, <InlineMath math="Q = q_*"/>가 되면 평균이 0이다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<p>
                    Each cell is split into four triangles, one per action, colored by <InlineMath math="Q(s, a)"/>. The line is
                    the greedy path. Watch the values spread backwards from the goal, one state per visit. Then set{" "}
                    <code>epsilon</code> to 0.3: the learned path stays along the edge while the return during training drops.
                    Click a cell to add or remove a wall.
                </p>}
                ko={<p>
                    칸마다 행동 네 개를 삼각형으로 나눠 <InlineMath math="Q(s, a)"/>를 색으로 보여 준다. 선은 greedy 정책이 지나는
                    경로다. Value가 목표 지점에서 방문할 때마다 한 칸씩 거꾸로 퍼지는 모습을 볼 수 있다. <code>epsilon</code>을 0.3으로 올리면 배운 경로는 그대로 절벽 옆을 지나지만 학습 중의 return은 떨어진다. 칸을 누르면 벽을 놓거나 치울 수 있다.
                </p>}
            />
            <TrainingLab
                slug="q_learning" fps={12} editableGrid
                label={t("Q-learning on a grid world", "Grid world의 Q-learning")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "grid", values: ["cliff", "maze", "classic", "open"]},
                    {name: "epsilon", values: [0, 0.1, 0.3]},
                    {name: "alpha", values: [0.1, 0.5, 1]},
                    {name: "gamma", values: [0.9, 0.99, 1]},
                    {name: "double", values: [false, true]},
                ]}
                charts={[
                    {
                        title: {en: "Return per episode", ko: "episode별 return"}, smooth: 20,
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Estimated value of the start", ko: "출발 상태의 추정 value"},
                        series: [{metric: "start_value", label: {en: "max Q(start)", ko: "max Q(start)"}}],
                    },
                ]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <RobotGridScene grid={grid} q={frame.arrays.q} walks={[{states: frame.arrays.path}]}
                                    onToggleWall={onToggleWall}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="tabular" slug="q_learning" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    C. J. C. H. Watkins, P. Dayan,{" "}
                    <a href="https://doi.org/10.1007/BF00992698" target="_blank" rel="noopener noreferrer">
                        <em>Q-learning</em></a>, Machine Learning 8, 1992.
                </li>
                <li>
                    T. Jaakkola, M. I. Jordan, S. P. Singh,{" "}
                    <a href="https://doi.org/10.1162/neco.1994.6.6.1185" target="_blank" rel="noopener noreferrer">
                        <em>On the Convergence of Stochastic Iterative Dynamic Programming Algorithms</em></a>,
                    Neural Computation 6(6), 1994.
                </li>
                <li>
                    H. van Hasselt,{" "}
                    <a href="https://papers.nips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html"
                       target="_blank" rel="noopener noreferrer"><em>Double Q-learning</em></a>, NeurIPS 2010.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Sections 6.5–6.7.
                </li>
                <li>
                    J. N. Tsitsiklis,{" "}
                    <a href="https://doi.org/10.1007/BF00993306" target="_blank" rel="noopener noreferrer">
                        <em>Asynchronous Stochastic Approximation and Q-Learning</em></a>, Machine Learning 16, 1994.
                </li>
                <li>
                    E. Even-Dar, Y. Mansour,{" "}
                    <a href="https://jmlr.org/papers/v5/evendar03a.html" target="_blank" rel="noopener noreferrer">
                        <em>Learning Rates for Q-learning</em></a>, Journal of Machine Learning Research 5, 2003.
                </li>
            </ul>
        </>
    )
}

export default QLearningPage
