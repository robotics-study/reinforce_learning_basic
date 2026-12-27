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

            <Proof title={t("Why it converges (contraction)", "수렴하는 이유 (contraction)")}>
                <T
                    en={<>
                        <p>
                            Assume a finite MDP and <InlineMath math="\gamma < 1"/>. Write the right-hand side of the optimality
                            equation as an operator:
                        </p>
                        <BlockMath math="(TQ)(s, a) = \mathbb{E}\big[R + \gamma \max_{a'} Q(S', a') \,\big|\, s, a\big]"/>
                        <Terms items={[
                            ["T", "Bellman optimality operator, which maps a table to a new table"],
                            ["Q", "any table of action values"],
                            ["R, S'", "random reward and next state after (s, a)"],
                            ["\\gamma", "discount factor, here below 1"],
                        ]}/>
                        <p>
                            <strong>Step 1.</strong> <InlineMath math="T"/> shrinks distances, because{" "}
                            <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>:
                        </p>
                        <BlockMath math="\begin{gathered} |(TQ_1)(s,a) - (TQ_2)(s,a)| \le \gamma\, \mathbb{E}\big[\,|\max_{a'} Q_1(S',a') - \max_{a'} Q_2(S',a')|\,\big] \\[4pt] \le \gamma\, \lVert Q_1 - Q_2 \rVert_\infty \end{gathered}"/>
                        <Terms items={[
                            ["Q_1, Q_2", "two arbitrary tables"],
                            ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                            ["S'", "next state after (s, a)"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> By the Banach fixed-point theorem <InlineMath math="T"/> has exactly one fixed
                            point, and the optimality equation says that it is <InlineMath math="q_*"/>.
                        </p>
                        <p>
                            <strong>Step 3.</strong> The update can be written as{" "}
                            <InlineMath math="Q \leftarrow (1 - \alpha) Q + \alpha (TQ + w)"/>, where the noise{" "}
                            <InlineMath math="w"/> has mean zero given the past and a variance bounded by a constant plus a
                            multiple of <InlineMath math="\lVert Q \rVert_\infty^2"/>. Stochastic approximation of a contraction
                            under the two step size conditions converges to its fixed point (Jaakkola, Jordan &amp; Singh, 1994).
                            Hence <InlineMath math="Q \to q_*"/>. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            유한한 MDP이고 <InlineMath math="\gamma < 1"/>이라고 가정한다. Optimality equation의 우변을 operator로 쓴다.
                        </p>
                        <BlockMath math="(TQ)(s, a) = \mathbb{E}\big[R + \gamma \max_{a'} Q(S', a') \,\big|\, s, a\big]"/>
                        <Terms items={[
                            ["T", "표를 새 표로 바꾸는 Bellman optimality operator"],
                            ["Q", "임의의 action value 표"],
                            ["R, S'", "(s, a) 다음에 나오는 보상과 다음 상태(확률변수)"],
                            ["\\gamma", "discount factor. 여기서는 1보다 작다"],
                        ]}/>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>이므로{" "}
                            <InlineMath math="T"/>는 거리를 줄인다.
                        </p>
                        <BlockMath math="\begin{gathered} |(TQ_1)(s,a) - (TQ_2)(s,a)| \le \gamma\, \mathbb{E}\big[\,|\max_{a'} Q_1(S',a') - \max_{a'} Q_2(S',a')|\,\big] \\[4pt] \le \gamma\, \lVert Q_1 - Q_2 \rVert_\infty \end{gathered}"/>
                        <Terms items={[
                            ["Q_1, Q_2", "임의의 두 표"],
                            ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                            ["S'", "(s, a) 다음 상태"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> Banach fixed-point theorem에 따라 <InlineMath math="T"/>의 fixed point는 하나뿐이고, optimality
                            equation에 따라 그 점은 <InlineMath math="q_*"/>이다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 갱신식은 <InlineMath math="Q \leftarrow (1 - \alpha) Q + \alpha (TQ + w)"/>로 쓸 수
                            있다. Noise <InlineMath math="w"/>는 과거가 주어졌을 때 평균이 0이고, 분산은 상수와{" "}
                            <InlineMath math="\lVert Q \rVert_\infty^2"/>의 상수배를 더한 값을 넘지 않는다. contraction의 stochastic approximation은
                            두 step size 조건에서 fixed point로 수렴한다(Jaakkola, Jordan &amp; Singh, 1994). 따라서{" "}
                            <InlineMath math="Q \to q_*"/>이다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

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
            </ul>
        </>
    )
}

export default QLearningPage
