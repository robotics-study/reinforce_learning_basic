import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {PathsScene} from "../../components/lab/scenes_tabular";
import python from "../../../../python/rl/tabular/sarsa.py?raw";
import typescript from "../../libs/rl/algorithms/tabular/sarsa.ts?raw";

const PSEUDOCODE = `Q[s, a] = 0 for every state and action
for each episode:
    s = start
    a = epsilon-greedy action for Q[s]
    while s is not terminal:
        s', r = environment(s, a)
        a' = epsilon-greedy action for Q[s']                            # 1
        if s' is terminal:  future = 0                                  # 2
        elif Sarsa:         future = Q[s', a']
        elif Expected:      future = sum over b of pi(b | s') * Q[s', b]
        Q[s, a] += alpha * (r + gamma * future - Q[s, a])               # 3
        s, a = s', a'                                                   # 4`

const SarsaPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    TD learning estimates the value of a given policy. To improve the policy as well, we learn action values and act{" "}
                    <InlineMath math="\varepsilon"/>-greedily with respect to them. Sarsa (Rummery &amp; Niranjan, 1994) is the direct
                    way to do this. It evaluates the policy that is acting, exploration included. Expected Sarsa averages over the
                    next action instead of sampling it.
                </p>}
                ko={<p>
                    TD 학습은 주어진 정책의 value를 추정한다. 정책까지 개선하려면 action value를 배우면서 그 값에 대해{" "}
                    <InlineMath math="\varepsilon"/>-greedy로 행동하면 된다. Sarsa(Rummery &amp; Niranjan, 1994)는 이것을 그대로 옮긴
                    방법이다. 지금 행동하는 정책을, exploration까지 포함해서 평가한다. Expected Sarsa는 다음 행동을 하나 뽑는 대신 모든 행동에
                    대해 평균을 낸다.
                </p>}
            />

            <h2>{t("TD Learning for Action Values", "Action value의 TD 학습")}</h2>
            <T
                en={<>
                    <p>
                        The action value of a policy satisfies a Bellman equation in which the next action is drawn from the same
                        policy. Sampling both the transition and that action gives the Sarsa update:
                    </p>
                    <BlockMath math="Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big[\,R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\,\big]"/>
                    <Terms items={[
                        ["Q(S_t, A_t)", "table entry for the action taken at time t"],
                        ["R_{t+1}, S_{t+1}", "observed reward and next state"],
                        ["Q(S_{t+1}, A_{t+1})", <><strong>new term</strong>: value of the action the agent really takes next; 0 if the next state is terminal</>],
                        ["\\alpha", "step size"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The name lists the data of one update:{" "}
                        <InlineMath math="S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}"/>. Since the target follows the policy that acts,
                        Sarsa is <strong>on-policy</strong>. For a fixed policy this is TD(0) on state-action pairs. In control the
                        policy changes with <InlineMath math="Q"/>, so the target moves too.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책의 action value도 Bellman equation을 만족한다. 이때 다음 행동은 같은 정책에서 나온다. Transition과 다음 행동을 모두
                        sample로 바꾸면 Sarsa의 갱신식이 된다.
                    </p>
                    <BlockMath math="Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big[\,R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\,\big]"/>
                    <Terms items={[
                        ["Q(S_t, A_t)", "시각 t에 한 행동의 표 값"],
                        ["R_{t+1}, S_{t+1}", "관측한 보상과 다음 상태"],
                        ["Q(S_{t+1}, A_{t+1})", <><strong>새로 추가된 항</strong>. agent가 실제로 다음에 할 행동의 value. 다음 상태가 terminal state이면 0이다</>],
                        ["\\alpha", "step size"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        이름은 갱신 한 번에 쓰는 데이터 <InlineMath math="S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}"/>의 머리글자다. Target이
                        행동하는 정책을 그대로 따르므로 Sarsa는 <strong>on-policy</strong>다. 정책을 고정하면 상태-행동 쌍에 대한 TD(0)와
                        같다. Control에서는 <InlineMath math="Q"/>와 함께 정책이 바뀌므로 target도 움직인다.
                    </p>
                </>}
            />

            <h2>Expected Sarsa</h2>
            <T
                en={<>
                    <p>
                        The draw of <InlineMath math="A_{t+1}"/> adds noise that we can avoid, because we know our own policy.
                        Expected Sarsa (van Seijen et al., 2009) uses the mean:
                    </p>
                    <BlockMath math="Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\Big[R_{t+1} + \gamma \sum_{a} \pi(a \mid S_{t+1})\, Q(S_{t+1}, a) - Q(S_t, A_t)\Big]"/>
                    <Terms items={[
                        ["\\sum_a \\pi(a \\mid S_{t+1})\\, Q(S_{t+1}, a)", <><strong>new term</strong>: expected value of the next action under the policy</>],
                        ["\\pi(a \\mid S_{t+1})", "probability of action a in the next state"],
                        ["Q(S_t, A_t)", "table entry for the action taken"],
                        ["R_{t+1}, S_{t+1}", "observed reward and next state"],
                        ["\\alpha, \\gamma", "step size and discount factor"],
                    ]}/>
                    <p>
                        The target has the same mean as that of Sarsa and never a larger variance (proof below). If the environment is
                        deterministic, no randomness is left in the target, and even <InlineMath math="\alpha = 1"/> is usable.
                        Sarsa needs a small step size to average out its own exploration.
                    </p>
                    <p>
                        The policy in the sum does not have to be the one that acts. With a greedy <InlineMath math="\pi"/> the sum
                        becomes a maximum, and the update is that of Q-learning.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="A_{t+1}"/>을 뽑으면서 생기는 noise는 피할 수 있다. 우리 정책의 확률은 우리가 알기 때문이다.
                        Expected Sarsa(van Seijen et al., 2009)는 평균을 쓴다.
                    </p>
                    <BlockMath math="Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\Big[R_{t+1} + \gamma \sum_{a} \pi(a \mid S_{t+1})\, Q(S_{t+1}, a) - Q(S_t, A_t)\Big]"/>
                    <Terms items={[
                        ["\\sum_a \\pi(a \\mid S_{t+1})\\, Q(S_{t+1}, a)", <><strong>새로 추가된 항</strong>. 정책이 고를 다음 행동의 value의 기댓값</>],
                        ["\\pi(a \\mid S_{t+1})", "다음 상태에서 행동 a를 할 확률"],
                        ["Q(S_t, A_t)", "이번에 한 행동의 표 값"],
                        ["R_{t+1}, S_{t+1}", "관측한 보상과 다음 상태"],
                        ["\\alpha, \\gamma", "step size와 discount factor"],
                    ]}/>
                    <p>
                        target의 평균은 Sarsa와 같고 분산은 더 크지 않다(아래 증명). 환경이 deterministic하면 target에 무작위성이 남지 않으므로{" "}
                        <InlineMath math="\alpha = 1"/>도 쓸 수 있다. Sarsa는 자기 exploration이 만든 noise를 평균 내야 해서 step size가 작아야
                        한다.
                    </p>
                    <p>
                        합에 들어가는 정책이 행동하는 정책과 같을 필요는 없다. <InlineMath math="\pi"/>를 greedy 정책으로 두면 합은 최댓값이
                        되고, Q-learning의 갱신식이 나온다.
                    </p>
                </>}
            />

            <h2>{t("On-Policy and Off-Policy Targets on the Cliff", "절벽에서 비교한 on-policy와 off-policy target")}</h2>
            <T
                en={<>
                    <p>
                        On the cliff walk (Sutton &amp; Barto, example 6.6) every step costs 1. Falling costs 100 and sends the agent
                        back to the start. Next to the edge, an <InlineMath math="\varepsilon"/>-greedy agent falls with probability{" "}
                        <InlineMath math="\varepsilon/4"/> at each step. Sarsa and Expected Sarsa include this risk in their values and
                        keep away from the edge. Q-learning assumes greedy behaviour from the next state on and walks along it. The
                        table shows results of the engine on this page with 500 episodes and 20 agents per method. Each range covers
                        five seeds.
                    </p>
                    <table>
                        <thead><tr><th>Mean return, last 100 episodes</th><th>Sarsa</th><th>Expected Sarsa</th><th>Q-learning</th></tr></thead>
                        <tbody>
                        <tr><td>ε = 0.1, α = 0.5</td><td>−28 to −26</td><td>−21 to −20</td><td>−51 to −45</td></tr>
                        <tr><td>ε = 0.3, α = 0.5</td><td>−68 to −59</td><td>−40 to −39</td><td>−209 to −195</td></tr>
                        <tr><td>ε = 0.1, α = 1</td><td>−139 to −112</td><td>−22 to −20</td><td>−56 to −49</td></tr>
                        <tr><td>ε = 0, α = 0.5</td><td>−13</td><td>−13</td><td>−13</td></tr>
                        </tbody>
                    </table>
                    <p>
                        These are returns <em>while exploring</em>. If the learned greedy policies are run without exploration,
                        Q-learning is best with 13 moves. Expected Sarsa needs 15, and Sarsa typically 17. The on-policy methods answer the
                        question of how to behave while still exploring, and for a robot that is learning on real hardware this can
                        be the relevant one.
                    </p>
                </>}
                ko={<>
                    <p>
                        Cliff walking(Sutton &amp; Barto, 예제 6.6)에서는 한 걸음마다 1을 잃는다. 떨어지면 100을 잃고 출발점으로 돌아간다. 절벽 바로
                        옆에서 <InlineMath math="\varepsilon"/>-greedy agent는 스텝마다 <InlineMath math="\varepsilon/4"/>의 확률로 떨어진다.
                        Sarsa와 Expected Sarsa는 이 위험을 value에 넣기 때문에 절벽에서 떨어져 걷는다. Q-learning은 다음 상태부터 greedy로
                        행동한다고 가정하므로 절벽을 따라 걷는다. 표는 이 페이지의 엔진으로 방법마다 agent 20개를 500 episode 동안 학습시킨
                        결과다. 범위는 seed 다섯 개에서 나온 최솟값과 최댓값이다.
                    </p>
                    <table>
                        <thead><tr><th>마지막 100 episode의 평균 return</th><th>Sarsa</th><th>Expected Sarsa</th><th>Q-learning</th></tr></thead>
                        <tbody>
                        <tr><td>ε = 0.1, α = 0.5</td><td>−28 ~ −26</td><td>−21 ~ −20</td><td>−51 ~ −45</td></tr>
                        <tr><td>ε = 0.3, α = 0.5</td><td>−68 ~ −59</td><td>−40 ~ −39</td><td>−209 ~ −195</td></tr>
                        <tr><td>ε = 0.1, α = 1</td><td>−139 ~ −112</td><td>−22 ~ −20</td><td>−56 ~ −49</td></tr>
                        <tr><td>ε = 0, α = 0.5</td><td>−13</td><td>−13</td><td>−13</td></tr>
                        </tbody>
                    </table>
                    <p>
                        모두 <em>exploration하는 동안</em>의 return이다. 배운 greedy 정책을 exploration 없이 실행하면 Q-learning이 13걸음으로 가장 짧다.
                        Expected Sarsa는 15걸음, Sarsa는 대개 17걸음이다. On-policy 방법은 exploration을 계속하는 동안 어떻게 행동하는 것이 좋은지를
                        배운다. 실제 로봇에서 바로 학습할 때는 이쪽이 필요한 답일 수 있다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Limit with constant exploration.</strong> If <InlineMath math="\varepsilon"/> stays fixed, the method
                        aims at a policy that is best among the <InlineMath math="\varepsilon"/>-soft ones. This is not{" "}
                        <InlineMath math="q_*"/>.</li>
                    <li><strong>Convergence to <InlineMath math="q_*"/></strong> holds with probability 1 for Sarsa if every pair is
                        visited infinitely often, the policy becomes greedy in the limit, and the step sizes satisfy{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/> and <InlineMath math="\sum_t \alpha_t^2 < \infty"/> (Singh et al.,
                        2000). An exploration rate of <InlineMath math="1/k"/> in the <InlineMath math="k"/>-th visit to a state is
                        one way to satisfy the first two conditions.</li>
                    <li><strong>Off-policy use.</strong> Sarsa evaluates the policy that chose{" "}
                        <InlineMath math="A_{t+1}"/>, so it cannot learn about another policy from old data. Expected Sarsa can,
                        because the next action comes from the policy in the sum and not from the data.</li>
                    <li><strong>Cost per step</strong>: the update itself is <InlineMath math="O(1)"/> for Sarsa and{" "}
                        <InlineMath math="O(|A|)"/> for Expected Sarsa. Choosing an action costs <InlineMath math="O(|A|)"/> in both
                        cases. The table needs <InlineMath math="O(|S||A|)"/> memory.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Exploration 비율이 일정할 때의 극한.</strong> <InlineMath math="\varepsilon"/>을 고정하면{" "}
                        <InlineMath math="\varepsilon"/>-soft 정책 가운데 가장 좋은 것을 목표로 한다. 이 값은{" "}
                        <InlineMath math="q_*"/>가 아니다.</li>
                    <li><strong><InlineMath math="q_*"/>로의 수렴.</strong> Sarsa는 모든 쌍을 무한히 자주 방문하고, 정책이 극한에서
                        greedy가 되며, step size가 <InlineMath math="\sum_t \alpha_t = \infty"/>,{" "}
                        <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족하면 확률 1로 수렴한다(Singh et al., 2000). 어떤 상태를{" "}
                        <InlineMath math="k"/>번째 방문할 때 exploration 비율을 <InlineMath math="1/k"/>로 두면 앞의 두 조건을 만족할 수 있다.</li>
                    <li><strong>off-policy 사용.</strong> Sarsa는 <InlineMath math="A_{t+1}"/>을 고른 정책을 평가하므로 오래된 데이터로 다른
                        정책을 배울 수 없다. Expected Sarsa는 배울 수 있다. 다음 행동이 데이터가 아니라 합에 들어 있는 정책에서 나오기
                        때문이다.</li>
                    <li><strong>스텝당 비용</strong>: 갱신만 보면 Sarsa는 <InlineMath math="O(1)"/>, Expected Sarsa는{" "}
                        <InlineMath math="O(|A|)"/>이다. 행동을 고르는 데는 둘 다 <InlineMath math="O(|A|)"/>가 든다. 표의 메모리는{" "}
                        <InlineMath math="O(|S||A|)"/>이다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Both methods share one loop and differ only in the value assigned to the next state.
                </p>}
                ko={<p>
                    두 방법은 같은 루프를 쓰고 다음 상태에 매기는 값만 다르다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Choose the next action before updating. Sarsa needs it for the target.</li>
                    <li>Compute the value of the next state. At a terminal state it is 0.</li>
                    <li>Move the entry toward the target.</li>
                    <li>Execute the same <InlineMath math="a'"/> that was used in the target. Drawing a fresh action at the top of the
                        loop is a common mistake. The code still runs, but the action in the target is then no longer the one that is
                        taken.</li>
                </ol>}
                ko={<ol>
                    <li>갱신하기 전에 다음 행동을 고른다. Sarsa의 target에 필요하다.</li>
                    <li>다음 상태의 값을 구한다. Terminal state라면 0이다.</li>
                    <li>표의 값을 target 쪽으로 옮긴다.</li>
                    <li>Target에 쓴 바로 그 <InlineMath math="a'"/>를 실행한다. 루프 처음에서 행동을 다시 뽑는 실수가 흔하다. 그래도 코드는
                        돌아가지만, target에 들어간 행동과 실제로 한 행동이 달라진다.</li>
                </ol>}
            />

            <Proof title={t("Expected Sarsa has the same mean target and no more variance", "Expected Sarsa의 target은 평균이 같고 분산이 더 크지 않다")}>
                <T
                    en={<>
                        <p>
                            Fix the table <InlineMath math="Q"/>, the pair <InlineMath math="(s, a)"/>, and a policy{" "}
                            <InlineMath math="\pi"/> that is used both to act and in the sum. Write <InlineMath math="X"/> for the
                            Sarsa target and <InlineMath math="Y"/> for the Expected Sarsa target.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Given the reward and the next state, only the next action is random in{" "}
                            <InlineMath math="X"/>. Averaging over it gives <InlineMath math="Y"/>:
                        </p>
                        <BlockMath math="\mathbb{E}[X \mid R, S'] = R + \gamma \sum_{a'} \pi(a' \mid S')\, Q(S', a') = Y"/>
                        <Terms items={[
                            ["X", "Sarsa target R + γ Q(S', A')"],
                            ["Y", "Expected Sarsa target"],
                            ["R, S'", "random reward and next state after (s, a)"],
                            ["\\pi(a' \\mid S')", "probability of the next action"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            Hence <InlineMath math="\mathbb{E}[X] = \mathbb{E}[Y]"/>, and both have the same bias.
                        </p>
                        <p><strong>Step 2.</strong> The law of total variance splits the variance of <InlineMath math="X"/>:</p>
                        <BlockMath math="\operatorname{Var}(X) = \operatorname{Var}(Y) + \gamma^2\, \mathbb{E}\big[\operatorname{Var}\big(Q(S', A') \mid S'\big)\big] \;\ge\; \operatorname{Var}(Y)"/>
                        <Terms items={[
                            ["\\operatorname{Var}(Y)", "variance caused by the environment"],
                            ["A'", "next action, drawn from π"],
                            ["\\gamma", "discount factor"],
                            ["\\operatorname{Var}(Q(S', A') \\mid S')", "variance caused by the choice of the next action"],
                        ]}/>
                        <p>
                            The extra term is zero only if all actions with positive probability have the same value in every possible
                            next state (or <InlineMath math="\gamma = 0"/>). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            표 <InlineMath math="Q"/>와 쌍 <InlineMath math="(s, a)"/>를 고정하고, 행동할 때와 합을 구할 때 같은 정책{" "}
                            <InlineMath math="\pi"/>를 쓴다고 하자. Sarsa의 target을 <InlineMath math="X"/>, Expected Sarsa의 target을{" "}
                            <InlineMath math="Y"/>라고 쓴다.
                        </p>
                        <p>
                            <strong>1단계.</strong> 보상과 다음 상태가 주어지면 <InlineMath math="X"/>에서 무작위인 것은 다음 행동뿐이다. 이에
                            대해 평균하면 <InlineMath math="Y"/>가 된다.
                        </p>
                        <BlockMath math="\mathbb{E}[X \mid R, S'] = R + \gamma \sum_{a'} \pi(a' \mid S')\, Q(S', a') = Y"/>
                        <Terms items={[
                            ["X", "Sarsa의 target R + γ Q(S', A')"],
                            ["Y", "Expected Sarsa의 target"],
                            ["R, S'", "(s, a) 다음의 보상과 상태(확률변수)"],
                            ["\\pi(a' \\mid S')", "다음 행동의 확률"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            따라서 <InlineMath math="\mathbb{E}[X] = \mathbb{E}[Y]"/>이고 편향도 같다.
                        </p>
                        <p><strong>2단계.</strong> Law of total variance로 <InlineMath math="X"/>의 분산을 나눈다.</p>
                        <BlockMath math="\operatorname{Var}(X) = \operatorname{Var}(Y) + \gamma^2\, \mathbb{E}\big[\operatorname{Var}\big(Q(S', A') \mid S'\big)\big] \;\ge\; \operatorname{Var}(Y)"/>
                        <Terms items={[
                            ["\\operatorname{Var}(Y)", "환경 때문에 생기는 분산"],
                            ["A'", "π에서 뽑은 다음 행동"],
                            ["\\gamma", "discount factor"],
                            ["\\operatorname{Var}(Q(S', A') \\mid S')", "다음 행동을 뽑으면서 생기는 분산"],
                        ]}/>
                        <p>
                            더해진 항이 0이 되는 것은 나올 수 있는 모든 다음 상태에서, 확률이 양수인 행동들의 value가 모두 같을 때뿐이다
                            (<InlineMath math="\gamma = 0"/>인 경우는 제외). <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Three groups of 20 agents learn at the same time with the same settings. The chart shows the mean return of each
                        group while exploring. The map shows the greedy path of the first agent of each group, and the colors in the
                        cells are the values of that Sarsa agent. All three choose their next action before the update, so only the
                        target differs.
                    </p>
                    <ul>
                        <li>Set <code>alpha</code> to 1. Sarsa gets much worse, and Expected Sarsa hardly changes.</li>
                        <li>Set <code>epsilon</code> to 0.3. The gap between Q-learning and the others widens. The Sarsa path often
                            closes into a loop, because its values stay noisy at this step size.</li>
                        <li>Turn on <code>decay</code>, which divides <code>epsilon</code> by the episode number. Expected Sarsa then
                            also learns the path along the edge with 13 moves. The Sarsa path shortens to 15 moves. It did not reach
                            13 even after 5,000 episodes in five runs, because hardly any exploration is left to try the shorter
                            route again.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        Agent 20개씩 세 그룹이 같은 설정으로 동시에 학습한다. 그래프는 exploration하는 동안의 return을 그룹별로 평균한 것이다.
                        지도에는 그룹마다 첫 agent의 greedy 경로를 그렸고, 칸의 색은 그 가운데 Sarsa agent의 value다. 세 방법 모두 갱신하기
                        전에 다음 행동을 고르므로 target만 다르다.
                    </p>
                    <ul>
                        <li><code>alpha</code>를 1로 두면 Sarsa는 훨씬 나빠지고 Expected Sarsa는 거의 그대로다.</li>
                        <li><code>epsilon</code>을 0.3으로 올리면 Q-learning과 나머지의 차이가 벌어진다. 이 step size에서는 Sarsa의 value가 계속
                            흔들려서 경로가 자주 고리 모양으로 갇힌다.</li>
                        <li><code>decay</code>를 켜면 <code>epsilon</code>을 episode 번호로 나눈다. 이때는 Expected Sarsa도 절벽 옆을 지나는
                            13걸음 경로를 배운다. Sarsa의 경로는 15걸음까지 줄어든다. Exploration이 거의 남지 않아 더 짧은
                            길을 다시 시도하지 않으므로, 다섯 번 모두 5,000 episode를 돌려도 13걸음에는 이르지 못했다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="sarsa" fps={12} editableGrid
                label={t("Sarsa, Expected Sarsa and Q-learning on the same map", "같은 지도에서 학습하는 Sarsa, Expected Sarsa, Q-learning")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "epsilon", values: [0, 0.1, 0.3]},
                    {name: "alpha", values: [0.1, 0.5, 1]},
                    {name: "decay", values: [false, true]},
                ]}
                charts={[{
                    title: {en: "Return while exploring, mean of 20 agents", ko: "exploration 중의 return (agent 20개 평균)"}, smooth: 20, yRange: [-250, 0],
                    series: [
                        {metric: "return_sarsa", label: {en: "Sarsa", ko: "Sarsa"}},
                        {metric: "return_expected", label: {en: "Expected Sarsa", ko: "Expected Sarsa"}},
                        {metric: "return_q_learning", label: {en: "Q-learning", ko: "Q-learning"}},
                    ],
                }]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <PathsScene grid={grid} q={frame.arrays.q_sarsa} onToggleWall={onToggleWall} paths={[
                        {states: frame.arrays.path_sarsa, color: "var(--accent)", label: "Sarsa"},
                        {states: frame.arrays.path_expected, color: "var(--accent-2)", label: "Expected Sarsa"},
                        {states: frame.arrays.path_q_learning, color: "#f59e0b", label: "Q-learning"},
                    ]}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="tabular" slug="sarsa" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    G. A. Rummery, M. Niranjan,{" "}
                    <a href="https://mi.eng.cam.ac.uk/reports/abstracts/rummery_tr166.html" target="_blank" rel="noopener noreferrer">
                        <em>On-line Q-learning Using Connectionist Systems</em></a>, Technical Report CUED/F-INFENG/TR 166, Cambridge
                    University, 1994.
                </li>
                <li>
                    H. van Seijen, H. van Hasselt, S. Whiteson, M. Wiering,{" "}
                    <a href="https://doi.org/10.1109/ADPRL.2009.4927542" target="_blank" rel="noopener noreferrer">
                        <em>A Theoretical and Empirical Analysis of Expected Sarsa</em></a>, IEEE ADPRL 2009.
                </li>
                <li>
                    S. Singh, T. Jaakkola, M. L. Littman, C. Szepesvári,{" "}
                    <a href="https://doi.org/10.1023/A:1007678930559" target="_blank" rel="noopener noreferrer">
                        <em>Convergence Results for Single-Step On-Policy Reinforcement-Learning Algorithms</em></a>,
                    Machine Learning 38, 2000.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Sections 6.4–6.6.
                </li>
            </ul>
        </>
    )
}

export default SarsaPage
