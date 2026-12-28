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
                        The problem is control without a model. The MDP is finite, its transition probabilities and rewards are
                        unknown, and the agent can only act and observe the result. A policy with a large expected return is
                        sought. TD(0) on state values does not solve it, for two reasons. It evaluates a policy that is given
                        and never changes it. And even with exact state values, choosing the best action would require{" "}
                        <InlineMath math="\sum_{s'} p(s' \mid s, a)\,[r + \gamma v(s')]"/> for every action, which needs the
                        unknown probabilities. Action values contain this sum already, so the greedy action can be read from the
                        table.
                    </p>
                    <p>
                        For a fixed policy <InlineMath math="\pi"/>, the action value is defined as the expected return after
                        taking <InlineMath math="a"/> in <InlineMath math="s"/> and following <InlineMath math="\pi"/> from the
                        next step on. Splitting off the first reward and conditioning on the next state and the next action
                        gives its Bellman expectation equation:
                    </p>
                </>}
                ko={<>
                    <p>
                        풀려는 문제는 모델 없이 하는 control이다. MDP는 유한하고 transition probability와 보상은 모른다. Agent는 행동하고 결과를 관측할 수만 있으며, 기대
                        return이 큰 정책을 찾아야 한다. State value를 배우는 TD(0)만으로는 이 문제를 풀 수 없다. TD(0)는 주어진 정책을 평가할 뿐 정책을 바꾸지 않는다. 또 정확한
                        state value를 알더라도 가장 좋은 행동을 고르려면 행동마다{" "}
                        <InlineMath math="\sum_{s'} p(s' \mid s, a)\,[r + \gamma v(s')]"/>를 계산해야 하고, 여기에는 모르는 확률이 들어간다. Action
                        value에는 이 합이 이미 들어 있으므로 표만 보고 greedy 행동을 고를 수 있다.
                    </p>
                    <p>
                        고정된 정책 <InlineMath math="\pi"/>의 action value는 <InlineMath math="s"/>에서 <InlineMath math="a"/>를 하고 다음
                        스텝부터 <InlineMath math="\pi"/>를 따를 때의 기대 return이다. 첫 보상을 떼어 내고 다음 상태와 다음 행동을 조건으로 두면 Bellman expectation
                        equation이 된다.
                    </p>
                </>}
            />
            <BlockMath math="\begin{gathered} q_\pi(s, a) = \mathbb{E}_\pi\big[R_{t+1} + \gamma\, G_{t+1} \,\big|\, S_t = s, A_t = a\big] \\[4pt] = \sum_{s', r} p(s', r \mid s, a) \Big[ r + \gamma \sum_{a'} \pi(a' \mid s')\, q_\pi(s', a') \Big] \end{gathered}"/>
            <Terms items={[
                ["q_\\pi(s, a)", t("action value of the policy π", "정책 π의 action value")],
                ["G_{t+1}", t("return from time t + 1 on", "시각 t + 1 이후의 return")],
                ["p(s', r \\mid s, a)", t("probability of next state s' and reward r; unknown to the agent", "다음 상태가 s'이고 보상이 r일 확률. Agent는 모른다")],
                ["\\pi(a' \\mid s')", t("probability that the policy chooses a' in s'", "정책이 s'에서 a'을 고를 확률")],
                ["\\gamma", "discount factor"],
                ["\\mathbb{E}_\\pi", t("average over the environment and the policy", "환경과 정책의 무작위성에 대한 평균")],
            ]}/>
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

            <h2>{t("Updates Computed by Hand", "손으로 계산한 갱신")}</h2>
            <T
                en={<p>
                    A corridor has two states, A and B, and a terminal state T on the right. The actions are L and R. In A,
                    R leads to B and L bumps into the wall and stays in A. In B, L leads to A and R leads to T. Every action
                    costs 1, <InlineMath math="\gamma = 1"/>, <InlineMath math="\alpha = 0.5"/>,{" "}
                    <InlineMath math="\varepsilon = 0.2"/>, and the table starts at 0. The agent happens to take R, L, R, R
                    and visits A, B, A, B, T. All three methods below learn from these same four transitions.
                </p>}
                ko={<p>
                    복도에 상태 A와 B가 있고 오른쪽 끝에 terminal state T가 있다. 행동은 L과 R이다. A에서 R을 하면 B로 가고, L을 하면 벽에 막혀 A에 머문다. B에서 L을 하면
                    A로, R을 하면 T로 간다. 행동마다 1을 잃고 <InlineMath math="\gamma = 1"/>, <InlineMath math="\alpha = 0.5"/>,{" "}
                    <InlineMath math="\varepsilon = 0.2"/>이며 표는 모두 0에서 시작한다. Agent가 R, L, R, R을 골라 A, B, A, B, T를 지났다고 하자.
                    아래의 세 방법은 이 transition 네 개를 똑같이 쓴다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Step", "스텝")}</th><th>Sarsa</th><th>Expected Sarsa</th><th>Q-learning</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>{t("A, R → B, next L", "A, R → B, 다음 행동 L")}</td>
                        <td><InlineMath math="Q(A,R) = 0 + \tfrac12(-1 + 0) = -0.5"/></td>
                        <td><InlineMath math="-0.5"/></td>
                        <td><InlineMath math="-0.5"/></td>
                    </tr>
                    <tr>
                        <td>{t("B, L → A, next R", "B, L → A, 다음 행동 R")}</td>
                        <td><InlineMath math="Q(B,L) = 0 + \tfrac12(-1 - 0.5) = -0.75"/></td>
                        <td><InlineMath math="\tfrac12(-1 - 0.05) = -0.525"/></td>
                        <td><InlineMath math="\tfrac12(-1 + 0) = -0.5"/></td>
                    </tr>
                    <tr>
                        <td>{t("A, R → B, next R", "A, R → B, 다음 행동 R")}</td>
                        <td><InlineMath math="Q(A,R) = -0.5 + \tfrac12(-1 + 0 + 0.5) = -0.75"/></td>
                        <td><InlineMath math="-0.77625"/></td>
                        <td><InlineMath math="-0.75"/></td>
                    </tr>
                    <tr>
                        <td>B, R → T</td>
                        <td><InlineMath math="Q(B,R) = 0 + \tfrac12(-1 + 0) = -0.5"/></td>
                        <td><InlineMath math="-0.5"/></td>
                        <td><InlineMath math="-0.5"/></td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    The second row separates the methods. In A the table contains <InlineMath math="Q(A, L) = 0"/> and{" "}
                    <InlineMath math="Q(A, R) = -0.5"/>. Sarsa uses the action that follows in the data, R, and its value{" "}
                    <InlineMath math="-0.5"/>. Expected Sarsa weights both actions with the{" "}
                    <InlineMath math="\varepsilon"/>-greedy probabilities. L is greedy and has probability{" "}
                    <InlineMath math="0.8 + 0.1 = 0.9"/>, R has <InlineMath math="0.1"/>, so the mean is{" "}
                    <InlineMath math="0.9 \cdot 0 + 0.1 \cdot (-0.5) = -0.05"/>. Q-learning takes the maximum, 0. In the
                    third row Expected Sarsa averages <InlineMath math="Q(B, L) = -0.525"/> with probability 0.1 and{" "}
                    <InlineMath math="Q(B, R) = 0"/> with probability 0.9, which gives <InlineMath math="-0.0525"/> and a
                    target of <InlineMath math="-1.0525"/>.
                </p>}
                ko={<p>
                    둘째 줄에서 세 방법이 갈린다. 이때 표의 A에는 <InlineMath math="Q(A, L) = 0"/>과 <InlineMath math="Q(A, R) = -0.5"/>가 적혀
                    있다. Sarsa는 데이터에서 실제로 이어진 행동 R의 값 <InlineMath math="-0.5"/>를 쓴다. Expected Sarsa는 두 행동을{" "}
                    <InlineMath math="\varepsilon"/>-greedy 확률로 평균한다. Greedy 행동 L의 확률은{" "}
                    <InlineMath math="0.8 + 0.1 = 0.9"/>이고 R의 확률은 <InlineMath math="0.1"/>이므로 평균은{" "}
                    <InlineMath math="0.9 \cdot 0 + 0.1 \cdot (-0.5) = -0.05"/>다. Q-learning은 최댓값 0을 쓴다. 셋째 줄에서 Expected
                    Sarsa는 확률 0.1인 <InlineMath math="Q(B, L) = -0.525"/>와 확률 0.9인 <InlineMath math="Q(B, R) = 0"/>을 평균해{" "}
                    <InlineMath math="-0.0525"/>를 얻고, target은 <InlineMath math="-1.0525"/>가 된다.
                </p>}
            />

            <h2>{t("n-Step Sarsa and Sarsa(λ)", "n-step Sarsa와 Sarsa(λ)")}</h2>
            <T
                en={<p>
                    One-step Sarsa changes a single entry per transition. A reward at the end of a long episode reaches the
                    beginning only after many episodes. The <InlineMath math="n"/>-step returns of the TD learning page
                    carry over to action values. Use <InlineMath math="n"/> observed rewards and bootstrap from the pair
                    reached afterwards:
                </p>}
                ko={<p>
                    한 스텝 Sarsa는 transition 하나로 표의 값 하나만 고친다. 긴 episode의 끝에서 받은 보상이 처음까지 전해지려면 episode가 많이 필요하다. TD 학습 페이지의{" "}
                    <InlineMath math="n"/>-step return은 action value에도 그대로 쓸 수 있다. 관측한 보상 <InlineMath math="n"/>개를 더하고, 그다음에
                    도달한 상태-행동 쌍에서 bootstrap한다.
                </p>}
            />
            <BlockMath math="\begin{gathered} G_t^{(n)} = \sum_{k=1}^{n} \gamma^{k-1} R_{t+k} + \gamma^n Q(S_{t+n}, A_{t+n}) \\[4pt] Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big[G_t^{(n)} - Q(S_t, A_t)\big] \end{gathered}"/>
            <Terms items={[
                ["G_t^{(n)}", <T en={<><strong>new term</strong>: n-step return for a state-action pair; if the episode ends within n steps, it is the full return</>} ko={<><strong>새로 추가된 항</strong>. 상태-행동 쌍의 n-step return. n스텝 안에 episode가 끝나면 온전한 return이다</>}/>],
                ["n", t("number of observed rewards; n = 1 is Sarsa", "관측한 보상의 개수. n = 1이면 Sarsa다")],
                ["R_{t+k}", t("k-th reward after time t", "시각 t 이후 k번째 보상")],
                ["Q(S_{t+n}, A_{t+n})", t("table entry of the pair visited n steps later", "n스텝 뒤에 방문한 쌍의 표 값")],
                ["\\alpha, \\gamma", t("step size and discount factor", "step size와 discount factor")],
            ]}/>
            <T
                en={<p>
                    Sarsa(λ) averages the targets of all <InlineMath math="n"/> with weights{" "}
                    <InlineMath math="(1-\lambda)\lambda^{n-1}"/>, and the full return receives the weight that remains.
                    This average, <InlineMath math="G_t^\lambda"/>, defines the <strong>forward view</strong>: the update of
                    a pair looks ahead to rewards that are not yet known. The <strong>backward view</strong> gives an
                    implementation that needs only the past. Every pair keeps an eligibility trace, and each TD error is
                    distributed over all pairs in proportion to it:
                </p>}
                ko={<p>
                    Sarsa(λ)는 모든 <InlineMath math="n"/>의 target을 <InlineMath math="(1-\lambda)\lambda^{n-1}"/>의 가중치로 평균하고,
                    남은 가중치는 온전한 return에 준다. 이 평균 <InlineMath math="G_t^\lambda"/>로 갱신을 정의하는 것이 <strong>forward
                    view</strong>다. 쌍 하나를 갱신하려면 아직 모르는 앞날의 보상이 필요하다. <strong>Backward view</strong>는 지난 일만으로 계산하는 구현이다. 쌍마다
                    eligibility trace를 두고, TD error가 나올 때마다 trace에 비례해 모든 쌍을 고친다.
                </p>}
            />
            <BlockMath math="\begin{gathered} \delta_t = R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \\[4pt] z_t(s, a) = \gamma\lambda\, z_{t-1}(s, a) + \mathbb{1}[S_t = s,\, A_t = a] \\[4pt] Q(s, a) \leftarrow Q(s, a) + \alpha\, \delta_t\, z_t(s, a) \quad \text{for all } s, a \end{gathered}"/>
            <Terms items={[
                ["\\delta_t", t("TD error of Sarsa at time t", "시각 t에서 Sarsa의 TD error")],
                ["z_t(s, a)", <T en={<><strong>new term</strong>: accumulating eligibility trace of the pair; 0 at the start of an episode</>} ko={<><strong>새로 추가된 항</strong>. 쌍 (s, a)의 accumulating eligibility trace. Episode를 시작할 때 0이다</>}/>],
                ["\\lambda", <T en={<><strong>new term</strong>: trace parameter in [0, 1]; 0 gives Sarsa, 1 gives a Monte Carlo method</>} ko={<><strong>새로 추가된 항</strong>. 0과 1 사이의 trace 파라미터. 0이면 Sarsa, 1이면 Monte Carlo 방법이 된다</>}/>],
                ["\\mathbb{1}[\\cdot]", t("1 if the pair is the current one, otherwise 0", "지금의 쌍이면 1, 아니면 0")],
                ["\\alpha, \\gamma", t("step size and discount factor", "step size와 discount factor")],
            ]}/>
            <T
                en={<>
                    <p>
                        Take a corridor of four states with reward 1 at the end and 0 elsewhere,{" "}
                        <InlineMath math="\gamma = 0.9"/>, <InlineMath math="\lambda = 0.8"/>,{" "}
                        <InlineMath math="\alpha = 0.5"/>, and a table of zeros. In the first episode every TD error is 0 except
                        the last one, <InlineMath math="\delta_3 = 1"/>. One-step Sarsa changes only the last pair, to 0.5. In
                        Sarsa(λ) the traces at that moment are <InlineMath math="1"/>, <InlineMath math="0.72"/>,{" "}
                        <InlineMath math="0.72^2 = 0.5184"/> and <InlineMath math="0.72^3 \approx 0.3732"/> when counted
                        backwards from the goal, so one episode writes 0.5, 0.36, 0.2592 and 0.1866 into the four pairs. The
                        price is a sweep over all pairs with a nonzero trace at every step. In practice, traces below a small
                        threshold are dropped, which leaves about{" "}
                        <InlineMath math="\ln(\text{threshold}) / \ln(\gamma\lambda)"/> recent pairs. For{" "}
                        <InlineMath math="\gamma\lambda = 0.72"/> and a threshold of 0.01 this is 15 pairs.
                    </p>
                    <p>
                        Longer returns contain more exploratory actions. With large <InlineMath math="\lambda"/> the target
                        depends on many random choices, and its variance grows, while the influence of wrong table entries
                        falls. A replacement of the last action by the maximum, as in Q-learning, is valid only up to the first
                        exploratory action, because the rewards after it belong to a different policy.
                    </p>
                </>}
                ko={<>
                    <p>
                        상태가 네 개인 복도를 생각하자. 끝에서 보상 1을 받고 다른 곳에서는 0을 받는다. <InlineMath math="\gamma = 0.9"/>,{" "}
                        <InlineMath math="\lambda = 0.8"/>, <InlineMath math="\alpha = 0.5"/>이고 표는 모두 0이다. 첫 episode에서는 마지막{" "}
                        <InlineMath math="\delta_3 = 1"/>을 빼고 TD error가 모두 0이다. 한 스텝 Sarsa는 마지막 쌍만 0.5로 고친다. Sarsa(λ)에서는 그 순간의
                        trace가 목표에서 거꾸로 세어 <InlineMath math="1"/>, <InlineMath math="0.72"/>,{" "}
                        <InlineMath math="0.72^2 = 0.5184"/>, <InlineMath math="0.72^3 \approx 0.3732"/>이므로, episode 한 번에 네 쌍의
                        값이 0.5, 0.36, 0.2592, 0.1866이 된다. 대신 매 스텝 trace가 0이 아닌 쌍을 모두 고쳐야 한다. 실제로는 trace가 작은 threshold보다 작아지면
                        버리므로 최근의 쌍 약 <InlineMath math="\ln(\text{threshold}) / \ln(\gamma\lambda)"/>개만 남는다.{" "}
                        <InlineMath math="\gamma\lambda = 0.72"/>이고 threshold가 0.01이면 15개다.
                    </p>
                    <p>
                        Return이 길수록 exploration으로 고른 행동이 많이 섞인다. <InlineMath math="\lambda"/>가 크면 target이 여러 무작위 선택에 의존해 분산이
                        커지고, 표의 잘못된 값이 미치는 영향은 줄어든다. 마지막 행동을 Q-learning처럼 최댓값으로 바꾸는 것은 처음으로 exploration 행동을 한 시점까지만 옳다. 그 뒤의 보상은
                        다른 정책에서 나온 것이기 때문이다.
                    </p>
                </>}
            />

            <Proof title={t("Forward and backward views make the same total change", "Forward view와 backward view의 총변화량이 같다")}>
                <T
                    en={<>
                        <p>
                            Assume that <InlineMath math="Q"/> is held fixed during an episode of length <InlineMath math="T"/>{" "}
                            and that all changes are added at the end.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Write the λ-return as a sum of TD errors. From the definition of{" "}
                            <InlineMath math="G_t^{(n)}"/>,
                        </p>
                    </>}
                    ko={<>
                        <p>
                            길이가 <InlineMath math="T"/>인 episode 동안 <InlineMath math="Q"/>를 고정하고 변화량을 끝에 한꺼번에 더한다고 가정한다.
                        </p>
                        <p>
                            <strong>1단계.</strong> λ-return을 TD error의 합으로 쓴다. <InlineMath math="G_t^{(n)}"/>의 정의에서 중간의{" "}
                            <InlineMath math="Q"/>가 차례로 지워진다.
                        </p>
                    </>}
                />
                <BlockMath math="G_t^{(n)} - Q(S_t, A_t) = \sum_{k=0}^{n-1} \gamma^k\, \delta_{t+k}"/>
                <Terms items={[
                    ["G_t^{(n)}", "n-step return"],
                    ["\\delta_{t+k}", <T en={<>TD error k steps later; after it is expanded, the terms <InlineMath math="\gamma^k Q(S_{t+k}, A_{t+k})"/> cancel for <InlineMath math="0 < k < n"/></>} ko={<>k스텝 뒤의 TD error. 풀어 쓰면 <InlineMath math="0 < k < n"/>인 <InlineMath math="\gamma^k Q(S_{t+k}, A_{t+k})"/> 항이 서로 지워진다</>}/>],
                    ["\\gamma", "discount factor"],
                ]}/>
                <T
                    en={<p>
                        <strong>Step 2.</strong> Average over <InlineMath math="n"/> with the weights of the λ-return. The
                        error <InlineMath math="\delta_{t+k}"/> occurs in every return with <InlineMath math="n > k"/>, and
                        the weights of these returns, the full return included, sum to <InlineMath math="\lambda^k"/>. Hence
                    </p>}
                    ko={<p>
                        <strong>2단계.</strong> λ-return의 가중치로 <InlineMath math="n"/>에 대해 평균한다.{" "}
                        <InlineMath math="\delta_{t+k}"/>는 <InlineMath math="n > k"/>인 모든 return에 들어 있고, 온전한 return까지 포함해 이
                        return들의 가중치를 더하면 <InlineMath math="\lambda^k"/>이다. 따라서 다음과 같다.
                    </p>}
                />
                <BlockMath math="G_t^{\lambda} - Q(S_t, A_t) = \sum_{k=0}^{T-t-1} (\gamma\lambda)^k\, \delta_{t+k}"/>
                <Terms items={[
                    ["G_t^{\\lambda}", "λ-return"],
                    ["(\\gamma\\lambda)^k", t("weight of the TD error k steps later", "k스텝 뒤 TD error의 가중치")],
                    ["T", t("time at which the episode ends", "episode가 끝나는 시각")],
                ]}/>
                <T
                    en={<p>
                        <strong>Step 3.</strong> Sum the forward changes of one pair over all its visits and exchange the
                        order of summation:
                    </p>}
                    ko={<p>
                        <strong>3단계.</strong> 쌍 하나의 forward 변화량을 모든 방문에 대해 더하고 합의 순서를 바꾼다.
                    </p>}
                />
                <BlockMath math="\sum_{t} \mathbb{1}_t \sum_{j \ge t} (\gamma\lambda)^{j-t} \delta_j = \sum_{j} \delta_j \sum_{t \le j} (\gamma\lambda)^{j-t}\, \mathbb{1}_t = \sum_j \delta_j\, z_j(s, a)"/>
                <Terms items={[
                    ["\\mathbb{1}_t", t("1 if the pair (s, a) is visited at time t, otherwise 0", "시각 t에 (s, a)를 방문하면 1, 아니면 0")],
                    ["\\delta_j", t("TD error at time j", "시각 j의 TD error")],
                    ["z_j(s, a)", t("the trace; its recursion unrolls to the inner sum", "trace. 점화식을 풀어 쓰면 안쪽 합이 된다")],
                    ["\\gamma, \\lambda", t("discount factor and trace parameter", "discount factor와 trace 파라미터")],
                ]}/>
                <T
                    en={<p>
                        Multiplied by <InlineMath math="\alpha"/>, the left side is the total change of the forward view and
                        the right side that of the backward view. When <InlineMath math="Q"/> is updated during the episode,
                        the cancellation in Step 1 is only approximate, and the two differ by terms of order{" "}
                        <InlineMath math="\alpha^2"/>. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        양변에 <InlineMath math="\alpha"/>를 곱하면 왼쪽은 forward view, 오른쪽은 backward view의 총변화량이다. Episode 도중에{" "}
                        <InlineMath math="Q"/>를 고치면 1단계의 상쇄가 정확하지 않아서 둘 사이에 <InlineMath math="\alpha^2"/> 크기의 차이가 생긴다.{" "}
                        <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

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
            <T
                en={<p>
                    The switch of path can be computed exactly, since the map is small. Fix a route, let the agent follow it
                    with probability <InlineMath math="1 - \varepsilon"/> and move at random otherwise, and solve the linear
                    system of the Bellman expectation equation. The table gives the exact expected return from the start
                    with <InlineMath math="\gamma = 1"/>. The last column belongs to the best{" "}
                    <InlineMath math="\varepsilon"/>-soft policy, found by policy iteration within that class.
                </p>}
                ko={<p>
                    지도가 작으므로 어느 길이 유리한지 정확히 계산할 수 있다. 경로를 하나 정하고, <InlineMath math="1 - \varepsilon"/>의 확률로 그 경로를 따르고 나머지는
                    무작위로 움직이는 정책의 Bellman expectation equation을 연립일차방정식으로 푼다. 표의 값은 <InlineMath math="\gamma = 1"/>에서 출발점의
                    정확한 기대 return이다. 마지막 열은 <InlineMath math="\varepsilon"/>-soft 정책 안에서 policy iteration으로 찾은 가장 좋은 정책의
                    값이다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>ε</th><th>{t("Along the edge, 13 moves", "절벽 옆, 13걸음")}</th><th>{t("One row away, 15 moves", "한 줄 위, 15걸음")}</th><th>{t("Two rows away, 17 moves", "두 줄 위, 17걸음")}</th><th>{t("Best ε-soft policy", "가장 좋은 ε-soft 정책")}</th></tr></thead>
                    <tbody>
                    <tr><td>0</td><td>−13</td><td>−15</td><td>−17</td><td>−13</td></tr>
                    <tr><td>0.005</td><td>−14.54</td><td>−15.23</td><td>−17.23</td><td>−14.53</td></tr>
                    <tr><td>0.01</td><td>−16.11</td><td>−15.47</td><td>−17.46</td><td>−15.44</td></tr>
                    <tr><td>0.1</td><td>−51.81</td><td>−21.05</td><td>−22.27</td><td>−20.71</td></tr>
                    <tr><td>0.3</td><td>−236.26</td><td>−48.88</td><td>−40.26</td><td>−38.90</td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    With <InlineMath math="\varepsilon = 0.1"/> the edge costs about 52 per episode, which is close to the
                    measured return of Q-learning, and Expected Sarsa comes close to the best value{" "}
                    <InlineMath math="-20.71"/>. The edge stops paying off somewhere between{" "}
                    <InlineMath math="\varepsilon = 0.005"/> and <InlineMath math="0.01"/>. An on-policy method must
                    therefore reduce exploration to find the shortest path, and it does so in the limit described next.
                </p>}
                ko={<p>
                    <InlineMath math="\varepsilon = 0.1"/>이면 절벽 옆길은 episode마다 약 52를 잃는다. 앞의 표에 있는 Q-learning의 측정값과 비슷하다.
                    Expected Sarsa의 측정값은 가장 좋은 값 <InlineMath math="-20.71"/>에 가깝다. <InlineMath math="\varepsilon"/>이 0.005일
                    때는 절벽 옆길이 유리하고 0.01이면 이미 불리하다. 따라서 on-policy 방법이 최단 경로를 찾으려면 exploration을 줄여야 한다. 이때의 극한을 다음 절에서 다룬다.
                </p>}
            />

            <h2>{t("Convergence of On-Policy Control", "On-policy control의 수렴")}</h2>
            <T
                en={<p>
                    Consider first a policy <InlineMath math="\pi"/> that does not change. The update then has a fixed goal,
                    the operator
                </p>}
                ko={<p>
                    먼저 정책 <InlineMath math="\pi"/>가 바뀌지 않는 경우를 보자. 이때 갱신에는 고정된 목표가 있고, 다음 operator로 나타낼 수 있다.
                </p>}
            />
            <BlockMath math="(\mathcal{T}^\pi Q)(s, a) = \mathbb{E}\Big[R_{t+1} + \gamma \sum_{a'} \pi(a' \mid S_{t+1})\, Q(S_{t+1}, a') \,\Big|\, S_t = s, A_t = a\Big]"/>
            <Terms items={[
                ["\\mathcal{T}^\\pi", <T en={<><strong>new term</strong>: Bellman expectation operator for action values</>} ko={<><strong>새로 추가된 항</strong>. action value의 Bellman expectation operator</>}/>],
                ["Q", t("any table of action values", "임의의 action value 표")],
                ["\\pi(a' \\mid S_{t+1})", t("fixed policy", "고정된 정책")],
                ["R_{t+1}, S_{t+1}", t("reward and next state after (s, a)", "(s, a) 다음의 보상과 상태")],
                ["\\gamma", t("discount factor, below 1 here", "discount factor. 여기서는 1보다 작다")],
            ]}/>
            <T
                en={<>
                    <p>
                        For two tables <InlineMath math="Q_1, Q_2"/> the rewards cancel, and an average of differences is at
                        most the largest difference, so{" "}
                        <InlineMath math="\lVert \mathcal{T}^\pi Q_1 - \mathcal{T}^\pi Q_2 \rVert_\infty \le \gamma \lVert Q_1 - Q_2 \rVert_\infty"/>.
                        The operator is a contraction, its only fixed point is <InlineMath math="q_\pi"/>, and the target of
                        Sarsa is an unbiased sample of <InlineMath math="(\mathcal{T}^\pi Q)(S_t, A_t)"/>.
                    </p>
                    <p>
                        In control the policy depends on <InlineMath math="Q"/>. Singh et al. (2000) call a behaviour{" "}
                        <strong>GLIE</strong> (greedy in the limit with infinite exploration) if every action is taken
                        infinitely often in every state that is visited infinitely often, and the policy tends to the greedy
                        one. Their theorem states that Sarsa converges to <InlineMath math="q_*"/> with probability 1 in a
                        finite MDP if the behaviour is GLIE and visits every state infinitely often,{" "}
                        <InlineMath math="\gamma < 1"/>, the rewards have bounded variance, and the step sizes of every pair
                        satisfy <InlineMath math="\sum_t \alpha_t = \infty"/> and{" "}
                        <InlineMath math="\sum_t \alpha_t^2 < \infty"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        두 표 <InlineMath math="Q_1, Q_2"/>의 차이를 구하면 보상은 지워지고, 차이의 평균은 가장 큰 차이를 넘지 않는다. 따라서{" "}
                        <InlineMath math="\lVert \mathcal{T}^\pi Q_1 - \mathcal{T}^\pi Q_2 \rVert_\infty \le \gamma \lVert Q_1 - Q_2 \rVert_\infty"/>이다.
                        이 operator는 contraction이고 fixed point는 <InlineMath math="q_\pi"/> 하나뿐이다. Sarsa의 target은{" "}
                        <InlineMath math="(\mathcal{T}^\pi Q)(S_t, A_t)"/>의 unbiased sample이다.
                    </p>
                    <p>
                        Control에서는 정책이 <InlineMath math="Q"/>에 따라 달라진다. Singh et al.(2000)은 무한히 자주 방문하는 상태마다 모든 행동을 무한히 자주 하고
                        정책이 greedy 정책으로 다가가는 행동 방식을 <strong>GLIE</strong>(greedy in the limit with infinite exploration)라고 부른다.
                        이들의 정리에 따르면 유한한 MDP에서 행동 방식이 GLIE이고 모든 상태를 무한히 자주 방문하며, <InlineMath math="\gamma < 1"/>이고, 보상의 분산이 유계이며,
                        쌍마다 step size가 <InlineMath math="\sum_t \alpha_t = \infty"/>와{" "}
                        <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족하면 Sarsa는 확률 1로 <InlineMath math="q_*"/>에 수렴한다.
                    </p>
                </>}
            />

            <Proof title={t("Sketch: Sarsa as Q-learning with a vanishing error", "증명의 개요: 사라지는 오차가 더해진 Q-learning으로 본 Sarsa")}>
                <T
                    en={<>
                        <p>
                            This is a sketch. It shows where each condition is used and leaves the stochastic approximation
                            lemma to the paper.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Add and subtract the maximum in the target:
                        </p>
                    </>}
                    ko={<>
                        <p>
                            이 증명은 개요다. 조건이 어디에 쓰이는지를 보이고, stochastic approximation의 보조정리는 논문에 맡긴다.
                        </p>
                        <p>
                            <strong>1단계.</strong> Target에 최댓값을 더하고 뺀다.
                        </p>
                    </>}
                />
                <BlockMath math="\begin{gathered} R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) = \underbrace{R_{t+1} + \gamma \max_b Q(S_{t+1}, b)}_{\text{target of Q-learning}} \\[4pt] -\; \gamma \underbrace{\big[\max_b Q(S_{t+1}, b) - Q(S_{t+1}, A_{t+1})\big]}_{\ge\, 0} \end{gathered}"/>
                <Terms items={[
                    ["\\max_b Q(S_{t+1}, b)", t("largest table entry in the next state", "다음 상태에서 가장 큰 표 값")],
                    ["Q(S_{t+1}, A_{t+1})", t("entry of the action that is really taken", "실제로 하는 행동의 표 값")],
                    ["R_{t+1}, \\gamma", t("reward and discount factor", "보상과 discount factor")],
                ]}/>
                <T
                    en={<>
                        <p>
                            <strong>Step 2.</strong> Under an <InlineMath math="\varepsilon"/>-greedy policy the expected value
                            of the last bracket is <InlineMath math="\varepsilon"/> times the difference between the maximum and
                            the mean of the row, hence at most <InlineMath math="2 \varepsilon \lVert Q \rVert_\infty"/>. It
                            tends to 0 when <InlineMath math="\varepsilon \to 0"/> and the table stays bounded.
                        </p>
                        <p>
                            <strong>Step 3.</strong> The first part is a sample of the Bellman optimality operator, a
                            contraction with fixed point <InlineMath math="q_*"/> (see the Q-learning page). A contraction that
                            is disturbed by zero-mean noise and by a term that vanishes converges to the same fixed point under
                            the two step size conditions. The visits to all pairs, required by GLIE, ensure that no entry is
                            left behind. If <InlineMath math="\varepsilon"/> stays constant, the bracket does not vanish and the
                            limit differs from <InlineMath math="q_*"/>.
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="\varepsilon"/>-greedy 정책에서 마지막 괄호의 기댓값은 그 행의 최댓값과 평균의 차이에{" "}
                            <InlineMath math="\varepsilon"/>을 곱한 것이다. 따라서{" "}
                            <InlineMath math="2 \varepsilon \lVert Q \rVert_\infty"/>를 넘지 않는다. 표가 유계이고{" "}
                            <InlineMath math="\varepsilon \to 0"/>이면 0으로 간다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 앞부분은 Bellman optimality operator의 sample이다. 이 operator는 fixed point가{" "}
                            <InlineMath math="q_*"/>인 contraction이다(Q-learning 페이지). 평균이 0인 noise와 0으로 가는 항이 더해진 contraction은 두
                            step size 조건에서 같은 fixed point로 수렴한다. GLIE가 요구하는 대로 모든 쌍을 계속 방문하므로 갱신이 멈추는 값도 없다.{" "}
                            <InlineMath math="\varepsilon"/>이 일정하면 괄호가 0으로 가지 않고 극한도 <InlineMath math="q_*"/>와 다르다.
                        </p>
                    </>}
                />
            </Proof>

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
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Sections 6.4–6.6, 7.2 and 12.7.
                </li>
            </ul>
        </>
    )
}

export default SarsaPage
