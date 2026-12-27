import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {BackupDiagrams, ValueScene} from "../../components/lab/scenes_foundations";
import python from "../../../../python/rl/foundations/mdp.py?raw";
import typescript from "../../libs/rl/algorithms/foundations/mdp.ts?raw";

const PSEUDOCODE = `v[s] = 0 for every state
repeat:
    for each non-terminal state s:
        new[s] = 0
        for each action a, each outcome (prob, r, s') of (s, a):          # 1
            next = 0 if s' is terminal else v[s']                         # 2
            new[s] += pi(a | s) * prob * (r + gamma * next)
    change = max |new[s] - v[s]|
    v = new                                                               # 3
until change <= tol                                                       # 4`

const DYNAMICS = "p(s', r \\mid s, a) = \\mathbb{P}\\big(S_{t+1} = s',\\, R_{t+1} = r \\,\\big|\\, S_t = s,\\, A_t = a\\big)"
const RETURN = "G_t = R_{t+1} + \\gamma R_{t+2} + \\gamma^2 R_{t+3} + \\cdots = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}"
const RECURSION = "G_t = R_{t+1} + \\gamma\\, G_{t+1}"
const VALUES = "\\begin{gathered} v_\\pi(s) = \\mathbb{E}_\\pi\\big[G_t \\mid S_t = s\\big] \\\\[4pt] q_\\pi(s, a) = \\mathbb{E}_\\pi\\big[G_t \\mid S_t = s,\\, A_t = a\\big] \\end{gathered}"
const LINKS = "\\begin{gathered} v_\\pi(s) = \\sum_a \\pi(a \\mid s)\\, q_\\pi(s, a) \\\\[2pt] q_\\pi(s, a) = \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v_\\pi(s')\\big] \\end{gathered}"
const EXPECTATION = "v_\\pi(s) = \\sum_a \\pi(a \\mid s) \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v_\\pi(s')\\big]"
const LINEAR = "\\mathbf{v} = \\mathbf{r}_\\pi + \\gamma P_\\pi \\mathbf{v} \\quad\\Longleftrightarrow\\quad (I - \\gamma P_\\pi)\\, \\mathbf{v} = \\mathbf{r}_\\pi"
const ENTRIES = "\\begin{gathered} [\\mathbf{r}_\\pi]_s = \\sum_a \\pi(a \\mid s) \\sum_{s', r} p(s', r \\mid s, a)\\, r \\\\[2pt] [P_\\pi]_{s s'} = \\sum_a \\pi(a \\mid s) \\sum_{r} p(s', r \\mid s, a) \\end{gathered}"
const SWEEP = "\\mathbf{v}_{k+1} = \\mathbf{r}_\\pi + \\gamma P_\\pi \\mathbf{v}_k, \\qquad \\lVert \\mathbf{v}_k - \\mathbf{v}_\\pi \\rVert_\\infty \\le \\gamma^k \\lVert \\mathbf{v}_0 - \\mathbf{v}_\\pi \\rVert_\\infty"
const OPTIMAL = "v_*(s) = \\max_\\pi v_\\pi(s), \\qquad q_*(s, a) = \\max_\\pi q_\\pi(s, a)"
const OPTIMALITY = "\\begin{gathered} v_*(s) = \\max_a \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v_*(s')\\big] \\\\[2pt] q_*(s, a) = \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma \\max_{a'} q_*(s', a')\\big] \\end{gathered}"
const GREEDY = "\\pi_*(s) \\in \\arg\\max_a q_*(s, a)"
const P_INV = "\\lVert \\gamma P_\\pi \\mathbf{x} \\rVert_\\infty \\le \\gamma \\lVert \\mathbf{x} \\rVert_\\infty"
const P_OP = "(T v)(s) = \\max_a \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v(s')\\big]"
const P_CON = "\\lVert T u - T v \\rVert_\\infty \\le \\gamma \\lVert u - v \\rVert_\\infty"
const P_ANY = "\\mathbb{E}\\big[R_{t+1} + \\gamma\\, w(S_{t+1}) \\,\\big|\\, \\text{history},\\, S_t = s\\big] \\le (T w)(s) = w(s)"
const P_UNROLL = "\\mathbb{E}\\Big[\\sum_{k=0}^{n-1} \\gamma^k R_{k+1} \\,\\Big|\\, S_0 = s\\Big] + \\gamma^n\\, \\mathbb{E}\\big[w(S_n) \\,\\big|\\, S_0 = s\\big] \\le w(s)"

const MdpPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    In a bandit one pull has no effect on the next. For a mobile robot, turning left now decides which corridor it is
                    in ten seconds later and which rewards it can still reach. A Markov decision process (MDP) adds a state and time
                    to the bandit. This page defines the MDP, says what it means for a policy to be good, and derives the two
                    Bellman equations that almost every algorithm on this site solves or approximates. It also fixes the notation
                    for the other pages.
                </p>}
                ko={<p>
                    bandit에서는 한 번의 선택이 다음 선택에 아무 영향도 주지 않는다. 이동 로봇은 다르다. 지금 왼쪽으로 돌면 10초 뒤에
                    있을 복도가 달라지고, 그때 받을 수 있는 보상도 달라진다. Markov decision process(MDP)는 bandit에 상태와 시간을 더한
                    모형이다. 이 페이지에서는 MDP를 정의하고, 정책이 좋다는 말의 뜻을 정하고, Bellman equation 두 개를 유도한다. 이 사이트의
                    알고리즘은 거의 모두 이 방정식을 풀거나 근사한다. 다른 페이지에서 쓰는 기호도 여기서 정한다.
                </p>}
            />

            <h2>{t("States, Actions, and Transitions", "상태, 행동, transition")}</h2>
            <T
                en={<>
                    <p>
                        At time <InlineMath math="t"/> the agent sees a state <InlineMath math="S_t"/> and picks an action{" "}
                        <InlineMath math="A_t"/>. The environment answers with a reward <InlineMath math="R_{t+1}"/> and the next state{" "}
                        <InlineMath math="S_{t+1}"/>. A finite MDP has finitely many states and actions and is described by one table
                        of probabilities:
                    </p>
                    <BlockMath math={DYNAMICS}/>
                    <Terms items={[
                        ["p(s', r \\mid s, a)", "dynamics, or model: probability of landing in s′ with reward r"],
                        ["S_t, A_t", "state and action at time t"],
                        ["R_{t+1}, S_{t+1}", "reward and state that result; both carry the index t + 1"],
                        ["s, a, r, s'", "particular values of these random variables"],
                    ]}/>
                    <p>
                        The table conditions on the current state only. This is the <strong>Markov property</strong>: given{" "}
                        <InlineMath math="S_t"/> and <InlineMath math="A_t"/>, earlier history does not change the prediction. It is a
                        requirement on what we call the state. The position of a robot alone is not Markov if the robot has momentum.
                        Position and velocity together may be.
                    </p>
                    <p>
                        A <strong>policy</strong> <InlineMath math="\pi(a \mid s)"/> gives the probability of each action in each state. A
                        deterministic policy puts all probability on one action and is written <InlineMath math="\pi(s)"/>. A task may
                        have <strong>terminal states</strong>, which end the episode. No reward follows them, so their value is 0.
                    </p>
                </>}
                ko={<>
                    <p>
                        시각 <InlineMath math="t"/>에 agent는 상태 <InlineMath math="S_t"/>를 보고 행동 <InlineMath math="A_t"/>를 고른다.
                        환경은 보상 <InlineMath math="R_{t+1}"/>과 다음 상태 <InlineMath math="S_{t+1}"/>을 돌려준다. 유한 MDP는 상태와
                        행동의 수가 유한하고, 확률표 하나로 기술된다.
                    </p>
                    <BlockMath math={DYNAMICS}/>
                    <Terms items={[
                        ["p(s', r \\mid s, a)", "환경의 dynamics, 즉 모델. s에서 a를 했을 때 보상 r을 받고 s′에 도착할 확률"],
                        ["S_t, A_t", "시각 t의 상태와 행동"],
                        ["R_{t+1}, S_{t+1}", "그 결과로 나온 보상과 상태. 둘 다 t + 1로 적는다"],
                        ["s, a, r, s'", "이 확률변수들이 갖는 구체적인 값"],
                    ]}/>
                    <p>
                        이 표의 조건에는 현재 상태만 들어 있다. <strong>Markov 성질</strong>이라고 한다. <InlineMath math="S_t"/>와{" "}
                        <InlineMath math="A_t"/>를 알면 그 전의 history를 더 알아도 예측이 달라지지 않는다는 뜻이다. 무엇을 상태로 삼아야
                        하는지에 대한 조건이기도 하다. 관성이 있는 로봇이라면 위치만으로는 Markov가 아니다. 위치와 속도를 함께 쓰면
                        Markov가 될 수 있다.
                    </p>
                    <p>
                        <strong>정책</strong> <InlineMath math="\pi(a \mid s)"/>는 상태마다 각 행동을 고를 확률이다. 한 행동에 확률을 모두
                        주는 deterministic policy는 <InlineMath math="\pi(s)"/>로 쓴다. 과제에 따라 episode를 끝내는 <strong>terminal state</strong>가
                        있다. 그 뒤로는 보상이 없으므로 terminal state의 value는 0이다.
                    </p>
                </>}
            />

            <h2>{t("Return and Discounting", "return과 discounting")}</h2>
            <T
                en={<>
                    <p>
                        The agent maximizes the sum of rewards to come, not the next reward. This sum is the <strong>return</strong>:
                    </p>
                    <BlockMath math={RETURN}/>
                    <Terms items={[
                        ["G_t", "return: discounted sum of the rewards after time t"],
                        ["R_{t+k+1}", "reward received k + 1 steps after time t; 0 after the end of the episode"],
                        ["\\gamma", "discount factor, 0 ≤ γ < 1 on this page"],
                    ]}/>
                    <p>
                        A reward <InlineMath math="k"/> steps later counts <InlineMath math="\gamma^k"/> times as much. The weights add
                        up to <InlineMath math="1/(1 - \gamma)"/>, which works as a planning horizon: 10 steps for{" "}
                        <InlineMath math="\gamma = 0.9"/>, 100 for 0.99. If rewards stay within{" "}
                        <InlineMath math="\pm R_{\max}"/>, the return stays within <InlineMath math="\pm R_{\max}/(1 - \gamma)"/>, even
                        when the task never ends. With <InlineMath math="\gamma = 1"/> the sum is only safe if the episode is certain to
                        end. Pulling out the first reward gives the recursion that everything below rests on:
                    </p>
                    <BlockMath math={RECURSION}/>
                    <Terms items={[
                        ["G_t, G_{t+1}", "returns from two successive times"],
                        ["R_{t+1}", "reward of the step between them"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        agent는 바로 다음 보상이 아니라 앞으로 받을 보상의 합을 크게 만들려고 한다. 이 합이 <strong>return</strong>이다.
                    </p>
                    <BlockMath math={RETURN}/>
                    <Terms items={[
                        ["G_t", "return. 시각 t 이후에 받을 보상을 discount해서 더한 값"],
                        ["R_{t+k+1}", "시각 t에서 k + 1 스텝 뒤에 받는 보상. episode가 끝난 뒤에는 0"],
                        ["\\gamma", "discount factor. 이 페이지에서는 0 ≤ γ < 1"],
                    ]}/>
                    <p>
                        <InlineMath math="k"/> 스텝 뒤의 보상은 <InlineMath math="\gamma^k"/>배로 센다. 가중치를 모두 더하면{" "}
                        <InlineMath math="1/(1 - \gamma)"/>이고, 이 값을 얼마나 멀리 내다보는지의 척도로 쓴다.{" "}
                        <InlineMath math="\gamma = 0.9"/>이면 10 스텝, 0.99이면 100 스텝이다. 보상의 크기가{" "}
                        <InlineMath math="R_{\max}"/>를 넘지 않으면, 끝나지 않는 과제에서도 return의 크기는{" "}
                        <InlineMath math="R_{\max}/(1 - \gamma)"/>를 넘지 않는다. <InlineMath math="\gamma = 1"/>은 episode가 반드시
                        끝날 때만 안전하다. 첫 보상을 떼어 내면 아래의 모든 식이 출발하는 점화식이 나온다.
                    </p>
                    <BlockMath math={RECURSION}/>
                    <Terms items={[
                        ["G_t, G_{t+1}", "이어진 두 시각의 return"],
                        ["R_{t+1}", "두 시각 사이의 스텝에서 받는 보상"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                </>}
            />

            <h2>{t("Value Functions", "Value function")}</h2>
            <T
                en={<>
                    <p>
                        The return is random, because the policy and the environment both are. A value function is its expectation. The{" "}
                        <strong>state value</strong> tells how good it is to be in a state, the <strong>action value</strong> how good
                        it is to take a certain action there first:
                    </p>
                    <BlockMath math={VALUES}/>
                    <Terms items={[
                        ["v_\\pi(s)", "expected return from state s when following π"],
                        ["q_\\pi(s, a)", "expected return from taking a in s and following π afterwards"],
                        ["\\mathbb{E}_\\pi", "expectation when actions come from π and transitions from p"],
                        ["G_t", "return after time t"],
                        ["S_t, A_t", "state and action at time t"],
                    ]}/>
                    <p>Each of the two can be computed from the other:</p>
                    <BlockMath math={LINKS}/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", "probability that the policy takes a in s"],
                        ["p(s', r \\mid s, a)", "probability of next state s′ and reward r"],
                        ["v_\\pi, q_\\pi", "state value and action value of π; both are 0 for a terminal state"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The second line needs the model <InlineMath math="p"/>. An agent without a model cannot turn state values into
                        a choice of action, and this is why model-free control methods such as Q-learning learn action values.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책과 환경에 모두 무작위성이 있으므로 return은 확률변수다. value function은 그 기댓값이다. <strong>state value</strong>는
                        그 상태에 있는 것이 얼마나 좋은지, <strong>action value</strong>는 거기서 먼저 어떤 행동을 하는 것이 얼마나 좋은지를
                        나타낸다.
                    </p>
                    <BlockMath math={VALUES}/>
                    <Terms items={[
                        ["v_\\pi(s)", "상태 s에서 π를 따를 때 기대되는 return"],
                        ["q_\\pi(s, a)", "s에서 a를 하고 그 뒤로 π를 따를 때 기대되는 return"],
                        ["\\mathbb{E}_\\pi", "행동은 π에서, transition은 p에서 나올 때의 기댓값"],
                        ["G_t", "시각 t 이후의 return"],
                        ["S_t, A_t", "시각 t의 상태와 행동"],
                    ]}/>
                    <p>둘 중 하나를 알면 다른 하나를 계산할 수 있다.</p>
                    <BlockMath math={LINKS}/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", "정책이 s에서 a를 고를 확률"],
                        ["p(s', r \\mid s, a)", "다음 상태가 s′이고 보상이 r일 확률"],
                        ["v_\\pi, q_\\pi", "π의 state value와 action value. terminal state에서는 둘 다 0"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        둘째 줄에는 모델 <InlineMath math="p"/>가 필요하다. 모델이 없으면 state value를 알아도 어떤 행동을 할지 정할 수 없다.
                        Q-learning처럼 모델 없이 제어를 배우는 방법들이 action value를 배우는 이유다.
                    </p>
                </>}
            />

            <h2>{t("Bellman Expectation Equation", "Bellman expectation equation")}</h2>
            <T
                en={<>
                    <p>
                        Take the expectation of <InlineMath math="G_t = R_{t+1} + \gamma G_{t+1}"/> given{" "}
                        <InlineMath math="S_t = s"/>. By the Markov property the expected return from <InlineMath math="S_{t+1} = s'"/> on
                        is <InlineMath math="v_\pi(s')"/>, whatever happened before. Averaging over the action and its outcome gives
                    </p>
                    <BlockMath math={EXPECTATION}/>
                    <Terms items={[
                        ["v_\\pi(s)", "value of s under π, on both sides of the equation"],
                        ["\\pi(a \\mid s)", "probability of action a in s"],
                        ["p(s', r \\mid s, a)", "probability of the outcome (s′, r)"],
                        ["r + \\gamma\\, v_\\pi(s')", "reward now plus the discounted value of where the agent lands"],
                    ]}/>
                    <p>
                        The value of a state is the average of one reward plus the value of the next state. Computing the right-hand side
                        for one state is called a <strong>backup</strong>, since value moves back from the successors.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="G_t = R_{t+1} + \gamma G_{t+1}"/>에 <InlineMath math="S_t = s"/>를 조건으로 기댓값을 취한다.
                        Markov 성질에 따라, 그 전에 무슨 일이 있었든 <InlineMath math="S_{t+1} = s'"/>부터의 expected return은{" "}
                        <InlineMath math="v_\pi(s')"/>이다. 행동과 그 결과에 대해 평균하면 다음과 같다.
                    </p>
                    <BlockMath math={EXPECTATION}/>
                    <Terms items={[
                        ["v_\\pi(s)", "π를 따를 때 s의 value. 등식의 양쪽에 나온다"],
                        ["\\pi(a \\mid s)", "s에서 행동 a를 고를 확률"],
                        ["p(s', r \\mid s, a)", "결과가 (s′, r)일 확률"],
                        ["r + \\gamma\\, v_\\pi(s')", "지금 받는 보상에, 도착한 상태의 discount한 value를 더한 값"],
                    ]}/>
                    <p>
                        한 상태의 value는 보상 하나와 다음 상태의 value를 더해 평균한 값이다. 한 상태에서 우변을 계산하는 일을{" "}
                        <strong>backup</strong>이라고 한다. 다음 상태의 값이 거꾸로 전해지기 때문이다.
                    </p>
                </>}
            />
            <BackupDiagrams/>

            <h2>{t("Policy Evaluation as a Linear System", "연립일차방정식을 이용한 policy evaluation")}</h2>
            <T
                en={<>
                    <p>
                        For a fixed policy the expectation equation is linear in the unknown values, with one equation per non-terminal
                        state. Collect the values in a vector:
                    </p>
                    <BlockMath math={LINEAR}/>
                    <Terms items={[
                        ["\\mathbf{v}", <>vector of the values of all non-terminal states; its solution is <InlineMath math="v_\pi"/></>],
                        ["\\mathbf{r}_\\pi", "expected next reward in each state under π"],
                        ["P_\\pi", "probabilities of moving between non-terminal states under π"],
                        ["I", "identity matrix"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <BlockMath math={ENTRIES}/>
                    <Terms items={[
                        ["[\\mathbf{r}_\\pi]_s", "entry of the reward vector for state s"],
                        ["[P_\\pi]_{s s'}", "entry for the move s → s′; a row sums to less than 1 if the episode can end from s"],
                        ["\\pi(a \\mid s)", "probability of action a in s"],
                        ["p(s', r \\mid s, a)", "probability of the outcome (s′, r)"],
                    ]}/>
                    <p>
                        For <InlineMath math="\gamma < 1"/> the matrix <InlineMath math="I - \gamma P_\pi"/> is always invertible, so every
                        policy has exactly one value function. Solving directly costs <InlineMath math="O(|S|^3)"/>. The alternative is
                        to start from any vector and apply the right-hand side again and again:
                    </p>
                    <BlockMath math={SWEEP}/>
                    <Terms items={[
                        ["\\mathbf{v}_k", "values after k sweeps"],
                        ["\\mathbf{v}_\\pi", "exact values of the policy"],
                        ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                        ["\\gamma^k", "guaranteed reduction of the error after k sweeps"],
                        ["\\mathbf{r}_\\pi, P_\\pi", "expected rewards and transition matrix of the policy"],
                    ]}/>
                    <p>
                        This is <strong>iterative policy evaluation</strong>. After <InlineMath math="k"/> sweeps from zero,{" "}
                        <InlineMath math="\mathbf{v}_k"/> is the expected return of the first <InlineMath math="k"/> steps, which explains
                        why the values spread one cell per sweep.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책을 고정하면 expectation equation은 모르는 value들에 대해 선형이고, terminal state가 아닌 상태마다 식이 하나씩 있다. value를
                        벡터로 모으면 다음과 같다.
                    </p>
                    <BlockMath math={LINEAR}/>
                    <Terms items={[
                        ["\\mathbf{v}", <>terminal state를 뺀 모든 상태의 value vector. 이 식의 해가 <InlineMath math="v_\pi"/>다</>],
                        ["\\mathbf{r}_\\pi", "π를 따를 때 상태마다 기대되는 다음 보상"],
                        ["P_\\pi", "π를 따를 때 terminal state가 아닌 상태 사이의 transition probability"],
                        ["I", "identity matrix"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <BlockMath math={ENTRIES}/>
                    <Terms items={[
                        ["[\\mathbf{r}_\\pi]_s", "보상 벡터에서 상태 s의 원소"],
                        ["[P_\\pi]_{s s'}", "s에서 s′로 갈 확률. s에서 episode가 끝날 수 있으면 행의 합이 1보다 작다"],
                        ["\\pi(a \\mid s)", "s에서 행동 a를 고를 확률"],
                        ["p(s', r \\mid s, a)", "결과가 (s′, r)일 확률"],
                    ]}/>
                    <p>
                        <InlineMath math="\gamma < 1"/>이면 <InlineMath math="I - \gamma P_\pi"/>는 항상 역행렬이 있다. 그래서 어떤
                        정책이든 value function은 정확히 하나다. 직접 풀면 <InlineMath math="O(|S|^3)"/>이 든다. 아무 벡터에서나 시작해 우변을
                        거듭 적용하는 방법도 있다.
                    </p>
                    <BlockMath math={SWEEP}/>
                    <Terms items={[
                        ["\\mathbf{v}_k", "sweep을 k번 한 뒤의 value"],
                        ["\\mathbf{v}_\\pi", "정책의 정확한 value"],
                        ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                        ["\\gamma^k", "sweep을 k번 했을 때 보장되는 오차의 감소"],
                        ["\\mathbf{r}_\\pi, P_\\pi", "정책의 기대 보상 벡터와 transition matrix"],
                    ]}/>
                    <p>
                        이 방법을 <strong>iterative policy evaluation</strong>이라고 한다. 0에서 시작해 sweep을 <InlineMath math="k"/>번
                        하면 <InlineMath math="\mathbf{v}_k"/>는 처음 <InlineMath math="k"/> 스텝 동안의 expected return과 같다. 데모에서 값이
                        sweep마다 한 칸씩 퍼지는 것은 이 때문이다.
                    </p>
                </>}
            />
            <Proof title={t("Unique solution and error bound", "해의 유일성과 오차 한계")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> Finite state set, <InlineMath math="0 \le \gamma < 1"/>.
                        </p>
                        <p>
                            <strong>Step 1.</strong> The rows of <InlineMath math="P_\pi"/> are non-negative and sum to at most 1, so each
                            entry of <InlineMath math="P_\pi \mathbf{x}"/> is bounded by the largest entry of{" "}
                            <InlineMath math="\mathbf{x}"/>:
                        </p>
                        <BlockMath math={P_INV}/>
                        <Terms items={[
                            ["\\mathbf{x}", "any vector with one entry per state"],
                            ["P_\\pi", "transition matrix of the policy"],
                            ["\\gamma", "discount factor"],
                            ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> If <InlineMath math="(I - \gamma P_\pi)\mathbf{x} = 0"/>, then{" "}
                            <InlineMath math="\lVert \mathbf{x} \rVert_\infty = \lVert \gamma P_\pi \mathbf{x} \rVert_\infty \le \gamma \lVert \mathbf{x} \rVert_\infty"/>,
                            which forces <InlineMath math="\mathbf{x} = 0"/>. A square matrix with a trivial null space is invertible.
                        </p>
                        <p>
                            <strong>Step 3.</strong> Subtract <InlineMath math="\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma P_\pi \mathbf{v}_\pi"/>{" "}
                            from the sweep: <InlineMath math="\mathbf{v}_{k+1} - \mathbf{v}_\pi = \gamma P_\pi (\mathbf{v}_k - \mathbf{v}_\pi)"/>.
                            By step 1 every sweep multiplies the error by at most <InlineMath math="\gamma"/>.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> 상태의 수가 유한하고 <InlineMath math="0 \le \gamma < 1"/>이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="P_\pi"/>의 원소는 음수가 아니고 행의 합은 1을 넘지 않는다. 그래서{" "}
                            <InlineMath math="P_\pi \mathbf{x}"/>의 각 원소는 <InlineMath math="\mathbf{x}"/>의 가장 큰 원소보다 클 수
                            없다.
                        </p>
                        <BlockMath math={P_INV}/>
                        <Terms items={[
                            ["\\mathbf{x}", "상태마다 원소가 하나인 임의의 벡터"],
                            ["P_\\pi", "정책의 transition matrix"],
                            ["\\gamma", "discount factor"],
                            ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="(I - \gamma P_\pi)\mathbf{x} = 0"/>이면{" "}
                            <InlineMath math="\lVert \mathbf{x} \rVert_\infty = \lVert \gamma P_\pi \mathbf{x} \rVert_\infty \le \gamma \lVert \mathbf{x} \rVert_\infty"/>이므로{" "}
                            <InlineMath math="\mathbf{x} = 0"/>일 수밖에 없다. null space가 0뿐인 정사각 행렬은 역행렬이 있다.
                        </p>
                        <p>
                            <strong>3단계.</strong> sweep의 식에서{" "}
                            <InlineMath math="\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma P_\pi \mathbf{v}_\pi"/>를 빼면{" "}
                            <InlineMath math="\mathbf{v}_{k+1} - \mathbf{v}_\pi = \gamma P_\pi (\mathbf{v}_k - \mathbf{v}_\pi)"/>이다. 1단계에
                            따라 sweep마다 오차는 <InlineMath math="\gamma"/>배 이하가 된다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Bellman Optimality Equation", "Bellman optimality equation")}</h2>
            <T
                en={<>
                    <p>
                        A policy is at least as good as another if its value is at least as large in <em>every</em> state. The optimal
                        value functions are the best values that any policy can reach:
                    </p>
                    <BlockMath math={OPTIMAL}/>
                    <Terms items={[
                        ["v_*(s)", "optimal state value: the best expected return from s"],
                        ["q_*(s, a)", "optimal action value: take a in s, then act as well as possible"],
                        ["\\max_\\pi", "maximum over all policies, separately for each state"],
                        ["v_\\pi, q_\\pi", "value functions of a policy π"],
                    ]}/>
                    <p>
                        An optimal agent has no reason to average over actions. Replacing the average under{" "}
                        <InlineMath math="\pi"/> by a maximum gives
                    </p>
                    <BlockMath math={OPTIMALITY}/>
                    <Terms items={[
                        ["v_*, q_*", <>optimal state and action values, with <InlineMath math="v_*(s) = \max_a q_*(s, a)"/></>],
                        ["\\max_a", <><strong>new term</strong>: the best action instead of the average under a policy</>],
                        ["p(s', r \\mid s, a)", "probability of the outcome (s′, r)"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        The maximum makes the equation nonlinear, so no matrix inversion solves it, but for{" "}
                        <InlineMath math="\gamma < 1"/> it still has exactly one solution. Once <InlineMath math="q_*"/> is known,
                        acting well needs no search:
                    </p>
                    <BlockMath math={GREEDY}/>
                    <Terms items={[
                        ["\\pi_*(s)", "action of an optimal deterministic policy in s"],
                        ["\\arg\\max_a", "set of the actions with the largest value; any of them will do"],
                        ["q_*(s, a)", "optimal action value"],
                    ]}/>
                    <p>
                        It is not obvious that one policy can be the best in all states at once, or that a deterministic policy without
                        memory is enough. For finite MDPs with <InlineMath math="\gamma < 1"/> both are true, and the proof is below.
                        They can fail when the agent sees only part of the state: then randomness or memory may help.
                    </p>
                </>}
                ko={<>
                    <p>
                        <em>모든</em> 상태에서 value가 크거나 같은 정책을 더 좋거나 같은 정책이라고 한다. optimal value function은 어떤 정책으로든
                        얻을 수 있는 가장 큰 value다.
                    </p>
                    <BlockMath math={OPTIMAL}/>
                    <Terms items={[
                        ["v_*(s)", "optimal state value. s에서 얻을 수 있는 가장 큰 expected return"],
                        ["q_*(s, a)", "optimal action value. s에서 a를 한 뒤 최선으로 행동할 때의 expected return"],
                        ["\\max_\\pi", "모든 정책에 대한 최댓값. 상태마다 따로 구한다"],
                        ["v_\\pi, q_\\pi", "정책 π의 value function"],
                    ]}/>
                    <p>
                        최적으로 행동하는 agent는 행동에 대해 평균할 이유가 없다. <InlineMath math="\pi"/>로 평균하던 자리에 최댓값을 넣으면
                        다음 식이 된다.
                    </p>
                    <BlockMath math={OPTIMALITY}/>
                    <Terms items={[
                        ["v_*, q_*", <>optimal state value와 optimal action value. <InlineMath math="v_*(s) = \max_a q_*(s, a)"/>이다</>],
                        ["\\max_a", <><strong>새로 추가된 항</strong>. 정책으로 평균하는 대신 가장 좋은 행동을 고른다</>],
                        ["p(s', r \\mid s, a)", "결과가 (s′, r)일 확률"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        최댓값 때문에 식이 비선형이 되어 역행렬로는 풀 수 없다. 그래도 <InlineMath math="\gamma < 1"/>이면 해는 하나뿐이다.{" "}
                        <InlineMath math="q_*"/>를 알고 나면 앞일을 미리 따져 보지 않고도 최적으로 행동할 수 있다.
                    </p>
                    <BlockMath math={GREEDY}/>
                    <Terms items={[
                        ["\\pi_*(s)", "optimal deterministic policy가 s에서 하는 행동"],
                        ["\\arg\\max_a", "value가 가장 큰 행동들의 집합. 그중 아무것이나 골라도 된다"],
                        ["q_*(s, a)", "optimal action value"],
                    ]}/>
                    <p>
                        정책 하나가 모든 상태에서 동시에 가장 좋을 수 있다는 것도, 기억이 없는 deterministic policy로 충분하다는 것도 당연한
                        사실은 아니다. <InlineMath math="\gamma < 1"/>인 유한 MDP에서는 둘 다 참이고, 아래에서 증명한다. agent가 상태의
                        일부만 볼 수 있으면 성립하지 않을 수 있다. 그때는 무작위성이나 기억이 도움이 되기도 한다.
                    </p>
                </>}
            />
            <Proof title={t("An optimal deterministic policy exists", "optimal deterministic policy의 존재")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> Finite states and actions, bounded rewards,{" "}
                            <InlineMath math="0 \le \gamma < 1"/>. The value of a terminal state is fixed at 0.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Write the right-hand side of the optimality equation as an operator:
                        </p>
                        <BlockMath math={P_OP}/>
                        <Terms items={[
                            ["T", "Bellman optimality operator; it maps a value vector to a new one"],
                            ["v", "any value vector"],
                            ["p(s', r \\mid s, a)", "model"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            Since <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>, and an average of numbers never
                            exceeds the largest,
                        </p>
                        <BlockMath math={P_CON}/>
                        <Terms items={[
                            ["u, v", "two arbitrary value vectors"],
                            ["T", "Bellman optimality operator"],
                            ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                            ["\\gamma", "contraction factor, below 1"],
                        ]}/>
                        <p>
                            By the Banach fixed-point theorem there is exactly one vector <InlineMath math="w"/> with{" "}
                            <InlineMath math="Tw = w"/>.
                        </p>
                        <p>
                            <strong>Step 2.</strong> In each state let <InlineMath math="\pi(s)"/> be an action that attains the maximum in{" "}
                            <InlineMath math="(Tw)(s)"/>. It exists because there are finitely many actions. Then{" "}
                            <InlineMath math="w"/> satisfies the expectation equation of <InlineMath math="\pi"/>, whose solution is
                            unique, so <InlineMath math="w = v_\pi"/>. A deterministic policy attains <InlineMath math="w"/>.
                        </p>
                        <p>
                            <strong>Step 3.</strong> No agent does better, even one that randomizes or remembers the past. Whatever
                            distribution it uses for <InlineMath math="A_t"/>, an average over actions is at most the maximum:
                        </p>
                        <BlockMath math={P_ANY}/>
                        <Terms items={[
                            ["w", "the fixed point from step 1"],
                            ["R_{t+1}, S_{t+1}", "reward and state after the action"],
                            ["\\text{history}", "all states, actions, and rewards before time t"],
                            ["T, \\gamma", "optimality operator and discount factor"],
                        ]}/>
                        <p>Applying this bound to <InlineMath math="n"/> successive steps gives</p>
                        <BlockMath math={P_UNROLL}/>
                        <Terms items={[
                            ["n", "number of steps"],
                            ["R_{k+1}", "reward of step k + 1, chosen by the arbitrary agent"],
                            ["\\gamma^n\\, \\mathbb{E}[w(S_n)]", "remainder; it goes to 0 because w is bounded and γ < 1"],
                            ["w(s)", "claimed upper bound"],
                        ]}/>
                        <p>
                            <strong>Step 4.</strong> Let <InlineMath math="n \to \infty"/>. The expected return of the arbitrary agent is at
                            most <InlineMath math="w(s)"/>, for every <InlineMath math="s"/>. With step 2,{" "}
                            <InlineMath math="v_* = w = v_\pi"/>, so <InlineMath math="v_*"/> solves the optimality equation and the
                            deterministic policy <InlineMath math="\pi"/> is optimal in all states. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> 상태와 행동의 수가 유한하고, 보상이 유계이고, <InlineMath math="0 \le \gamma < 1"/>이다.
                            terminal state의 value는 0으로 고정한다.
                        </p>
                        <p>
                            <strong>1단계.</strong> optimality equation의 우변을 operator로 쓴다.
                        </p>
                        <BlockMath math={P_OP}/>
                        <Terms items={[
                            ["T", "value vector를 새 벡터로 바꾸는 Bellman optimality operator"],
                            ["v", "임의의 value vector"],
                            ["p(s', r \\mid s, a)", "모델"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>이고 평균은 최댓값을 넘지 않으므로 다음이
                            성립한다.
                        </p>
                        <BlockMath math={P_CON}/>
                        <Terms items={[
                            ["u, v", "임의의 두 value vector"],
                            ["T", "Bellman optimality operator"],
                            ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                            ["\\gamma", "1보다 작은 contraction factor"],
                        ]}/>
                        <p>
                            Banach fixed point theorem에 따라 <InlineMath math="Tw = w"/>인 벡터 <InlineMath math="w"/>가 정확히 하나 있다.
                        </p>
                        <p>
                            <strong>2단계.</strong> 상태마다 <InlineMath math="(Tw)(s)"/>의 최댓값을 내는 행동을{" "}
                            <InlineMath math="\pi(s)"/>로 정한다. 행동의 수가 유한하므로 그런 행동이 있다. 그러면{" "}
                            <InlineMath math="w"/>는 <InlineMath math="\pi"/>의 expectation equation을 만족하고, 그 해는 하나뿐이므로{" "}
                            <InlineMath math="w = v_\pi"/>이다. deterministic policy가 <InlineMath math="w"/>를 달성한다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 무작위로 행동하거나 과거를 기억하는 agent도 이보다 잘할 수 없다.{" "}
                            <InlineMath math="A_t"/>를 어떤 분포에서 고르든, 행동에 대한 평균은 최댓값을 넘지 않는다.
                        </p>
                        <BlockMath math={P_ANY}/>
                        <Terms items={[
                            ["w", "1단계의 fixed point"],
                            ["R_{t+1}, S_{t+1}", "행동 뒤의 보상과 상태"],
                            ["\\text{history}", "시각 t 이전의 모든 상태, 행동, 보상"],
                            ["T, \\gamma", "optimality operator와 discount factor"],
                        ]}/>
                        <p>이 부등식을 이어진 <InlineMath math="n"/> 스텝에 적용한다.</p>
                        <BlockMath math={P_UNROLL}/>
                        <Terms items={[
                            ["n", "스텝의 수"],
                            ["R_{k+1}", "임의의 agent가 k + 1번째 스텝에서 받는 보상"],
                            ["\\gamma^n\\, \\mathbb{E}[w(S_n)]", "나머지 항. w가 유계이고 γ < 1이므로 0으로 간다"],
                            ["w(s)", "증명하려는 상한"],
                        ]}/>
                        <p>
                            <strong>4단계.</strong> <InlineMath math="n \to \infty"/>로 보내면, 임의의 agent의 expected return은 모든{" "}
                            <InlineMath math="s"/>에서 <InlineMath math="w(s)"/>를 넘지 않는다. 2단계와 합치면{" "}
                            <InlineMath math="v_* = w = v_\pi"/>이다. 따라서 <InlineMath math="v_*"/>는 optimality equation의 해이고, deterministic policy{" "}
                            <InlineMath math="\pi"/>는 모든 상태에서 최적이다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Notation", "기호")}</h2>
            <T
                en={<>
                    <p>The other pages use these symbols and repeat the ones they need.</p>
                    <table>
                        <thead><tr><th>Symbol</th><th>Meaning</th></tr></thead>
                        <tbody>
                        <tr><td><InlineMath math="S_t, A_t, R_{t+1}"/></td><td>state, action, and the reward that follows (random variables)</td></tr>
                        <tr><td><InlineMath math="s, a, r, s'"/></td><td>their values: state, action, reward, next state</td></tr>
                        <tr><td><InlineMath math="\pi(a \mid s),\ \pi(s)"/></td><td>stochastic and deterministic policy</td></tr>
                        <tr><td><InlineMath math="p(s', r \mid s, a)"/></td><td>dynamics of the environment</td></tr>
                        <tr><td><InlineMath math="G_t"/></td><td>return after time <InlineMath math="t"/></td></tr>
                        <tr><td><InlineMath math="\gamma"/></td><td>discount factor</td></tr>
                        <tr><td><InlineMath math="v_\pi, q_\pi"/></td><td>true values of a policy</td></tr>
                        <tr><td><InlineMath math="v_*, q_*, \pi_*"/></td><td>optimal values and an optimal policy</td></tr>
                        <tr><td><InlineMath math="V, Q"/></td><td>estimates kept by an algorithm, as a table or a network</td></tr>
                        <tr><td><InlineMath math="\alpha, \varepsilon"/></td><td>step size, exploration rate</td></tr>
                        </tbody>
                    </table>
                    <p>
                        Some texts index the reward of action <InlineMath math="A_t"/> as <InlineMath math="R_t"/>. In the code,{" "}
                        <code>rewards[t]</code> is the reward for the action at time <InlineMath math="t"/>, which is{" "}
                        <InlineMath math="R_{t+1}"/> here.
                    </p>
                </>}
                ko={<>
                    <p>
                        다른 페이지에서도 이 기호를 쓰고, 필요한 것은 그 자리에서 다시 설명한다. 논문과 대조하기 쉽도록 용어는 영어
                        그대로 쓴다.
                    </p>
                    <table>
                        <thead><tr><th>기호</th><th>뜻</th></tr></thead>
                        <tbody>
                        <tr><td><InlineMath math="S_t, A_t, R_{t+1}"/></td><td>상태, 행동, 그 뒤에 받는 보상 (확률변수)</td></tr>
                        <tr><td><InlineMath math="s, a, r, s'"/></td><td>상태, 행동, 보상, 다음 상태의 구체적인 값</td></tr>
                        <tr><td><InlineMath math="\pi(a \mid s),\ \pi(s)"/></td><td>stochastic policy는 행동을 확률로 고르고, deterministic policy는 상태마다 한 행동만 한다</td></tr>
                        <tr><td><InlineMath math="p(s', r \mid s, a)"/></td><td>환경의 dynamics. 다음 상태와 보상의 확률이고, 모델이라고도 한다</td></tr>
                        <tr><td><InlineMath math="G_t"/></td><td>return. 시각 <InlineMath math="t"/> 이후의 보상을 discount해서 더한 값</td></tr>
                        <tr><td><InlineMath math="\gamma"/></td><td>discount factor. 한 스텝 늦은 보상을 이만큼 작게 센다</td></tr>
                        <tr><td><InlineMath math="v_\pi, q_\pi"/></td><td>정책의 state value와 action value. 그 상태에서, 또는 그 행동을 한 뒤에 기대되는 return</td></tr>
                        <tr><td><InlineMath math="v_*, q_*, \pi_*"/></td><td>optimal value와 optimal policy. 모든 정책 가운데 가장 큰 value와, 그 value를 얻는 정책</td></tr>
                        <tr><td><InlineMath math="V, Q"/></td><td>알고리즘이 표나 신경망으로 들고 있는 추정값</td></tr>
                        <tr><td><InlineMath math="\alpha, \varepsilon"/></td><td>step size는 추정값을 한 번에 고치는 폭, exploration rate는 무작위로 행동하는 비율</td></tr>
                        </tbody>
                    </table>
                    <p>
                        행동 <InlineMath math="A_t"/>의 보상을 <InlineMath math="R_t"/>로 적는 책도 있다. 코드에서{" "}
                        <code>rewards[t]</code>는 시각 <InlineMath math="t"/>의 행동에 대한 보상이고, 여기서는{" "}
                        <InlineMath math="R_{t+1}"/>에 해당한다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Exact solution</strong>: <InlineMath math="O(|S|^3)"/> time and <InlineMath math="O(|S|^2)"/> memory
                        with a dense solver, independent of <InlineMath math="\gamma"/>.</li>
                    <li><strong>One sweep</strong>: <InlineMath math="O(|S|^2|A|)"/> in general, and only{" "}
                        <InlineMath math="O(b|S||A|)"/> when an action has at most <InlineMath math="b"/> possible outcomes. On these grids{" "}
                        <InlineMath math="b = 3"/>.</li>
                    <li><strong>Number of sweeps</strong>: to divide the error by <InlineMath math="1/\delta"/>, at most about{" "}
                        <InlineMath math="\ln(1/\delta)/(1 - \gamma)"/>. The bound ignores episodes that end. If the policy
                        terminates quickly the error shrinks much faster.</li>
                    <li><strong>Any start</strong> converges to the same values, because the solution is unique.</li>
                    <li><strong>Scope</strong>: the statements on this page assume finite MDPs with <InlineMath math="\gamma < 1"/>.
                        They extend to <InlineMath math="\gamma = 1"/> under extra conditions, such as every policy reaching a terminal
                        state with probability 1.</li>
                </ul>}
                ko={<ul>
                    <li><strong>정확한 해</strong>: 밀집 행렬로 풀면 <InlineMath math="O(|S|^3)"/> 시간과{" "}
                        <InlineMath math="O(|S|^2)"/> 메모리가 들고, <InlineMath math="\gamma"/>와는 무관하다.</li>
                    <li><strong>sweep 한 번</strong>: 일반적으로 <InlineMath math="O(|S|^2|A|)"/>이고, 행동마다 가능한 결과가{" "}
                        <InlineMath math="b"/>개 이하이면 <InlineMath math="O(b|S||A|)"/>이다. 이 grid에서는{" "}
                        <InlineMath math="b = 3"/>이다.</li>
                    <li><strong>sweep의 수</strong>: 오차를 <InlineMath math="\delta"/>배로 줄이는 데 많아야 약{" "}
                        <InlineMath math="\ln(1/\delta)/(1 - \gamma)"/>번이다. 이 한계는 episode가 끝난다는 사실을 쓰지 않는다. 정책이
                        금방 terminal state에 도착하면 오차는 훨씬 빨리 줄어든다.</li>
                    <li><strong>초깃값</strong>: 해가 하나뿐이므로 어디서 시작해도 같은 값으로 수렴한다.</li>
                    <li><strong>적용 범위</strong>: 이 페이지의 결과는 <InlineMath math="\gamma < 1"/>인 유한 MDP를 가정한다.{" "}
                        <InlineMath math="\gamma = 1"/>로 넓히려면 조건이 더 필요하다. 모든 정책이 확률 1로 terminal state에 도착한다는 조건이
                        그 예다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Iterative policy evaluation takes a model and a fixed policy and returns the value of every state. It does not
                    interact with the environment and draws no random numbers.
                </p>}
                ko={<p>
                    iterative policy evaluation은 모델과 고정된 정책을 받아 모든 상태의 value를 돌려준다. 환경과 상호작용하지 않고 난수도
                    쓰지 않는다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sum over actions and outcomes with their probabilities. This is the expectation equation, term by term.</li>
                    <li>A terminal state contributes 0. Using its table entry instead gives wrong values whenever that entry is not
                        kept at 0.</li>
                    <li>Replace the whole vector after the sweep. Writing into <code>v</code> during the sweep also converges, usually
                        faster, and the next page compares the two.</li>
                    <li>Stop when the values no longer move. A change of at most <code>tol</code> means an error of at most{" "}
                        <InlineMath math="\gamma\,\mathrm{tol}/(1 - \gamma)"/>, not <code>tol</code>.</li>
                </ol>}
                ko={<ol>
                    <li>행동과 결과에 대해 확률을 곱해 더한다. expectation equation의 항을 그대로 옮긴 것이다.</li>
                    <li>terminal state는 0을 더한다. 표에 적힌 값을 쓰면, 그 칸이 0으로 유지되지 않을 때 value가 틀린다.</li>
                    <li>sweep이 끝난 뒤 벡터를 통째로 바꾼다. sweep 도중에 <code>v</code>에 바로 써도 수렴하고 대개 더 빠르다. 둘의 비교는
                        다음 페이지에 있다.</li>
                    <li>값이 더 움직이지 않으면 멈춘다. 변화가 <code>tol</code> 이하이면 오차는 <code>tol</code>이 아니라{" "}
                        <InlineMath math="\gamma\,\mathrm{tol}/(1 - \gamma)"/> 이하다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The policy is fixed and its values are computed by sweeps. The tabs show the current values, the solution of the
                        linear system, and the difference. The chart compares the largest error with the guarantee{" "}
                        <InlineMath math="\gamma^k"/> on a logarithmic scale: −3 means 0.001. A move goes sideways with probability{" "}
                        <code>slip</code>. Click a cell to add or remove a wall.
                    </p>
                    <ul>
                        <li>Compare <code>policy</code> uniform, right, and optimal on the classic map. The start is worth −0.40, −0.58,
                            and 0.37.</li>
                        <li>Raise <code>gamma</code> to 0.99. The uniform policy needs 229 sweeps instead of 78, as the horizon
                            suggests.</li>
                        <li>With the optimal policy the error falls far below the bound, and 21 sweeps are enough. Its episodes are short,
                            so little of the return is left after a few steps.</li>
                        <li>Mix random actions into the optimal policy with <code>epsilon</code>. At 0.5 the start is worth only
                            0.01.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        정책을 고정하고 sweep으로 value를 계산한다. 탭으로 현재 값, 연립방정식의 해, 둘의 차이를 바꿔 볼 수 있다. 그래프는
                        가장 큰 오차와 이론이 보장하는 <InlineMath math="\gamma^k"/> 한계를 로그 눈금으로 비교한다. −3이 0.001이다. 확률{" "}
                        <code>slip</code>으로 옆으로 미끄러진다. 칸을 누르면 벽을 놓거나 치울 수 있다.
                    </p>
                    <ul>
                        <li>classic 지도에서 <code>policy</code>를 uniform, right, optimal로 바꾸면 출발 상태의 value가 −0.40, −0.58,
                            0.37로 달라진다.</li>
                        <li><code>gamma</code>를 0.99로 올리면 uniform 정책의 sweep이 78번에서 229번으로 늘어난다. 더 먼 미래까지 더해야
                            하기 때문이다.</li>
                        <li>optimal 정책의 오차는 이론의 한계보다 훨씬 빨리 줄어 21번이면 충분하다. episode가 짧아서 몇 스텝 뒤에는 남은
                            return이 거의 없다.</li>
                        <li><code>epsilon</code>으로 optimal 정책에 무작위 행동을 섞을 수 있다. 0.5를 섞으면 출발 상태의 value가 0.01로
                            떨어진다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="mdp" fps={8} editableGrid
                label={t("Evaluating a fixed policy on a grid world", "grid world에서 고정된 정책 평가하기")}
                xLabel={{en: "sweep", ko: "sweep"}}
                controls={[
                    {name: "grid", values: ["classic", "open", "maze", "cliff"]},
                    {name: "policy", values: ["uniform", "right", "optimal"]},
                    {name: "epsilon", values: [0, 0.2, 0.5]},
                    {name: "gamma", values: [0.5, 0.9, 0.99]},
                    {name: "slip", values: [0, 0.2, 0.4]},
                ]}
                charts={[
                    {
                        title: {en: "Largest error (log10)", ko: "가장 큰 오차 (log10)"},
                        series: [
                            {metric: "log_error", label: {en: "error", ko: "오차"}},
                            {metric: "log_bound", label: {en: "bound", ko: "이론의 한계"}, dashed: true},
                        ],
                    },
                    {
                        title: {en: "Value of the start", ko: "출발 상태의 value"},
                        series: [
                            {metric: "start_value", label: {en: "sweeps", ko: "sweep"}},
                            {metric: "exact_start", label: {en: "linear system", ko: "연립방정식"}, dashed: true},
                        ],
                    },
                ]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <ValueScene grid={grid} v={frame.arrays.v} exact={frame.arrays.exact} arrows={frame.arrays.arrows}
                                names={[t("sweeps", "sweep"), t("linear system", "연립방정식")]} onToggleWall={onToggleWall}/>
                )}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The tables of the MDP, the linear solver, and the exact optimal policy are in <code>common.py</code> and{" "}
                    <code>common.ts</code> next to these files.
                </p>}
                ko={<p>
                    MDP의 표, 연립방정식 풀이, 정확한 optimal policy 계산은 같은 디렉토리의 <code>common.py</code>와 <code>common.ts</code>에 있다.
                </p>}
            />
            <Source section="foundations" slug="mdp" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    R. Bellman,{" "}
                    <a href="https://doi.org/10.1512/iumj.1957.6.56038" target="_blank" rel="noopener noreferrer">
                        <em>A Markovian Decision Process</em></a>, Journal of Mathematics and Mechanics 6, 1957.
                </li>
                <li>
                    M. L. Puterman,{" "}
                    <a href="https://doi.org/10.1002/9780470316887" target="_blank" rel="noopener noreferrer">
                        <em>Markov Decision Processes: Discrete Stochastic Dynamic Programming</em></a>, Wiley, 1994.
                    {" "}{t("Chapter 6 treats discounted problems.", "Discounted MDP는 6장에서 다룬다.")}
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. {t("Chapter 3 and Section 4.1.", "3장과 4.1절.")}
                </li>
            </ul>
        </>
    )
}

export default MdpPage
