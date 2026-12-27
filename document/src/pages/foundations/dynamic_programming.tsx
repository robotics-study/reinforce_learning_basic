import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {ValueScene} from "../../components/lab/scenes_foundations";
import python from "../../../../python/rl/foundations/dynamic_programming.py?raw";
import typescript from "../../libs/rl/algorithms/foundations/dynamic_programming.ts?raw";

const PSEUDOCODE = `v[s] = 0 and pi[s] = any action, for every state
repeat:
    for each non-terminal state s:                                     # 1
        q[a] = sum over outcomes: prob * (r + gamma * v[s'])  for all a
        pi[s] = best action, keeping the old one if it is tied         # 2
        new[s] = q[pi[s]]                  (Gauss-Seidel: v[s] = q[pi[s]])
    v = new
    stop if no value moved by more than tol                            # 3
         (policy iteration, after round 1: also if pi did not change)
    repeat m times, or until the values settle:                        # 4
        for each non-terminal state s:
            new[s] = sum over outcomes of pi[s]: prob * (r + gamma * v[s'])
        v = new

m = 0:            value iteration
0 < m < infinity: modified policy iteration
m = infinity:     policy iteration`

const IMPROVE = "\\pi'(s) \\in \\arg\\max_a q_\\pi(s, a) = \\arg\\max_a \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v_\\pi(s')\\big]"
const IMPROVED = "q_\\pi(s, \\pi'(s)) \\ge v_\\pi(s) \\;\\text{ for all } s \\quad\\Longrightarrow\\quad v_{\\pi'}(s) \\ge v_\\pi(s) \\;\\text{ for all } s"
const PI_CHAIN = "\\pi_0 \\xrightarrow{\\text{evaluate}} v_{\\pi_0} \\xrightarrow{\\text{improve}} \\pi_1 \\xrightarrow{\\text{evaluate}} v_{\\pi_1} \\xrightarrow{\\text{improve}} \\cdots \\longrightarrow \\pi_*"
const VI = "v_{k+1}(s) = (T v_k)(s) = \\max_a \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v_k(s')\\big]"
const VI_BOUND = "\\lVert v_k - v_* \\rVert_\\infty \\le \\gamma^k \\lVert v_0 - v_* \\rVert_\\infty, \\qquad \\lVert v_{k+1} - v_* \\rVert_\\infty \\le \\frac{\\gamma}{1 - \\gamma} \\lVert v_{k+1} - v_k \\rVert_\\infty"
const MPI = "\\begin{gathered} \\pi_{k+1} \\text{ greedy for } v_k, \\qquad v_{k+1} = (T_{\\pi_{k+1}})^{m+1}\\, v_k \\\\[4pt] (T_\\pi v)(s) = \\sum_{s', r} p(s', r \\mid s, \\pi(s))\\big[r + \\gamma\\, v(s')\\big] \\end{gathered}"
const GS = "v(s) \\leftarrow \\max_a \\sum_{s', r} p(s', r \\mid s, a)\\big[r + \\gamma\\, v(s')\\big] \\qquad \\text{for } s = s_1, s_2, \\ldots, s_n \\text{ in turn}"
const LOSS = "\\lVert v_* - v_\\pi \\rVert_\\infty \\;\\le\\; \\frac{2\\gamma}{1 - \\gamma}\\, \\lVert v - v_* \\rVert_\\infty"
const P_MONO = "u \\le v \\;\\Rightarrow\\; T_\\pi u \\le T_\\pi v, \\qquad \\lVert T_\\pi u - T_\\pi v \\rVert_\\infty \\le \\gamma \\lVert u - v \\rVert_\\infty"
const P_CHAIN = "v_\\pi \\le T_{\\pi'} v_\\pi \\le T_{\\pi'}^2 v_\\pi \\le \\cdots \\le \\lim_{n \\to \\infty} T_{\\pi'}^n v_\\pi = v_{\\pi'}"
const P_CONTRACT = "|(Tu)(s) - (Tv)(s)| \\le \\max_a\\, \\gamma \\sum_{s', r} p(s', r \\mid s, a)\\, |u(s') - v(s')| \\le \\gamma \\lVert u - v \\rVert_\\infty"
const P_STOP = "\\lVert v_{k+1} - v_* \\rVert_\\infty \\le \\gamma \\lVert v_k - v_* \\rVert_\\infty \\le \\gamma \\big( \\lVert v_k - v_{k+1} \\rVert_\\infty + \\lVert v_{k+1} - v_* \\rVert_\\infty \\big)"
const P_GS = "|v^{+}(s_i) - v_*(s_i)| \\le \\gamma \\max\\Big( \\max_{j < i} |v^{+}(s_j) - v_*(s_j)|,\\; \\max_{j \\ge i} |v(s_j) - v_*(s_j)| \\Big) \\le \\gamma \\varepsilon"
const P_LOSS1 = "v_* - v_\\pi = (T v_* - T v) + (T_\\pi v - T_\\pi v_\\pi)"
const P_LOSS2 = "\\begin{gathered} \\lVert v_* - v_\\pi \\rVert_\\infty \\le \\gamma \\varepsilon + \\gamma \\lVert v - v_\\pi \\rVert_\\infty \\\\[4pt] \\le \\gamma \\varepsilon + \\gamma \\big( \\varepsilon + \\lVert v_* - v_\\pi \\rVert_\\infty \\big) \\end{gathered}"

const DynamicProgrammingPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Suppose the map is known, and so is the chance that the wheels slip. Then nothing has to be learned by trial. The
                    best policy can be computed from the Bellman equations. Dynamic programming does this by keeping a value for every
                    state and improving all of them in sweeps. Few robots have such a complete model, but the two steps used here,
                    evaluating a policy and making it greedy, reappear in almost every learning algorithm on this site.
                </p>}
                ko={<p>
                    지도를 알고 바퀴가 미끄러질 확률도 안다고 하자. 그러면 시행착오로 배울 것이 없다. Bellman equation에서 가장 좋은 정책을
                    계산하면 된다. Dynamic programming은 모든 상태의 value를 저장해 두고 sweep을 되풀이하며 한꺼번에 고친다. 이렇게 완전한
                    모델을 가진 로봇은 드물다. 그래도 정책을 평가하는 단계와 정책을 greedy하게 바꾸는 단계는 이 사이트의 학습 알고리즘
                    대부분에 다시 나온다.
                </p>}
            />

            <h2>{t("Policy Improvement", "Policy improvement")}</h2>
            <T
                en={<>
                    <p>
                        The value function of a policy tells how to improve it. In each state, look one step ahead with the model and
                        choose the action with the largest value:
                    </p>
                    <BlockMath math={IMPROVE}/>
                    <Terms items={[
                        ["\\pi, \\pi'", "current policy and the greedy policy built from its values"],
                        ["v_\\pi, q_\\pi", "state and action values of the current policy"],
                        ["p(s', r \\mid s, a)", "known model: probability of next state s′ and reward r"],
                        ["\\gamma", "discount factor, below 1 on this page"],
                    ]}/>
                    <p>
                        The value <InlineMath math="q_\pi"/> assumes that only the first action changes and that{" "}
                        <InlineMath math="\pi"/> is followed afterwards. The new policy deviates at <em>every</em> step. The policy
                        improvement theorem says that this can only help:
                    </p>
                    <BlockMath math={IMPROVED}/>
                    <Terms items={[
                        ["q_\\pi(s, \\pi'(s))", "value of one step of π′ followed by π"],
                        ["v_\\pi, v_{\\pi'}", "values of the old and the new policy"],
                    ]}/>
                    <p>
                        If the greedy policy is no better than <InlineMath math="\pi"/>, then{" "}
                        <InlineMath math="v_\pi(s) = \max_a q_\pi(s, a)"/> in every state. That is the Bellman optimality equation, so{" "}
                        <InlineMath math="\pi"/> is already optimal.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책의 value function을 알면 그 정책을 어떻게 고칠지도 알 수 있다. 상태마다 모델로 한 스텝 앞을 내다보고 value가 가장 큰
                        행동을 고른다.
                    </p>
                    <BlockMath math={IMPROVE}/>
                    <Terms items={[
                        ["\\pi, \\pi'", "현재 정책과, 그 value로 만든 greedy policy"],
                        ["v_\\pi, q_\\pi", "현재 정책의 state value와 action value"],
                        ["p(s', r \\mid s, a)", "알고 있는 모델. 다음 상태가 s′이고 보상이 r일 확률"],
                        ["\\gamma", "discount factor. 이 페이지에서는 1보다 작다"],
                    ]}/>
                    <p>
                        <InlineMath math="q_\pi"/>는 첫 행동만 바꾸고 그 뒤로는 <InlineMath math="\pi"/>를 따를 때의 value다. 새 정책은{" "}
                        <em>모든</em> 스텝에서 다르게 행동한다. 그래도 나빠지지 않는다는 것이 policy improvement theorem이다.
                    </p>
                    <BlockMath math={IMPROVED}/>
                    <Terms items={[
                        ["q_\\pi(s, \\pi'(s))", "한 스텝만 π′로 행동하고 그 뒤로 π를 따를 때의 value"],
                        ["v_\\pi, v_{\\pi'}", "옛 정책과 새 정책의 value"],
                    ]}/>
                    <p>
                        Greedy policy가 <InlineMath math="\pi"/>보다 나아지지 않았다면 모든 상태에서{" "}
                        <InlineMath math="v_\pi(s) = \max_a q_\pi(s, a)"/>이다. 이 식이 바로 Bellman optimality equation이므로{" "}
                        <InlineMath math="\pi"/>는 이미 최적이다.
                    </p>
                </>}
            />
            <Proof title={t("Proof of the policy improvement theorem", "policy improvement theorem의 증명")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> Finite MDP, <InlineMath math="0 \le \gamma < 1"/>. Inequalities between value
                            vectors hold in every state.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Let <InlineMath math="(T_\pi v)(s) = \sum_{s', r} p(s', r \mid s, \pi(s))[r + \gamma v(s')]"/>{" "}
                            be one backup under <InlineMath math="\pi"/>. Its weights are non-negative and sum to at most{" "}
                            <InlineMath math="\gamma"/>, so it preserves order and is a contraction:
                        </p>
                        <BlockMath math={P_MONO}/>
                        <Terms items={[
                            ["T_\\pi", <>Bellman expectation operator of the policy π; its only fixed point is <InlineMath math="v_\pi"/></>],
                            ["u, v", "two value vectors"],
                            ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The assumption <InlineMath math="q_\pi(s, \pi'(s)) \ge v_\pi(s)"/> reads{" "}
                            <InlineMath math="T_{\pi'} v_\pi \ge v_\pi"/>. Apply <InlineMath math="T_{\pi'}"/> to both sides again and
                            again. The order is preserved each time:
                        </p>
                        <BlockMath math={P_CHAIN}/>
                        <Terms items={[
                            ["T_{\\pi'}^n v_\\pi", "value of following π′ for n steps and π afterwards"],
                            ["v_\\pi, v_{\\pi'}", "values of the old and the new policy"],
                            ["\\lim", <>exists and equals <InlineMath math="v_{\pi'}"/>, because <InlineMath math="T_{\pi'}"/> is a contraction</>],
                        ]}/>
                        <p>
                            The chain starts at <InlineMath math="v_\pi"/> and ends at <InlineMath math="v_{\pi'}"/>, which proves the
                            claim. If the first inequality is strict in some state, then <InlineMath math="v_{\pi'}"/> is strictly larger
                            there. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> 유한 MDP이고 <InlineMath math="0 \le \gamma < 1"/>이다. Value vector 사이의 부등식은 모든
                            상태에서 성립한다는 뜻이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="\pi"/>로 하는 backup을{" "}
                            <InlineMath math="(T_\pi v)(s) = \sum_{s', r} p(s', r \mid s, \pi(s))[r + \gamma v(s')]"/>로 쓴다. 가중치가
                            음수가 아니고 합이 <InlineMath math="\gamma"/>를 넘지 않으므로, 대소 관계를 보존하고 거리를 줄인다.
                        </p>
                        <BlockMath math={P_MONO}/>
                        <Terms items={[
                            ["T_\\pi", <>정책 π의 Bellman expectation operator. Fixed point는 <InlineMath math="v_\pi"/> 하나뿐이다</>],
                            ["u, v", "두 value vector"],
                            ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 가정 <InlineMath math="q_\pi(s, \pi'(s)) \ge v_\pi(s)"/>는{" "}
                            <InlineMath math="T_{\pi'} v_\pi \ge v_\pi"/>와 같은 말이다. 양변에 <InlineMath math="T_{\pi'}"/>를 거듭 적용한다.
                            적용할 때마다 대소 관계가 보존된다.
                        </p>
                        <BlockMath math={P_CHAIN}/>
                        <Terms items={[
                            ["T_{\\pi'}^n v_\\pi", "n 스텝 동안 π′를 따르고 그 뒤로 π를 따를 때의 value"],
                            ["v_\\pi, v_{\\pi'}", "옛 정책과 새 정책의 value"],
                            ["\\lim", <><InlineMath math="T_{\pi'}"/>가 contraction이므로 극한이 있고 그 값은 <InlineMath math="v_{\pi'}"/>다</>],
                        ]}/>
                        <p>
                            부등식의 왼쪽 끝이 <InlineMath math="v_\pi"/>, 오른쪽 끝이 <InlineMath math="v_{\pi'}"/>이므로 정리가 성립한다.
                            어떤 상태에서 첫 부등식이 등호 없이 성립하면 그 상태의 <InlineMath math="v_{\pi'}"/>도 더 크다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Policy Iteration", "Policy iteration")}</h2>
            <T
                en={<>
                    <p>Alternate the two steps until the policy stops changing (Howard, 1960):</p>
                    <BlockMath math={PI_CHAIN}/>
                    <Terms items={[
                        ["\\pi_0", "any initial policy"],
                        ["v_{\\pi_k}", "exact values of the k-th policy, from the linear system or from many sweeps"],
                        ["\\pi_{k+1}", "greedy policy for those values"],
                        ["\\pi_*", "optimal policy"],
                    ]}/>
                    <p>
                        With exact evaluation each round either improves the policy strictly in some state or stops at an optimal one. There
                        are only <InlineMath math="|A|^{|S|}"/> deterministic policies and none can come back, so the procedure ends
                        after finitely many rounds. In practice it takes few: 10 greedy steps on the maze below. For a fixed{" "}
                        <InlineMath math="\gamma"/> the number of rounds is bounded by a polynomial in <InlineMath math="|S|"/> and{" "}
                        <InlineMath math="|A|"/> (Ye, 2011).
                    </p>
                </>}
                ko={<>
                    <p>정책이 더 바뀌지 않을 때까지 두 단계를 번갈아 한다(Howard, 1960).</p>
                    <BlockMath math={PI_CHAIN}/>
                    <Terms items={[
                        ["\\pi_0", "임의의 초기 정책"],
                        ["v_{\\pi_k}", "k번째 정책의 정확한 value. 연립방정식을 풀거나 sweep을 많이 해서 구한다"],
                        ["\\pi_{k+1}", "그 value에 대한 greedy policy"],
                        ["\\pi_*", "optimal policy"],
                    ]}/>
                    <p>
                        평가가 정확하면, 매 라운드에서 정책은 적어도 한 상태에서 더 좋아지거나 optimal policy에서 멈춘다. Deterministic policy는{" "}
                        <InlineMath math="|A|^{|S|}"/>개뿐이고 같은 정책이 다시 나올 수 없으므로 유한한 라운드 안에 끝난다. 실제로는 몇
                        라운드 걸리지 않는다. 아래 미로에서는 greedy 단계 10번으로 끝난다. <InlineMath math="\gamma"/>를 고정하면 라운드 수는{" "}
                        <InlineMath math="|S|"/>와 <InlineMath math="|A|"/>의 다항식을 넘지 않는다(Ye, 2011).
                    </p>
                </>}
            />

            <h2>{t("Value Iteration", "Value iteration")}</h2>
            <T
                en={<>
                    <p>
                        Evaluating a policy exactly is wasteful if the next greedy step replaces it anyway. Value iteration skips the
                        policy and applies the right-hand side of the optimality equation directly:
                    </p>
                    <BlockMath math={VI}/>
                    <Terms items={[
                        ["v_k", <>values after k sweeps, starting from any <InlineMath math="v_0"/></>],
                        ["T", <>Bellman optimality operator; its only fixed point is <InlineMath math="v_*"/></>],
                        ["\\max_a", "greedy step and one evaluation backup in a single operation"],
                        ["p(s', r \\mid s, a), \\gamma", "model and discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="T"/> shrinks every distance by the factor <InlineMath math="\gamma"/>, which gives a bound that
                        can be computed in advance, and one that uses only quantities the algorithm has at hand:
                    </p>
                    <BlockMath math={VI_BOUND}/>
                    <Terms items={[
                        ["\\lVert v_k - v_* \\rVert_\\infty", "largest error in any state after k sweeps"],
                        ["\\lVert v_{k+1} - v_k \\rVert_\\infty", "largest change in the last sweep"],
                        ["\\gamma/(1 - \\gamma)", "factor between the two: 19 for γ = 0.95, 99 for γ = 0.99"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        다음 greedy 단계에서 곧 바뀔 정책을 정확히 평가하는 것은 낭비다. Value iteration은 정책을 따로 두지 않고 optimality equation의
                        우변을 바로 적용한다.
                    </p>
                    <BlockMath math={VI}/>
                    <Terms items={[
                        ["v_k", <>임의의 <InlineMath math="v_0"/>에서 시작해 sweep을 k번 한 뒤의 value</>],
                        ["T", <>Bellman optimality operator. Fixed point는 <InlineMath math="v_*"/> 하나뿐이다</>],
                        ["\\max_a", "Greedy 단계와 evaluation backup 한 번을 동시에 한다"],
                        ["p(s', r \\mid s, a), \\gamma", "모델과 discount factor"],
                    ]}/>
                    <p>
                        <InlineMath math="T"/>는 모든 거리를 <InlineMath math="\gamma"/>배 이하로 줄인다. 그래서 미리 계산할 수 있는 한계와,
                        알고리즘이 이미 아는 양만으로 계산하는 한계를 얻는다.
                    </p>
                    <BlockMath math={VI_BOUND}/>
                    <Terms items={[
                        ["\\lVert v_k - v_* \\rVert_\\infty", "sweep을 k번 한 뒤, 모든 상태 가운데 가장 큰 오차"],
                        ["\\lVert v_{k+1} - v_k \\rVert_\\infty", "마지막 sweep에서 가장 크게 바뀐 양"],
                        ["\\gamma/(1 - \\gamma)", "둘 사이의 배율. γ = 0.95이면 19, γ = 0.99이면 99다"],
                    ]}/>
                </>}
            />
            <Proof title={t("Contraction and the two error bounds", "contraction과 두 오차 한계")}>
                <T
                    en={<>
                        <p>
                            <strong>Step 1.</strong> For any two vectors, <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>,
                            and the rewards cancel in the difference:
                        </p>
                        <BlockMath math={P_CONTRACT}/>
                        <Terms items={[
                            ["u, v", "two arbitrary value vectors, equal to 0 in terminal states"],
                            ["T", "Bellman optimality operator"],
                            ["p(s', r \\mid s, a)", "probabilities, which sum to 1"],
                            ["\\gamma", "discount factor, below 1"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Put <InlineMath math="u = v_{k}"/> and <InlineMath math="v = v_* = T v_*"/>. Each sweep
                            multiplies the error by at most <InlineMath math="\gamma"/>, which gives the first bound by induction.
                        </p>
                        <p><strong>Step 3.</strong> For the second bound add the triangle inequality:</p>
                        <BlockMath math={P_STOP}/>
                        <Terms items={[
                            ["v_k, v_{k+1}", "values before and after a sweep"],
                            ["v_*", "optimal values"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            Move the last term to the left and divide by <InlineMath math="1 - \gamma"/>.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>1단계.</strong> 임의의 두 벡터에서{" "}
                            <InlineMath math="|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|"/>이고, 차이를 구하면 보상은 지워진다.
                        </p>
                        <BlockMath math={P_CONTRACT}/>
                        <Terms items={[
                            ["u, v", "terminal state에서 0인 임의의 두 value vector"],
                            ["T", "Bellman optimality operator"],
                            ["p(s', r \\mid s, a)", "합이 1인 확률"],
                            ["\\gamma", "1보다 작은 discount factor"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="u = v_{k}"/>, <InlineMath math="v = v_* = T v_*"/>를 넣는다. Sweep마다
                            오차가 <InlineMath math="\gamma"/>배 이하가 되므로 귀납법으로 첫째 한계를 얻는다.
                        </p>
                        <p><strong>3단계.</strong> 둘째 한계에는 삼각 부등식을 쓴다.</p>
                        <BlockMath math={P_STOP}/>
                        <Terms items={[
                            ["v_k, v_{k+1}", "sweep 전과 후의 value"],
                            ["v_*", "optimal value"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            마지막 항을 왼쪽으로 옮기고 <InlineMath math="1 - \gamma"/>로 나눈다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Modified Policy Iteration and In-Place Sweeps", "Modified policy iteration과 in-place sweep")}</h2>
            <T
                en={<>
                    <p>
                        A greedy backup evaluates all <InlineMath math="|A|"/> actions, an evaluation backup only the chosen one. Modified
                        policy iteration (Puterman &amp; Shin, 1978) replaces part of the greedy backups by evaluation backups. After each greedy sweep it
                        runs <InlineMath math="m"/> evaluation sweeps, without waiting for convergence:
                    </p>
                    <BlockMath math={MPI}/>
                    <Terms items={[
                        ["m", <><strong>new parameter</strong>: number of extra evaluation sweeps; 0 is value iteration and m → ∞ is policy iteration</>],
                        ["\\pi_{k+1}", "greedy policy for the current values"],
                        ["T_\\pi", "one evaluation sweep under π"],
                        ["v_k", "values after round k"],
                        ["p(s', r \\mid s, \\pi(s)), \\gamma", "model for the action of the policy, and discount factor"],
                    ]}/>
                    <p>
                        It converges to <InlineMath math="v_*"/> for every <InlineMath math="m"/>. The second improvement concerns how the values are stored. The sweeps above compute a new vector from the old one, so a value written early in the sweep is not
                        used until the next. <strong>Gauss-Seidel</strong> value iteration keeps one vector and overwrites it:
                    </p>
                    <BlockMath math={GS}/>
                    <Terms items={[
                        ["v(s')", <><strong>changed term</strong>: already the new value if s′ came earlier in the sweep</>],
                        ["s_1, \\ldots, s_n", "the states in the order in which the sweep visits them"],
                        ["p(s', r \\mid s, a), \\gamma", "model and discount factor"],
                    ]}/>
                    <p>
                        The factor <InlineMath math="\gamma"/> per sweep is still guaranteed, and the order now matters. Visiting states
                        near the goal first carries the goal reward through many states in a single sweep. Dijkstra's algorithm is the
                        extreme case for deterministic shortest paths: with the right order, one pass is enough.
                    </p>
                </>}
                ko={<>
                    <p>
                        Greedy backup은 행동 <InlineMath math="|A|"/>개를 모두 계산하고, evaluation backup은 고른 행동 하나만 계산한다. modified policy
                        iteration(Puterman &amp; Shin, 1978)은 값싼 evaluation backup에 일을 나눠 맡긴다. Greedy sweep을 한 번 할 때마다 evaluation sweep을 <InlineMath math="m"/>번 하고, 수렴할 때까지 기다리지 않는다.
                    </p>
                    <BlockMath math={MPI}/>
                    <Terms items={[
                        ["m", <><strong>새로 추가된 파라미터</strong>. 추가로 하는 evaluation sweep의 수. 0이면 value iteration이고 m → ∞이면 policy iteration이다</>],
                        ["\\pi_{k+1}", "현재 value에 대한 greedy policy"],
                        ["T_\\pi", "π로 하는 evaluation sweep 한 번"],
                        ["v_k", "k번째 라운드가 끝난 뒤의 value"],
                        ["p(s', r \\mid s, \\pi(s)), \\gamma", "정책이 고른 행동의 모델과 discount factor"],
                    ]}/>
                    <p>
                        어떤 <InlineMath math="m"/>을 써도 <InlineMath math="v_*"/>로 수렴한다. 다른 개선은 저장 방법을 바꾸는 것이다. 위의
                        sweep은 옛 벡터를 읽어 새 벡터를 만든다. 그래서 sweep 초반에 구한 값도 다음 sweep에서야 쓰인다.{" "}
                        <strong>Gauss-Seidel</strong> value iteration은 벡터 하나만 두고 그 자리에 덮어쓴다.
                    </p>
                    <BlockMath math={GS}/>
                    <Terms items={[
                        ["v(s')", <><strong>달라진 항</strong>. s′를 이번 sweep에서 먼저 방문했다면 이미 새 값이다</>],
                        ["s_1, \\ldots, s_n", "sweep이 상태를 방문하는 순서"],
                        ["p(s', r \\mid s, a), \\gamma", "모델과 discount factor"],
                    ]}/>
                    <p>
                        Sweep마다 오차가 <InlineMath math="\gamma"/>배 이하가 된다는 보장은 그대로이고, 이제 방문 순서가 중요해진다. 목표에
                        가까운 상태를 먼저 방문하면 목표의 보상이 sweep 한 번에 여러 상태를 거쳐 전해진다. Deterministic한 최단 경로 문제에서는
                        Dijkstra 알고리즘이 극단적인 예다. 순서를 맞게 정하면 한 번만 훑어도 된다.
                    </p>
                </>}
            />
            <Proof title={t("Convergence of both variants", "두 변형의 수렴")}>
                <T
                    en={<>
                        <p>
                            <strong>Gauss-Seidel.</strong> Let <InlineMath math="\varepsilon = \lVert v - v_* \rVert_\infty"/> before the
                            sweep and <InlineMath math="v^+"/> the values after it. The backup of <InlineMath math="s_i"/> reads new values
                            for earlier states and old values for the rest. By the contraction argument,
                        </p>
                        <BlockMath math={P_GS}/>
                        <Terms items={[
                            ["s_i", "i-th state in the sweep"],
                            ["v^{+}, v", "values after and before the sweep"],
                            ["v_*", "optimal values"],
                            ["\\varepsilon", "largest error before the sweep"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            where the last step is induction on <InlineMath math="i"/>: the errors of earlier states are at most{" "}
                            <InlineMath math="\gamma\varepsilon \le \varepsilon"/>. One sweep therefore reduces the error by the factor{" "}
                            <InlineMath math="\gamma"/>, in any order.
                        </p>
                        <p>
                            <strong>Modified policy iteration, step 1.</strong> Suppose first that <InlineMath math="T v_0 \ge v_0"/>. Since{" "}
                            <InlineMath math="T_{\pi_1} v_0 = T v_0 \ge v_0"/>, the order-preserving operator{" "}
                            <InlineMath math="T_{\pi_1}"/> gives an increasing sequence, so{" "}
                            <InlineMath math="v_1 = T_{\pi_1}^{m+1} v_0 \ge T v_0"/>. It also gives{" "}
                            <InlineMath math="T v_1 \ge T_{\pi_1} v_1 \ge v_1"/>, so the condition holds again in the next round.
                        </p>
                        <p>
                            <strong>Step 2.</strong> By induction <InlineMath math="T^k v_0 \le v_k \le v_*"/>. The upper bound holds because{" "}
                            <InlineMath math="T_\pi v \le T v \le T v_* = v_*"/> whenever <InlineMath math="v \le v_*"/>, and{" "}
                            <InlineMath math="T v_0 \ge v_0"/> implies <InlineMath math="v_0 \le v_*"/>. The left side converges to{" "}
                            <InlineMath math="v_*"/>, hence so does <InlineMath math="v_k"/>.
                        </p>
                        <p>
                            <strong>Step 3.</strong> For any other <InlineMath math="v_0"/>, subtract a constant <InlineMath math="c"/> from
                            the value of every state. Assume for this step that no episode ends. Then the greedy actions stay the same,{" "}
                            <InlineMath math="T(v_0 - c) = T v_0 - \gamma c \ge v_0 - c"/> for a large enough <InlineMath math="c"/>, and the
                            two runs differ by a multiple of <InlineMath math="c"/> that shrinks by <InlineMath math="\gamma"/> per sweep. A
                            task with terminal states becomes one of this kind if each terminal state is replaced by a state that loops
                            onto itself with reward 0 and starts at value 0. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>Gauss-Seidel.</strong> sweep 전의 오차를 <InlineMath math="\varepsilon = \lVert v - v_* \rVert_\infty"/>,
                            sweep 뒤의 value를 <InlineMath math="v^+"/>라고 하자. <InlineMath math="s_i"/>의 backup은 먼저 방문한 상태에서는 새
                            값을, 나머지에서는 옛 값을 읽는다. Contraction의 증명과 같은 방법으로 다음을 얻는다.
                        </p>
                        <BlockMath math={P_GS}/>
                        <Terms items={[
                            ["s_i", "sweep에서 i번째로 방문하는 상태"],
                            ["v^{+}, v", "sweep 뒤와 전의 value"],
                            ["v_*", "optimal value"],
                            ["\\varepsilon", "sweep 전의 가장 큰 오차"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            마지막 부등호는 <InlineMath math="i"/>에 대한 귀납법이다. 먼저 방문한 상태의 오차는{" "}
                            <InlineMath math="\gamma\varepsilon \le \varepsilon"/> 이하다. 따라서 순서와 상관없이 sweep 한 번에 오차가{" "}
                            <InlineMath math="\gamma"/>배 이하가 된다.
                        </p>
                        <p>
                            <strong>Modified policy iteration, 1단계.</strong> 먼저 <InlineMath math="T v_0 \ge v_0"/>이라고 가정한다.{" "}
                            <InlineMath math="T_{\pi_1} v_0 = T v_0 \ge v_0"/>이고 <InlineMath math="T_{\pi_1}"/>은 대소 관계를 보존하므로,
                            거듭 적용한 값은 계속 커진다. 그래서 <InlineMath math="v_1 = T_{\pi_1}^{m+1} v_0 \ge T v_0"/>이다. 또{" "}
                            <InlineMath math="T v_1 \ge T_{\pi_1} v_1 \ge v_1"/>이므로 다음 라운드에서도 같은 가정이 성립한다.
                        </p>
                        <p>
                            <strong>2단계.</strong> 귀납법으로 <InlineMath math="T^k v_0 \le v_k \le v_*"/>이다. 오른쪽 부등식은{" "}
                            <InlineMath math="v \le v_*"/>이면 <InlineMath math="T_\pi v \le T v \le T v_* = v_*"/>이고,{" "}
                            <InlineMath math="T v_0 \ge v_0"/>이면 <InlineMath math="v_0 \le v_*"/>이기 때문에 성립한다. 왼쪽이{" "}
                            <InlineMath math="v_*"/>로 수렴하므로 <InlineMath math="v_k"/>도 수렴한다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 다른 <InlineMath math="v_0"/>에서는 모든 상태의 값에서 상수 <InlineMath math="c"/>를
                            뺀다. 이 단계에서는 episode가 끝나지 않는다고 가정한다. 그러면 greedy 행동은 그대로이고, <InlineMath math="c"/>가
                            충분히 크면 <InlineMath math="T(v_0 - c) = T v_0 - \gamma c \ge v_0 - c"/>이다. 두 실행의 차이는{" "}
                            <InlineMath math="c"/>의 상수배이고 sweep마다 <InlineMath math="\gamma"/>배로 줄어든다. Terminal state가 있는 과제는 각
                            terminal state를, 보상 0으로 자기 자신에게 돌아오고 값이 0에서 시작하는 상태로 바꾸면 이 경우가 된다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Greedy Policies from Approximate Values", "Approximate value로 만든 greedy policy")}</h2>
            <T
                en={<>
                    <p>
                        A planner stops before the values are exact, and a learning agent never has exact values. How bad can the policy be
                        that acts greedily on an approximation <InlineMath math="v"/>? For{" "}
                        <InlineMath math="\gamma < 1"/> (Singh &amp; Yee, 1994):
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["v", "approximate values, from any source"],
                        ["\\pi", "greedy policy for v, computed with the exact model"],
                        ["v_\\pi", "what this policy really earns"],
                        ["v_*", "optimal values"],
                        ["2\\gamma/(1 - \\gamma)", "amplification of the error: 38 for γ = 0.95, 198 for γ = 0.99"],
                        ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                    ]}/>
                    <p>
                        The factor grows with the horizon because a small mistake can be repeated at every step. The bound covers the worst
                        case. Only the order of the action values matters for the greedy choice, so on a finite MDP the policy becomes
                        exactly optimal once the error is smaller than half the gap between the best and the second best action. On the maze
                        in the demo, value iteration has the optimal policy after 30 of its 63 sweeps, when the largest error is
                        still 0.15.
                    </p>
                </>}
                ko={<>
                    <p>
                        Planning에서는 value가 정확해지기 전에 멈추고, 학습하는 agent는 정확한 value를 가져 본 적이 없다. 근사값{" "}
                        <InlineMath math="v"/>에 대해 greedy하게 행동하는 정책은 얼마나 나쁠 수 있을까? <InlineMath math="\gamma < 1"/>이면
                        다음이 성립한다(Singh &amp; Yee, 1994).
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["v", "어떤 방법으로든 얻은 approximate value"],
                        ["\\pi", "정확한 모델로 계산한, v에 대한 greedy policy"],
                        ["v_\\pi", "이 정책이 실제로 얻는 value"],
                        ["v_*", "optimal value"],
                        ["2\\gamma/(1 - \\gamma)", "오차가 커지는 배율. γ = 0.95이면 38, γ = 0.99이면 198이다"],
                        ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                    ]}/>
                    <p>
                        작은 실수가 매 스텝 되풀이될 수 있으므로 멀리 내다볼수록 배율이 커진다. 이 한계는 최악의 경우를 다룬다. Greedy
                        선택에는 action value의 순서만 중요하다. 그래서 유한 MDP에서는 오차가 가장 좋은 행동과 그다음 행동의 value 차이의 절반보다
                        작아지면 정책이 정확히 최적이 된다. 데모의 미로에서는 value iteration의 sweep 63번 가운데 30번째에 이미 optimal policy가
                        나온다. 그때 가장 큰 오차는 아직 0.15다.
                    </p>
                </>}
            />
            <Proof title={t("Proof of the loss bound", "손실 한계의 증명")}>
                <T
                    en={<>
                        <p>
                            Let <InlineMath math="\varepsilon = \lVert v - v_* \rVert_\infty"/>. Since <InlineMath math="\pi"/> is greedy for{" "}
                            <InlineMath math="v"/>, <InlineMath math="T_\pi v = T v"/>.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Use the fixed points <InlineMath math="v_* = T v_*"/> and{" "}
                            <InlineMath math="v_\pi = T_\pi v_\pi"/>, then add and subtract <InlineMath math="T v = T_\pi v"/>:
                        </p>
                        <BlockMath math={P_LOSS1}/>
                        <Terms items={[
                            ["T, T_\\pi", "optimality operator and expectation operator of π"],
                            ["v", "approximate values"],
                            ["v_*, v_\\pi", "optimal values and values of the greedy policy"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Both operators are contractions with factor <InlineMath math="\gamma"/>. Then use the
                            triangle inequality:
                        </p>
                        <BlockMath math={P_LOSS2}/>
                        <Terms items={[
                            ["\\varepsilon", "error of the approximate values"],
                            ["v_* - v_\\pi", "loss of the greedy policy, on both sides"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> Collect the loss on the left:{" "}
                            <InlineMath math="(1 - \gamma) \lVert v_* - v_\pi \rVert_\infty \le 2\gamma\varepsilon"/>.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="\varepsilon = \lVert v - v_* \rVert_\infty"/>라고 하자. <InlineMath math="\pi"/>가{" "}
                            <InlineMath math="v"/>에 대해 greedy하므로 <InlineMath math="T_\pi v = T v"/>이다.
                        </p>
                        <p>
                            <strong>1단계.</strong> Fixed point <InlineMath math="v_* = T v_*"/>와 <InlineMath math="v_\pi = T_\pi v_\pi"/>를
                            넣고 <InlineMath math="T v = T_\pi v"/>를 더하고 뺀다.
                        </p>
                        <BlockMath math={P_LOSS1}/>
                        <Terms items={[
                            ["T, T_\\pi", "optimality operator와 π의 expectation operator"],
                            ["v", "approximate value"],
                            ["v_*, v_\\pi", "optimal value와 greedy policy의 value"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 두 operator는 모두 거리를 <InlineMath math="\gamma"/>배 이하로 줄인다. 이어서 삼각 부등식을
                            쓴다.
                        </p>
                        <BlockMath math={P_LOSS2}/>
                        <Terms items={[
                            ["\\varepsilon", "approximate value의 오차"],
                            ["v_* - v_\\pi", "greedy policy의 손실. 부등식 양쪽에 나온다"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 손실을 왼쪽으로 모으면{" "}
                            <InlineMath math="(1 - \gamma) \lVert v_* - v_\pi \rVert_\infty \le 2\gamma\varepsilon"/>이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<>
                    <p>
                        Count one evaluation of <InlineMath math="\sum p\,[r + \gamma v]"/> for one state and one action as a backup. A greedy
                        sweep costs <InlineMath math="|S||A|"/> backups, an evaluation sweep <InlineMath math="|S|"/>. The last three columns
                        are measured on the maze with the default settings of the demo (<InlineMath math="\gamma = 0.95"/>, slip 0.2, stop at
                        a change of <InlineMath math="10^{-6}"/>).
                    </p>
                    <table>
                        <thead><tr><th>Method</th><th>Guaranteed error reduction</th><th>Greedy sweeps</th><th>All sweeps</th><th>Backups</th></tr></thead>
                        <tbody>
                        <tr><td>Value iteration</td><td>γ per sweep</td><td>63</td><td>63</td><td>8820</td></tr>
                        <tr><td>Gauss-Seidel</td><td>γ per sweep</td><td>44</td><td>44</td><td>6160</td></tr>
                        <tr><td>Gauss-Seidel, reverse order</td><td>γ per sweep</td><td>40</td><td>40</td><td>5600</td></tr>
                        <tr><td>Modified, m = 5</td><td>converges for every m</td><td>17</td><td>95</td><td>5110</td></tr>
                        <tr><td>Policy iteration</td><td>finite number of rounds</td><td>10</td><td>638</td><td>23380</td></tr>
                        </tbody>
                    </table>
                    <p>
                        Policy iteration needs the most backups here because our engine evaluates each policy by sweeps to the same tolerance. With a linear
                        solver a round costs <InlineMath math="O(|S|^3)"/> instead, which is attractive for small state sets and for{" "}
                        <InlineMath math="\gamma"/> close to 1. All methods need the full model and a table over all states. The number of
                        states grows exponentially with the number of state variables, and Bellman named this the curse of
                        dimensionality.
                    </p>
                </>}
                ko={<>
                    <p>
                        상태 하나와 행동 하나에서 <InlineMath math="\sum p\,[r + \gamma v]"/>를 계산하는 것을 backup 한 번으로 센다. Greedy
                        sweep은 backup <InlineMath math="|S||A|"/>번, evaluation sweep은 <InlineMath math="|S|"/>번이다. 오른쪽 세 열은 데모의 기본
                        설정으로 미로에서 잰 값이다(<InlineMath math="\gamma = 0.95"/>, slip 0.2, 변화가{" "}
                        <InlineMath math="10^{-6}"/> 이하이면 정지).
                    </p>
                    <table>
                        <thead><tr><th>방법</th><th>보장되는 오차 감소</th><th>greedy sweep</th><th>전체 sweep</th><th>backup</th></tr></thead>
                        <tbody>
                        <tr><td>Value iteration</td><td>sweep마다 γ배</td><td>63</td><td>63</td><td>8820</td></tr>
                        <tr><td>Gauss-Seidel</td><td>sweep마다 γ배</td><td>44</td><td>44</td><td>6160</td></tr>
                        <tr><td>Gauss-Seidel, 역순</td><td>sweep마다 γ배</td><td>40</td><td>40</td><td>5600</td></tr>
                        <tr><td>Modified, m = 5</td><td>모든 m에서 수렴</td><td>17</td><td>95</td><td>5110</td></tr>
                        <tr><td>Policy iteration</td><td>유한한 라운드 안에 종료</td><td>10</td><td>638</td><td>23380</td></tr>
                        </tbody>
                    </table>
                    <p>
                        여기서 policy iteration이 불리해 보이는 것은, 이 엔진이 정책마다 같은 허용 오차까지 sweep으로 평가하기 때문이다.
                        연립방정식을 풀면 한 라운드가 <InlineMath math="O(|S|^3)"/>이다. 상태가 적거나 <InlineMath math="\gamma"/>가 1에
                        가까울 때는 이쪽이 낫다. 모든 방법에 완전한 모델과 전체 상태의 표가 필요하다. 상태의 수는 상태 변수의 개수에 따라
                        지수적으로 늘어난다. Bellman은 이것을 curse of dimensionality라고 불렀다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    One loop covers all the methods. The number <InlineMath math="m"/> of evaluation sweeps after a greedy sweep selects
                    the method.
                </p>}
                ko={<p>
                    반복문 하나로 모든 방법을 쓸 수 있다. Greedy sweep 뒤에 하는 evaluation sweep의 수 <InlineMath math="m"/>이 방법을 정한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>The greedy sweep computes the new policy and performs <InlineMath math="v \leftarrow Tv"/> at the same time. The
                        value of a terminal state is 0.</li>
                    <li>Keep the current action when it is tied with the best. If ties are broken by rounding errors or at random, policy
                        iteration can alternate between equally good policies and never notice that it is done.</li>
                    <li>Stop when a greedy sweep moves no value by more than <code>tol</code>. The remaining error is at most{" "}
                        <InlineMath math="\gamma\,\mathrm{tol}/(1 - \gamma)"/>. An unchanged policy is a stopping rule only if the policy has
                        been evaluated accurately. In value iteration the greedy policy can stay the same for a few sweeps and change
                        later.</li>
                    <li>Evaluation sweeps improve the values of a fixed policy at <InlineMath math="1/|A|"/> of the cost.</li>
                </ol>}
                ko={<ol>
                    <li>Greedy sweep은 새 정책을 구하면서 <InlineMath math="v \leftarrow Tv"/>도 함께 한다. Terminal state의 value는 0이다.</li>
                    <li>지금 행동이 가장 좋은 행동과 동점이면 바꾸지 않는다. 동점을 반올림 오차나 난수로 정하면 policy iteration이 똑같이 좋은
                        정책 사이를 오가면서 끝난 줄 모를 수 있다.</li>
                    <li>Greedy sweep에서 어떤 값도 <code>tol</code>보다 크게 바뀌지 않으면 멈춘다. 남은 오차는{" "}
                        <InlineMath math="\gamma\,\mathrm{tol}/(1 - \gamma)"/> 이하다. 정책이 그대로라는 사실은 그 정책을 정확히 평가했을 때만
                        정지 조건이 된다. Value iteration에서는 greedy policy가 몇 sweep 동안 그대로 있다가 나중에 바뀌기도 한다.</li>
                    <li>Evaluation sweep은 고정된 정책의 value를 <InlineMath math="1/|A|"/>의 비용으로 개선한다.</li>
                </ol>}
            />

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Each step is one sweep. The horizontal axis counts backups, which allows a comparison between methods with cheap and expensive
                        sweeps. Finish a run, change <code>method</code>, and run again: the previous curve stays in the background. The arrows
                        are the greedy policy for the current values. The second chart shows the real loss of that policy and its bound.
                        Both charts use a logarithmic scale and draw everything below <InlineMath math="10^{-6}"/> at −6.
                    </p>
                    <ul>
                        <li>On the maze, value iteration finds the optimal policy after about half of its sweeps. The loss drops to −6 while the
                            value error is still visible.</li>
                        <li><code>modified</code> needs more sweeps than <code>value_iteration</code> but fewer backups.{" "}
                            <code>eval_sweeps</code> 20 is already too many here.</li>
                        <li>Choose the open map, <code>slip</code> 0, and <code>gauss_seidel</code>. The normal order takes 13 sweeps. With{" "}
                            <code>reverse</code> the sweep starts at the goal, and 2 are enough: one computes the values and one
                            confirms them.</li>
                        <li>On the cliff map compare <code>slip</code> 0 and 0.2. Without slip the path follows the edge. With slip, the
                            arrows next to the cliff point away from it.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        한 프레임이 sweep 한 번이다. 가로축은 backup의 수라서 sweep의 비용이 다른 방법끼리도 비교할 수 있다. 실행을
                        끝낸 뒤 <code>method</code>를 바꿔 다시 실행하면 직전 곡선이 옅게 남는다. 화살표는 현재 value에 대한 greedy policy다. 둘째
                        그래프는 그 정책의 실제 손실과 이론의 한계다. 두 그래프 모두 로그 눈금이고, <InlineMath math="10^{-6}"/>보다 작은 값은
                        −6에 그린다.
                    </p>
                    <ul>
                        <li>미로에서 value iteration은 sweep을 절반쯤 했을 때 optimal policy를 찾는다. Value의 오차가 아직 남아 있는데도 손실은
                            −6으로 떨어진다.</li>
                        <li><code>modified</code>는 <code>value_iteration</code>보다 sweep은 많지만 backup은 적다. 여기서{" "}
                            <code>eval_sweeps</code> 20은 너무 많다.</li>
                        <li>open 지도에서 <code>slip</code>을 0으로, <code>method</code>를 <code>gauss_seidel</code>로 바꾼 경우다. 기본 순서로는
                            sweep이 13번 필요하다. <code>reverse</code>를 켜면 목표 쪽 상태를 먼저 방문하므로 2번이면 된다. 한 번은 value를
                            계산하고 한 번은 더 바뀌지 않는다는 것을 확인한다.</li>
                        <li>cliff 지도에서 <code>slip</code> 0과 0.2를 비교한 경우다. 미끄러지지 않으면 절벽을 따라가고, 미끄러지면 절벽 옆의
                            화살표가 절벽 반대쪽을 가리킨다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="dynamic_programming" fps={10} editableGrid
                label={t("Planning on a grid world", "grid world에서의 planning")}
                xLabel={{en: "backups", ko: "backup"}}
                controls={[
                    {name: "grid", values: ["maze", "classic", "open", "cliff"]},
                    {name: "method", values: ["value_iteration", "gauss_seidel", "modified", "policy_iteration"]},
                    {name: "eval_sweeps", values: [1, 5, 20]},
                    {name: "reverse", values: [false, true]},
                    {name: "gamma", values: [0.9, 0.95, 0.99]},
                    {name: "slip", values: [0, 0.2, 0.4]},
                ]}
                charts={[
                    {
                        title: {en: "Largest value error (log10)", ko: "value의 가장 큰 오차 (log10)"},
                        series: [{metric: "log_error", label: {en: "error", ko: "오차"}}],
                    },
                    {
                        title: {en: "Loss of the greedy policy (log10)", ko: "greedy policy의 손실 (log10)"},
                        series: [
                            {metric: "log_loss", label: {en: "loss", ko: "손실"}},
                            {metric: "log_bound", label: {en: "bound", ko: "이론의 한계"}, dashed: true},
                        ],
                    },
                ]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <>
                        <ValueScene grid={grid} v={frame.arrays.v} exact={frame.arrays.best} arrows={frame.arrays.arrows}
                                    names={[t("current values", "현재 값"), t("optimal values", "optimal value")]}
                                    onToggleWall={onToggleWall}/>
                        <p className="text-xs text-muted text-center tabular-nums !my-1">
                            {t("sweeps", "sweep")} {frame.metrics.sweeps} · {t("greedy sweeps", "greedy sweep")} {frame.metrics.improvements} · backup{" "}
                            {frame.t}
                        </p>
                    </>
                )}
                hint={t("eval_sweeps applies to modified, reverse to gauss_seidel.",
                    "eval_sweeps는 modified에서만, reverse는 gauss_seidel에서만 쓰인다.")}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The tables of the MDP and the exact optimal values used for the error curves are in <code>common.py</code> and{" "}
                    <code>common.ts</code> next to these files.
                </p>}
                ko={<p>
                    MDP의 표와, 오차 곡선에 쓰는 정확한 optimal value 계산은 같은 디렉토리의 <code>common.py</code>와 <code>common.ts</code>에 있다.
                </p>}
            />
            <Source section="foundations" slug="dynamic_programming" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>R. A. Howard, <em>Dynamic Programming and Markov Processes</em>, MIT Press, 1960.</li>
                <li>
                    M. L. Puterman, M. C. Shin,{" "}
                    <a href="https://doi.org/10.1287/mnsc.24.11.1127" target="_blank" rel="noopener noreferrer">
                        <em>Modified Policy Iteration Algorithms for Discounted Markov Decision Problems</em></a>, Management Science
                    24(11), 1978.
                </li>
                <li>
                    S. P. Singh, R. C. Yee,{" "}
                    <a href="https://doi.org/10.1007/BF00993308" target="_blank" rel="noopener noreferrer">
                        <em>An Upper Bound on the Loss from Approximate Optimal-Value Functions</em></a>, Machine Learning 16, 1994.
                </li>
                <li>
                    Y. Ye,{" "}
                    <a href="https://doi.org/10.1287/moor.1110.0516" target="_blank" rel="noopener noreferrer">
                        <em>The Simplex and Policy-Iteration Methods Are Strongly Polynomial for the Markov Decision Problem with a Fixed
                            Discount Rate</em></a>, Mathematics of Operations Research 36(4), 2011.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. {t("Chapter 4.", "4장.")}
                </li>
            </ul>
        </>
    )
}

export default DynamicProgrammingPage
