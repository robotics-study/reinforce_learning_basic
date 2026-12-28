import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import {BackupFigure} from "../../components/lab/scenes_tabular";
import {useAlgoNav} from "../../libs/nav";

const TabularIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const link = (slug: string, text: string) => <a className="cursor-pointer" onClick={() => go(slug)}>{text}</a>
    return (
        <>
            <T
                en={<p>
                    Dynamic programming computes values by summing over all possible next states, so it needs the transition
                    probabilities. A robot in a new building does not have them. The methods in this section learn from the
                    transitions they experience. States and actions are few enough to keep one number for each in a table, so
                    everything about the learning rule can be studied without the errors of a neural network.
                </p>}
                ko={<p>
                    Dynamic programming은 가능한 다음 상태를 모두 더해 value를 구하므로 transition probability를 알아야 한다. 처음 가 보는 건물에 놓인 로봇은 그
                    확률을 모른다. 이 대분류의 방법들은 직접 겪은 transition에서 배운다. 상태와 행동이 적어서 값을 하나씩 표에 적을 수 있는 문제만
                    다룬다. 그 덕분에 신경망의 근사 오차에 방해받지 않고 학습 규칙 자체를 볼 수 있다.
                </p>}
            />

            <h2>{t("Learning from Sampled Transitions", "경험한 transition으로 배우기")}</h2>
            <T
                en={<>
                    <p>All pages use one form of update. A table entry moves a little toward a target computed from experience:</p>
                    <BlockMath math="V(S_t) \leftarrow V(S_t) + \alpha\big[\,\text{target} - V(S_t)\,\big]"/>
                    <Terms items={[
                        ["V(S_t)", <>table entry for the state visited at time t; control methods use <InlineMath math="Q(S_t, A_t)"/> instead</>],
                        ["\\text{target}", "a sample whose mean is, at least approximately, the value we want"],
                        ["\\alpha", "step size in (0, 1]; 1/N gives the plain average of N targets"],
                    ]}/>
                    <p>
                        The methods differ in the target. The figure shows which part of the future each one uses to update the white
                        circle at the top. Circles are states and dots are actions.
                    </p>
                </>}
                ko={<>
                    <p>모든 페이지가 같은 꼴의 갱신식을 쓴다. 경험에서 target을 계산하고, 표의 값을 그쪽으로 조금 옮긴다.</p>
                    <BlockMath math="V(S_t) \leftarrow V(S_t) + \alpha\big[\,\text{target} - V(S_t)\,\big]"/>
                    <Terms items={[
                        ["V(S_t)", <>시각 t에 방문한 상태의 표 값. Control 방법은 이 자리에 <InlineMath math="Q(S_t, A_t)"/>를 쓴다</>],
                        ["\\text{target}", "target. 평균이 우리가 원하는 value와 같거나 비슷한 sample이다"],
                        ["\\alpha", "0보다 크고 1 이하인 step size. 1/N로 두면 target N개의 평균이 된다"],
                    ]}/>
                    <p>
                        방법마다 다른 것은 target이다. 그림은 맨 위의 흰 원을 갱신할 때 미래의 어느 부분을 쓰는지 보여 준다. 원은 상태, 점은
                        행동이다.
                    </p>
                </>}
            />
            <BackupFigure labels={{
                dp: "Dynamic prog.", td: "TD(0)", nstep: "3-step TD", mc: "Monte Carlo",
                bootstrap: t("estimated value (bootstrap)", "추정값 사용 (bootstrap)"), end: t("end of the episode", "episode의 끝"),
            }}/>
            <T
                en={<p>
                    Dynamic programming covers all branches but needs the model. The other three follow the one branch that happened. TD(0)
                    stops after one step and relies on an estimate, which gives little variance and some bias. Monte Carlo goes on
                    until the episode ends, which gives no bias for a fixed policy and a lot of variance.
                </p>}
                ko={<p>
                    Dynamic programming은 가지를 모두 보지만 모델이 필요하다. 나머지 셋은 실제로 일어난 가지 하나만 따라간다. TD(0)는 한 스텝 뒤에
                    멈추고 추정값에 기댄다. 그래서 분산이 작고 편향이 조금 있다. Monte Carlo는 episode가 끝날 때까지 간다. 정책이 고정되어 있으면
                    편향이 없지만 분산이 크다.
                </p>}
            />
            <h3>{t("Three targets for the same episode", "같은 episode로 만든 세 가지 target")}</h3>
            <T
                en={<p>
                    An episode visits <InlineMath math="s_0, s_1, s_2"/> and then ends, with the rewards 0, 0, 1. Let{" "}
                    <InlineMath math="\gamma = 0.9"/>, and let the table contain <InlineMath math="V(s_1) = 0.4"/> and{" "}
                    <InlineMath math="V(s_2) = 0.6"/>. For <InlineMath math="s_0"/> the methods compute different targets
                    from the same data:
                </p>}
                ko={<p>
                    어떤 episode가 <InlineMath math="s_0, s_1, s_2"/>를 지나 끝났고 보상은 차례로 0, 0, 1이었다.{" "}
                    <InlineMath math="\gamma = 0.9"/>이고 표에는 <InlineMath math="V(s_1) = 0.4"/>,{" "}
                    <InlineMath math="V(s_2) = 0.6"/>이 적혀 있다고 하자. 같은 데이터에서 <InlineMath math="s_0"/>의 target은 방법마다 다르게 나온다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th><T en={<>Target for <InlineMath math="s_0"/></>} ko={<><InlineMath math="s_0"/>의 target</>}/></th><th>{t("Depends on", "의존하는 값")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>TD(0)</td>
                        <td><InlineMath math="0 + 0.9 \cdot 0.4 = 0.36"/></td>
                        <td><T en={<>one reward and <InlineMath math="V(s_1)"/></>} ko={<>보상 하나와 <InlineMath math="V(s_1)"/></>}/></td>
                    </tr>
                    <tr>
                        <td>2-step TD</td>
                        <td><InlineMath math="0 + 0 + 0.81 \cdot 0.6 = 0.486"/></td>
                        <td><T en={<>two rewards and <InlineMath math="V(s_2)"/></>} ko={<>보상 둘과 <InlineMath math="V(s_2)"/></>}/></td>
                    </tr>
                    <tr>
                        <td>Monte Carlo</td>
                        <td><InlineMath math="0 + 0 + 0.81 \cdot 1 = 0.81"/></td>
                        <td>{t("all rewards, no estimate", "모든 보상. 추정값은 쓰지 않는다")}</td>
                    </tr>
                    <tr>
                        <td>TD(λ), <InlineMath math="\lambda = 0.5"/></td>
                        <td><InlineMath math="0.5 \cdot 0.36 + 0.25 \cdot 0.486 + 0.25 \cdot 0.81 = 0.504"/></td>
                        <td>{t("a weighted average of the three", "위 세 값의 가중 평균")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    If the final reward is random, only the Monte Carlo target for <InlineMath math="s_0"/> varies
                    immediately. If <InlineMath math="V(s_1)"/> is wrong, only TD(0) inherits the error. This is the trade
                    between variance and bias in its smallest form.
                </p>}
                ko={<p>
                    마지막 보상이 무작위라면 그 영향이 <InlineMath math="s_0"/>의 target에 곧바로 나타나는 것은 Monte Carlo다.{" "}
                    <InlineMath math="V(s_1)"/>이 틀렸다면 그 오차를 물려받는 것은 TD(0)다. 분산과 편향의 교환이 가장 작은 예에서 드러난다.
                </p>}
            />

            <h2>{t("Prediction, Control, and Exploration", "Prediction, control, exploration")}</h2>
            <T
                en={<>
                    <p>
                        <strong>Prediction</strong> estimates the value of a given policy. <strong>Control</strong> looks for a good policy,
                        usually by alternating between evaluating the current one and making it greedier. Without a model, the greedy
                        choice needs action values <InlineMath math="Q(s, a)"/>. State values would only help together with a prediction of
                        the next state.
                    </p>
                    <p>
                        An agent that always takes the action with the highest estimate never finds out about the others. Most demos here explore with an{" "}
                        <InlineMath math="\varepsilon"/>-greedy policy. This raises a question that separates the control methods. An{" "}
                        <strong>on-policy</strong> method learns the value of the policy that acts, exploration included. An{" "}
                        <strong>off-policy</strong> method learns about a different policy, typically the greedy one, from the same data.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>Prediction</strong>은 주어진 정책의 value를 추정하는 일이고, <strong>control</strong>은 좋은 정책을 찾는 일이다. Control은 보통
                        지금 정책을 평가하는 것과 그 정책을 더 greedy하게 바꾸는 것을 번갈아 한다. 모델이 없으면 action value{" "}
                        <InlineMath math="Q(s, a)"/>가 있어야 greedy 행동을 고를 수 있다. State value만으로는 다음 상태를 예측할 수 없어서 행동을
                        비교하지 못한다.
                    </p>
                    <p>
                        가장 좋아 보이는 행동만 하는 agent는 다른 행동이 어떤지 알 수 없다. 여기 데모는 대부분{" "}
                        <InlineMath math="\varepsilon"/>-greedy 정책으로 exploration을 한다. 이때 무엇의 value를 배우는지에 따라 control 방법이 나뉜다.{" "}
                        <strong>On-policy</strong> 방법은 exploration까지 포함해 지금 행동하는 정책의 value를 배운다. <strong>Off-policy</strong> 방법은
                        같은 데이터로 다른 정책, 보통은 greedy 정책의 value를 배운다.
                    </p>
                </>}
            />

            <h2>{t("Comparison of the Methods", "방법 비교")}</h2>
            <T
                en={<>
                    <table>
                        <thead><tr><th>Page</th><th>Target</th><th>Bootstraps</th><th>Policy learned about</th></tr></thead>
                        <tbody>
                        <tr><td>{link("monte_carlo", "Monte Carlo")}</td><td><InlineMath math="G_t"/></td><td>no</td><td>the acting one, or another with importance sampling</td></tr>
                        <tr><td>{link("td_learning", "TD(0)")}</td><td><InlineMath math="R + \gamma V(S')"/></td><td>after 1 step</td><td>fixed, given</td></tr>
                        <tr><td>{link("td_learning", "TD(λ)")}</td><td><InlineMath math="G_t^\lambda"/></td><td>after a mixture of steps</td><td>fixed, given</td></tr>
                        <tr><td>{link("sarsa", "Sarsa")}</td><td><InlineMath math="R + \gamma Q(S', A')"/></td><td>after 1 step</td><td>the acting one</td></tr>
                        <tr><td>{link("sarsa", "Expected Sarsa")}</td><td><InlineMath math="R + \gamma \sum_a \pi(a|S') Q(S', a)"/></td><td>after 1 step</td><td>any <InlineMath math="\pi"/></td></tr>
                        <tr><td>{link("q_learning", "Q-learning")}</td><td><InlineMath math="R + \gamma \max_a Q(S', a)"/></td><td>after 1 step</td><td>the optimal one</td></tr>
                        <tr><td>{link("dyna_q", "Dyna-Q")}</td><td>that of Q-learning, also on remembered transitions</td><td>after 1 step</td><td>the optimal one</td></tr>
                        </tbody>
                    </table>
                    <p>
                        The order of the pages follows the dependencies. Monte Carlo introduces returns, exploration, and importance sampling.
                        TD learning adds bootstrapping for a fixed policy. Sarsa and Q-learning use it for control, once on-policy and once
                        off-policy. Dyna-Q stores the transitions in a model and plans with it.
                    </p>
                </>}
                ko={<>
                    <table>
                        <thead><tr><th>페이지</th><th>target</th><th>bootstrap</th><th>value를 배우는 정책</th></tr></thead>
                        <tbody>
                        <tr><td>{link("monte_carlo", "Monte Carlo")}</td><td><InlineMath math="G_t"/></td><td>안 함</td><td>행동하는 정책. importance sampling을 쓰면 다른 정책도 가능</td></tr>
                        <tr><td>{link("td_learning", "TD(0)")}</td><td><InlineMath math="R + \gamma V(S')"/></td><td>1스텝 뒤</td><td>주어진 고정 정책</td></tr>
                        <tr><td>{link("td_learning", "TD(λ)")}</td><td><InlineMath math="G_t^\lambda"/></td><td>여러 스텝을 섞음</td><td>주어진 고정 정책</td></tr>
                        <tr><td>{link("sarsa", "Sarsa")}</td><td><InlineMath math="R + \gamma Q(S', A')"/></td><td>1스텝 뒤</td><td>행동하는 정책</td></tr>
                        <tr><td>{link("sarsa", "Expected Sarsa")}</td><td><InlineMath math="R + \gamma \sum_a \pi(a|S') Q(S', a)"/></td><td>1스텝 뒤</td><td>임의의 <InlineMath math="\pi"/></td></tr>
                        <tr><td>{link("q_learning", "Q-learning")}</td><td><InlineMath math="R + \gamma \max_a Q(S', a)"/></td><td>1스텝 뒤</td><td>optimal policy</td></tr>
                        <tr><td>{link("dyna_q", "Dyna-Q")}</td><td>Q-learning과 같다. 기억해 둔 transition에도 쓴다</td><td>1스텝 뒤</td><td>optimal policy</td></tr>
                        </tbody>
                    </table>
                    <p>
                        페이지는 앞의 내용을 뒤에서 쓰는 순서로 놓았다. Monte Carlo에서 return, exploration, importance sampling이 나온다. TD 학습은 고정된
                        정책에서 bootstrap을 다룬다. Sarsa와 Q-learning은 이것을 control에 쓰는데, 하나는 on-policy이고 하나는 off-policy다. Dyna-Q는
                        transition을 모델에 저장해 두고 planning에 쓴다.
                    </p>
                </>}
            />

            <h2>{t("What Each Method Assumes", "방법마다 필요한 가정")}</h2>
            <T
                en={<p>
                    All methods assume finitely many states and actions and a state that contains everything relevant for
                    the future (the Markov property). They differ in the remaining requirements. The last column names the
                    condition under which the page proves or cites convergence. Step sizes must always satisfy the
                    Robbins-Monro conditions <InlineMath math="\sum_t \alpha_t = \infty"/> and{" "}
                    <InlineMath math="\sum_t \alpha_t^2 < \infty"/> for convergence with probability 1.
                </p>}
                ko={<p>
                    모든 방법은 상태와 행동이 유한하고, 상태에 앞날과 관련된 정보가 모두 들어 있다고(Markov 성질) 가정한다. 그 밖에 필요한 조건은 방법마다 다르다. 마지막 열은 각 페이지가 수렴을
                    증명하거나 인용할 때의 조건이다. 확률 1로 수렴하려면 step size가 언제나 Robbins-Monro 조건{" "}
                    <InlineMath math="\sum_t \alpha_t = \infty"/>와 <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족해야 한다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Episodes must end", "Episode가 끝나야 하는가")}</th><th>{t("Effect if the state is not Markov", "상태가 Markov가 아닐 때")}</th><th>{t("Convergence needs", "수렴에 필요한 조건")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>Monte Carlo prediction</td>
                        <td>{t("yes", "예")}</td>
                        <td>{t("returns are still averaged correctly for the policy that was followed", "따라간 정책에 대한 return의 평균은 여전히 맞다")}</td>
                        <td>{t("every state visited infinitely often", "모든 상태를 무한히 자주 방문")}</td>
                    </tr>
                    <tr>
                        <td>TD prediction</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("the bootstrapped value is biased", "Bootstrap한 값에 편향이 생긴다")}</td>
                        <td>{t("every state visited infinitely often, fixed policy", "모든 상태를 무한히 자주 방문, 고정된 정책")}</td>
                    </tr>
                    <tr>
                        <td>Sarsa</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("biased", "편향이 생긴다")}</td>
                        <td>{t("GLIE: all pairs explored, policy greedy in the limit", "GLIE. 모든 쌍을 계속 시도하고 극한에서 greedy")}</td>
                    </tr>
                    <tr>
                        <td>Q-learning</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("biased", "편향이 생긴다")}</td>
                        <td>{t("every pair updated infinitely often, under any behaviour", "모든 쌍을 무한히 자주 갱신. 행동 방식은 자유")}</td>
                    </tr>
                    <tr>
                        <td>Dyna-Q</td>
                        <td>{t("no", "아니요")}</td>
                        <td>{t("the model is wrong as well", "모델도 틀린다")}</td>
                        <td>{t("as Q-learning, and a correct model for the planning part", "Q-learning과 같고, planning에는 정확한 모델이 필요")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    Practical choice: if episodes are short and the state is doubtful, Monte Carlo is robust. If the
                    exploring behaviour itself must be safe, on-policy learning takes the risk of exploration into account.
                    If the behaviour is given or data are reused, learning must be off-policy. If a real step is expensive
                    and computation is cheap, planning with a model saves steps.
                </p>}
                ko={<p>
                    실제로 고를 때는 다음을 본다. Episode가 짧고 상태가 충분한지 의심스러우면 Monte Carlo가 무난하다. Exploration을 하는 동안의 행동도 안전해야 한다면,
                    exploration의 위험을 value에 반영하는 on-policy 학습이 알맞다. 행동 방식이 주어져 있거나 데이터를 다시 쓴다면 off-policy여야 한다. 실제 스텝이 비싸고
                    계산이 싸다면 모델로 planning을 해서 스텝을 아낀다.
                </p>}
            />

            <h2>{t("Notation and Prerequisites", "표기와 배경지식")}</h2>
            <T
                en={<>
                    <p>
                        The pages assume Markov decision processes, the Bellman equations, and the idea of policy iteration from the
                        Foundations section. Every formula is followed by a list of its symbols. Three conventions hold throughout.
                    </p>
                    <ul>
                        <li>Capital letters such as <InlineMath math="S_t, A_t, R_{t+1}"/> are random variables, and lower-case letters are
                            particular values. The reward for the action at time <InlineMath math="t"/> has the index{" "}
                            <InlineMath math="t+1"/>.</li>
                        <li><InlineMath math="v_\pi, q_\pi, q_*"/> are true values, <InlineMath math="V, Q"/> are tables of estimates.</li>
                        <li>A terminal state has value 0, so no update may bootstrap from it.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        Foundations 대분류의 Markov decision process, Bellman equation, policy iteration을 안다고 가정한다. 수식마다 바로 아래에 기호
                        설명이 있다. 다음 규칙은 모든 페이지에 똑같이 적용된다.
                    </p>
                    <ul>
                        <li><InlineMath math="S_t, A_t, R_{t+1}"/> 같은 대문자는 확률변수이고 소문자는 구체적인 값이다. 시각{" "}
                            <InlineMath math="t"/>의 행동에 대한 보상에는 첨자 <InlineMath math="t+1"/>을 붙인다.</li>
                        <li><InlineMath math="v_\pi, q_\pi, q_*"/>는 참값이고 <InlineMath math="V, Q"/>는 추정값을 적은 표다.</li>
                        <li>Terminal state의 value는 0이다. Terminal state에서 bootstrap해서는 안 된다.</li>
                    </ul>
                </>}
            />
        </>
    )
}

export default TabularIntro
