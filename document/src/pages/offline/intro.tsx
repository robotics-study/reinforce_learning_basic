import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import {useAlgoNav} from "../../libs/nav";

/** 기록된 두 trajectory가 가운데에서 만나는 그림. 이어 붙인 경로는 어느 기록에도 없다. */
const StitchingFigure = ({labels}: { labels: { first: string; second: string; joined: string; bad: string } }) => (
    <svg viewBox="0 0 640 230" className="w-full max-w-2xl mx-auto my-4" role="img" aria-label={labels.joined}>
        <g fill="none" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round">
            <path d="M70 190 C170 185 220 119 310 119 S460 125 560 185" className="stroke-amber-500"/>
            <path d="M70 45 C170 50 220 114 310 114 S460 105 560 45" className="stroke-sky-500"/>
            <path d="M70 201 C176 196 224 127 312 127 S464 116 567 57" className="stroke-emerald-500"
                  strokeDasharray="3 8" strokeWidth={4}/>
        </g>
        <g className="fill-current" fontSize={14}>
            <circle cx={70} cy={194} r={6}/>
            <text x={48} y={199} textAnchor="end">S</text>
            <circle cx={562} cy={49} r={6}/>
            <text x={580} y={54}>G</text>
            <text x={572} y={194} fontSize={13}>{labels.bad}</text>
            <circle cx={311} cy={117} r={5}/>
        </g>
        <g fontSize={13}>
            <line x1={70} y1={220} x2={94} y2={220} strokeWidth={3} className="stroke-amber-500"/>
            <text x={100} y={224} className="fill-current">{labels.first}</text>
            <line x1={240} y1={220} x2={264} y2={220} strokeWidth={3} className="stroke-sky-500"/>
            <text x={270} y={224} className="fill-current">{labels.second}</text>
            <line x1={410} y1={220} x2={434} y2={220} strokeWidth={4} strokeDasharray="3 8" className="stroke-emerald-500"/>
            <text x={440} y={224} className="fill-current">{labels.joined}</text>
        </g>
    </svg>
)

const OfflineIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const link = (slug: string, text: string) => <a className="cursor-pointer" onClick={() => go(slug)}>{text}</a>
    return (
        <>
            <T
                en={<p>
                    The agents of the previous sections improve by trying things out. On a real robot every trial takes time and a
                    bad one breaks something, while logs of past runs or of a human operator are often available.
                    The methods here learn from such a fixed dataset. They differ in what they expect from the data: a good
                    demonstrator, or only rewards that tell good parts from bad ones.
                </p>}
                ko={<p>
                    앞의 대분류에서 본 agent는 직접 해 보면서 나아진다. 실제 로봇은 한 번 해 보는 데 시간이 들고, 잘못하면 부서진다. 반면 예전 실행이나 사람이 조종한 기록은 이미 있는 경우가 많다. 이 대분류의 방법들은 그렇게 고정된 데이터에서 배운다. 데이터에 바라는
                    것은 방법마다 다르다. 잘하는 사람의 demonstration이 필요한 방법도 있고, 좋은 부분과 나쁜 부분을 가려 주는 보상만 있으면 되는 방법도
                    있다.
                </p>}
            />

            <h2>{t("Learning from a Fixed Dataset", "고정된 데이터에서 배우기")}</h2>
            <T
                en={<>
                    <p>Two objectives cover the section. Imitation learning maximizes the likelihood of the logged actions:</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_{(s,a) \sim D}\big[\log \pi(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\pi", "policy to be learned"],
                        ["D", "dataset, recorded once by a behaviour policy or an expert"],
                        ["(s, a)", "logged state and action"],
                    ]}/>
                    <p>Offline RL maximizes the return, but may only use rewards and transitions found in{" "}
                        <InlineMath math="D"/>. It therefore has to stay near the data:</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \text{subject to } \pi \text{ staying close to } \pi_\beta"/>
                    <Terms items={[
                        ["r_t", "reward at time t"],
                        ["\\gamma", "discount factor"],
                        ["\\pi_\\beta", "behaviour policy that recorded the data"],
                        ["\\pi", "policy to be learned"],
                    ]}/>
                    <p>
                        Both face <strong>distribution shift</strong>. A policy that differs from the one in the data reaches states and
                        considers actions about which the data says nothing. An online agent would find out by trying. Here the
                        error stays, and a value function even prefers the actions it overestimates.
                    </p>
                </>}
                ko={<>
                    <p>이 대분류에는 objective가 둘 나온다. Imitation learning은 기록된 행동의 likelihood를 최대화한다.</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_{(s,a) \sim D}\big[\log \pi(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\pi", "배우려는 정책"],
                        ["D", "behaviour policy나 expert가 한 번 기록해 둔 데이터"],
                        ["(s, a)", "기록된 상태와 행동"],
                    ]}/>
                    <p>Offline RL은 return을 최대화한다. 다만 <InlineMath math="D"/>에 있는 보상과 transition만 쓸 수 있으므로 데이터 근처에
                        머물러야 한다.</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \text{subject to } \pi \text{ staying close to } \pi_\beta"/>
                    <Terms items={[
                        ["r_t", "시각 t의 보상"],
                        ["\\gamma", "discount factor"],
                        ["\\pi_\\beta", "데이터를 기록한 behaviour policy. 학습한 정책은 이 정책에서 멀어지지 않아야 한다"],
                        ["\\pi", "배우려는 정책"],
                    ]}/>
                    <p>
                        두 경우 모두 <strong>distribution shift</strong>를 겪는다. 데이터를 만든 정책과 다르게 행동하면 데이터에 없는 상태에
                        들어가고, 데이터에 없는 행동을 따져 보게 된다. Online agent라면 해 보고 알아낸다. 여기서는 오차가 그대로 남고, value
                        function은 하필 지나치게 높게 평가한 행동을 고른다.
                    </p>
                </>}
            />
            <h3>{t("What the data must contain", "데이터에 있어야 하는 것")}</h3>
            <T
                en={<>
                    <p>
                        From logs alone, a policy can be evaluated only if the logs cover it: every state-action pair that the
                        policy visits with positive probability must occur in <InlineMath math="D"/>. This condition is called
                        coverage. If it fails in one pair, the reward and the next state of that pair can be anything without
                        changing the data, and no algorithm can tell the cases apart. The learned policy must therefore be
                        restricted, or the values of uncovered actions must be assumed to be bad.
                    </p>
                    <p>
                        Reweighting the logged returns by importance sampling needs coverage as well, and shows how fast the
                        data runs out. Let the behaviour policy choose between two actions uniformly for 20 steps, and let a
                        deterministic policy be evaluated. A logged trajectory agrees with it in all 20 steps with probability{" "}
                        <InlineMath math="0.5^{20}"/>, about one in a million. The matching one gets the weight{" "}
                        <InlineMath math="2^{20} = 1{,}048{,}576"/> and all others get 0. This is the reason why the methods
                        here learn values step by step or imitate, and do not reweight whole trajectories.
                    </p>
                </>}
                ko={<>
                    <p>
                        기록만으로 정책을 평가하려면 기록이 그 정책을 덮고 있어야 한다. 정책이 0보다 큰 확률로 방문하는 상태와 행동의 쌍이 모두 <InlineMath math="D"/>에 있어야 한다는
                        뜻이다. 이 조건을 coverage라고 한다. 한 쌍에서라도 어긋나면 그 쌍의 보상과 다음 상태가 무엇이든 데이터는 똑같다. 어떤 알고리즘도 이 경우들을 구별할 수 없다. 그래서 학습하는
                        정책을 제한하거나, 데이터에 없는 행동의 value는 나쁘다고 가정해야 한다.
                    </p>
                    <p>
                        기록된 return에 importance sampling으로 가중치를 주는 방법에도 coverage가 필요하다. 이 방법을 보면 쓸 수 있는 데이터가 얼마나 빨리 줄어드는지 알 수 있다.
                        Behaviour policy가 20스텝 동안 두 행동 가운데 하나를 같은 확률로 고르고, 평가할 정책은 deterministic하다고 하자. 기록된 trajectory가 20스텝 모두
                        이 정책과 일치할 확률은 <InlineMath math="0.5^{20}"/>, 약 백만분의 일이다. 일치하는 하나는 가중치{" "}
                        <InlineMath math="2^{20} = 1{,}048{,}576"/>을 받고 나머지는 모두 0을 받는다. 그래서 여기서 다루는 방법들은 trajectory 전체에 가중치를 주지
                        않고, 스텝마다 value를 배우거나 데이터를 따라 한다.
                    </p>
                </>}
            />
            <h3>{t("Why Q-learning on logs fails", "기록에 Q-learning을 그대로 쓰면 안 되는 이유")}</h3>
            <T
                en={<p>
                    Suppose that ten actions are possible in every state, that all of them have the true value 0, and that
                    each backup adds independent errors from a standard normal distribution to the estimates. The maximum of
                    ten such errors is 1.54 on average. The target contains this maximum, so every backup adds{" "}
                    <InlineMath math="1.54\,\gamma"/> to a bias that is itself multiplied by <InlineMath math="\gamma"/>.
                    The bias <InlineMath math="b"/> settles where <InlineMath math="b = \gamma (b + 1.54)"/>:
                </p>}
                ko={<p>
                    상태마다 행동이 열 가지이고 참값은 모두 0이며, backup마다 추정값에 표준정규분포를 따르는 독립 오차가 더해진다고 하자. 이런 오차 열 개의 최댓값은 평균 1.54다.
                    Target에는 이 최댓값이 들어간다. 그래서 편향에는 backup마다 <InlineMath math="\gamma"/>가 곱해지고{" "}
                    <InlineMath math="1.54\,\gamma"/>가 더해진다. 편향 <InlineMath math="b"/>는{" "}
                    <InlineMath math="b = \gamma (b + 1.54)"/>가 되는 곳에서 멈춘다.
                </p>}
            />
            <BlockMath math="b = \frac{1.54\, \gamma}{1 - \gamma} \approx 152 \qquad (\gamma = 0.99)"/>
            <Terms items={[
                ["b", t("bias of the estimated values after many backups", "backup을 많이 한 뒤 추정한 value의 편향")],
                ["\\gamma", "discount factor"],
            ]}/>
            <T
                en={<p>
                    With online data the greedy policy would try the overrated action, receive 0, and the next fit would
                    correct the estimate. In a fixed dataset an action that never occurs is never corrected. CQL and IQL are
                    two ways to keep such actions out of the target.
                </p>}
                ko={<p>
                    Online이라면 greedy policy가 지나치게 높게 평가한 행동을 직접 해 보고 0을 받는다. 그러면 다음 회귀에서 추정값이 고쳐진다. 고정된 데이터에서는 한 번도 나오지 않은
                    행동의 추정값이 고쳐지지 않는다. CQL과 IQL은 이런 행동이 target에 영향을 주지 못하게 하는 두 가지 방법이다.
                </p>}
            />

            <h2>{t("Stitching Trajectories", "Trajectory stitching")}</h2>
            <T
                en={<p>
                    The return of the best logged trajectory is not an upper limit. In the figure, one trajectory starts at S and ends
                    badly, and another reaches G from elsewhere. Both pass through the same point. A method that learns values by
                    bootstrapping can join the first half of one to the second half of the other. A method that copies whole
                    trajectories has no reason to do so. The IQL and Decision Transformer pages test this on the same map.
                </p>}
                ko={<p>
                    기록된 trajectory 가운데 가장 좋은 것의 return이 한계는 아니다. 그림에서 한 trajectory는 S에서 출발해 실패로 끝나고, 다른 trajectory는
                    엉뚱한 곳에서 출발해 G에 닿는다. 둘은 같은 지점을 지난다. Bootstrap으로 value를 배우는 방법은 한쪽의 앞부분과 다른 쪽의
                    뒷부분을 이을 수 있다. Trajectory를 통째로 따라 하는 방법에는 그럴 이유가 없다. IQL과 Decision Transformer 페이지에서 같은
                    지도로 이 차이를 시험한다.
                </p>}
            />
            <StitchingFigure labels={{
                first: t("logged trajectory 1", "기록 1"), second: t("logged trajectory 2", "기록 2"),
                joined: t("joined, never logged", "이은 경로, 기록에 없음"), bad: t("fails", "실패"),
            }}/>

            <h2>{t("Comparison of the Methods", "방법 비교")}</h2>
            <T
                en={<>
                    <table>
                        <thead><tr><th>Page</th><th>Needs rewards</th><th>Learns values</th><th>Can stitch</th><th>How it handles missing data</th></tr></thead>
                        <tbody>
                        <tr><td>{link("behavior_cloning", "Behavior cloning")}</td><td>no</td><td>no</td><td>no</td><td>ignores it; DAgger asks the expert for more labels</td></tr>
                        <tr><td>{link("cql", "CQL")}</td><td>yes</td><td>Q</td><td>yes</td><td>lowers the values of actions outside the data</td></tr>
                        <tr><td>{link("iql", "IQL")}</td><td>yes</td><td>Q and V</td><td>yes</td><td>never evaluates such actions</td></tr>
                        <tr><td>{link("decision_transformer", "Decision Transformer")}</td><td>yes, as an input</td><td>no</td><td>no</td><td>imitates, conditioned on a return</td></tr>
                        <tr><td>{link("diffusion_policy", "Diffusion Policy")}</td><td>no</td><td>no</td><td>no</td><td>imitates the full action distribution</td></tr>
                        </tbody>
                    </table>
                    <p>
                        With good demonstrations, imitation is simpler and often sufficient. Offline RL pays off when the data is
                        mixed and has rewards. DAgger is the one method in the table that collects new data while it learns.
                    </p>
                </>}
                ko={<>
                    <table>
                        <thead><tr><th>페이지</th><th>보상이 필요한가</th><th>배우는 value</th><th>stitching</th><th>데이터에 없는 것을 다루는 방법</th></tr></thead>
                        <tbody>
                        <tr><td>{link("behavior_cloning", "Behavior cloning")}</td><td>아니요</td><td>없음</td><td>안 됨</td><td>신경 쓰지 않는다. DAgger는 expert에게 label을 더 받는다</td></tr>
                        <tr><td>{link("cql", "CQL")}</td><td>예</td><td>Q</td><td>됨</td><td>데이터에 없는 행동의 값을 내린다</td></tr>
                        <tr><td>{link("iql", "IQL")}</td><td>예</td><td>Q와 V</td><td>됨</td><td>그런 행동은 평가하지 않는다</td></tr>
                        <tr><td>{link("decision_transformer", "Decision Transformer")}</td><td>예. 입력으로 쓴다</td><td>없음</td><td>안 됨</td><td>Return을 조건으로 따라 한다</td></tr>
                        <tr><td>{link("diffusion_policy", "Diffusion Policy")}</td><td>아니요</td><td>없음</td><td>안 됨</td><td>행동의 분포 전체를 따라 한다</td></tr>
                        </tbody>
                    </table>
                    <p>
                        Demonstration이 좋으면 imitation learning이 더 간단하고 그것으로 충분할 때도 많다. 데이터의 질이 들쭉날쭉하고 보상이 적혀 있으면
                        offline RL을 쓸 만하다. 표에서 학습 도중에 데이터를 새로 모으는 방법은 DAgger뿐이다.
                    </p>
                </>}
            />
            <h3>{t("What each method assumes", "방법마다 필요한 가정")}</h3>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Assumption about the data", "데이터에 대한 가정")}</th><th>{t("Fails when", "실패하는 경우")}</th><th>{t("Main parameter", "주로 조절하는 값")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>Behavior cloning</td>
                        <td>{t("actions of a good demonstrator, and the states the learner will meet", "잘하는 사람의 행동과, 학습한 정책이 만날 상태")}</td>
                        <td>{t("small errors lead to states outside the data", "작은 오차가 쌓여 데이터에 없는 상태로 나간다")}</td>
                        <td>{t("amount of data, DAgger rounds", "데이터의 양, DAgger 반복 횟수")}</td>
                    </tr>
                    <tr>
                        <td>CQL</td>
                        <td>{t("rewards and complete transitions; coverage of good actions", "보상과 온전한 transition. 좋은 행동이 데이터에 있을 것")}</td>
                        <td>{t("the penalty is too small (overestimation) or too large (it only imitates)", "Penalty가 너무 작으면 overestimation이 남고, 너무 크면 따라 하기만 한다")}</td>
                        <td>{t("penalty weight α", "Penalty의 가중치 α")}</td>
                    </tr>
                    <tr>
                        <td>IQL</td>
                        <td>{t("as CQL", "CQL과 같다")}</td>
                        <td>{t("transitions are strongly random, so that a lucky outcome looks like a good action", "Transition의 무작위성이 커서 운이 좋았던 결과가 좋은 행동처럼 보인다")}</td>
                        <td>{t("expectile τ, temperature β", "Expectile τ, temperature β")}</td>
                    </tr>
                    <tr>
                        <td>Decision Transformer</td>
                        <td>{t("returns of whole trajectories; nearly deterministic environment", "Trajectory 전체의 return. 거의 deterministic한 환경")}</td>
                        <td>{t("a high return came from luck, or was never reached in one trajectory", "높은 return이 운으로 나왔거나, 한 trajectory에서 나온 적이 없다")}</td>
                        <td>{t("requested return, context length", "요청하는 return, context 길이")}</td>
                    </tr>
                    <tr>
                        <td>Diffusion Policy</td>
                        <td>{t("good demonstrations, possibly with several solutions", "좋은 demonstration. 해가 여럿이어도 된다")}</td>
                        <td>{t("as behavior cloning, and sampling is too slow for the control rate", "Behavior cloning과 같다. Sampling이 제어 주기보다 느려도 실패한다")}</td>
                        <td>{t("action horizon, number of denoising steps", "Action horizon, denoising 스텝 수")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    A practical problem is common to all of them. Parameters cannot be tuned by trying the policy, since
                    trying is what the setting forbids. The loss on held-out data tells how well a method imitates, not how
                    well the policy acts. A short evaluation on the real system or in a simulator therefore remains
                    necessary, and results that were tuned with many such evaluations are not purely offline.
                </p>}
                ko={<p>
                    모든 방법에 공통된 실무 문제가 하나 있다. 정책을 실행해 보면서 파라미터를 고를 수 없다. 실행해 볼 수 없다는 것이 이 문제의 전제이기 때문이다. 따로 떼어 둔 데이터의 손실은 얼마나
                    잘 따라 하는지 알려 줄 뿐, 정책이 얼마나 잘 행동하는지는 알려 주지 않는다. 그래서 실제 시스템이나 시뮬레이터에서 짧게라도 평가해야 한다. 그런 평가를 여러 번 하며 고른 결과는
                    순수한 offline 결과가 아니다.
                </p>}
            />
            <h3>{t("Reading order", "읽는 순서")}</h3>
            <T
                en={<p>
                    Behavior cloning comes first, because every other method contains an imitation step and because its
                    error bound explains distribution shift. Diffusion Policy follows it directly for readers interested in
                    robot manipulation. For offline RL, read CQL, then IQL, and then the Decision Transformer, whose limits
                    are easiest to see in comparison with the other two.
                </p>}
                ko={<p>
                    Behavior cloning을 먼저 읽는다. 다른 방법에도 모두 따라 하는 단계가 들어 있고, 이 페이지의 오차 한계가 distribution shift를 설명해 준다. 로봇
                    manipulation에 관심이 있으면 바로 Diffusion Policy로 넘어가도 된다. Offline RL은 CQL, IQL, Decision Transformer 순서로 읽는다.
                    Decision Transformer의 한계는 앞의 두 방법과 비교할 때 잘 보인다.
                </p>}
            />

            <h2>{t("Notation and Prerequisites", "표기와 배경지식")}</h2>
            <T
                en={<>
                    <p>
                        CQL and IQL build on Q-learning and DQN, in particular on target networks. The other pages need only
                        supervised learning with a neural network. The datasets are generated in code by scripted policies with a
                        fixed seed, so every run can be repeated.
                    </p>
                    <ul>
                        <li><InlineMath math="D"/> is the dataset, <InlineMath math="\pi_\beta"/> the behaviour policy,{" "}
                            <InlineMath math="\pi^*"/> the expert on the behavior cloning page.</li>
                        <li><InlineMath math="\tau"/> is an expectile on the IQL page and a trajectory on the Decision Transformer page, as
                            in the papers.</li>
                        <li>On the Diffusion Policy page an upper index such as <InlineMath math="x^k"/> is a noise level, not a power
                            and not a time step.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        CQL과 IQL은 Q-learning과 DQN, 특히 target network를 안다고 가정한다. 나머지 페이지는 신경망으로 하는 supervised learning만 알면
                        된다. 데이터는 스크립트로 짠 정책이 정해진 seed로 만들어 내므로 언제든 똑같이 다시 만들 수 있다.
                    </p>
                    <ul>
                        <li><InlineMath math="D"/>는 데이터, <InlineMath math="\pi_\beta"/>는 behaviour policy다.{" "}
                            <InlineMath math="\pi^*"/>는 behavior cloning 페이지에서 expert를 가리킨다.</li>
                        <li><InlineMath math="\tau"/>는 논문의 표기를 따라 IQL 페이지에서는 expectile, Decision Transformer 페이지에서는
                            trajectory다.</li>
                        <li>Diffusion Policy 페이지에서 <InlineMath math="x^k"/>처럼 위에 붙은 첨자는 noise level이다. 거듭제곱도 시각도
                            아니다.</li>
                    </ul>
                </>}
            />
        </>
    )
}

export default OfflineIntro
